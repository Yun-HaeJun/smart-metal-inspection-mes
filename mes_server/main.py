import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mes_server import database as db

BROKER_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
BROKER_PORT = int(os.getenv("MQTT_PORT", "1883"))
TOPIC_RESULT = "factory/line01/vision/result"
TOPIC_HEARTBEAT = "factory/line01/vision/heartbeat"
TOPIC_CONTROL = "factory/line01/mes/control"

STATIC_DIR = Path("mes_server/static")
SNAPSHOT_DIR = STATIC_DIR / "snapshots"


class ControlRequest(BaseModel):
    command: str  # SET_THRESHOLD, PAUSE, RESUME
    threshold_review: float | None = None
    threshold_ng: float | None = None


class NoteRequest(BaseModel):
    operator_note: str
    final_verdict: str | None = None


class ConnectionManager:
    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead = []
        for ws in list(self.active):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.active.discard(ws)


ws_manager = ConnectionManager()
latest_heartbeat: dict[str, Any] = {
    "status": "OFFLINE",
    "fps": 0.0,
    "threshold_review": 0.0677,
    "threshold_ng": 0.0927,
    "model": "patchcore_resnet34_onnx",
}
mqtt_state: dict[str, Any] = {"client": None, "connected": False, "loop": None}


def _broadcast_from_thread(payload: dict[str, Any]) -> None:
    loop = mqtt_state.get("loop")
    if loop and loop.is_running():
        asyncio.run_coroutine_threadsafe(ws_manager.broadcast(payload), loop)


def _on_mqtt_connect(client, userdata, flags, reason_code, properties) -> None:
    if reason_code == 0:
        mqtt_state["connected"] = True
        client.subscribe([(TOPIC_RESULT, 0), (TOPIC_HEARTBEAT, 0)])
        print(f"[MES-MQTT] 브로커 연결 및 토픽 구독 완료 ({BROKER_HOST}:{BROKER_PORT})")
    else:
        mqtt_state["connected"] = False
        print(f"[MES-MQTT] 브로커 연결 실패: {reason_code}")


def _on_mqtt_disconnect(client, userdata, disconnect_flags, reason_code, properties) -> None:
    mqtt_state["connected"] = False


def _on_mqtt_message(client, userdata, msg) -> None:
    global latest_heartbeat
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        if msg.topic == TOPIC_RESULT:
            db.insert_inspection(data)
            _broadcast_from_thread(
                {"type": "inspection", "data": data, "summary": db.get_summary()}
            )
        elif msg.topic == TOPIC_HEARTBEAT:
            latest_heartbeat = data
            _broadcast_from_thread({"type": "heartbeat", "data": data})
    except Exception as exc:
        print(f"[MES-MQTT] 메시지 처리 오류: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    mqtt_state["loop"] = asyncio.get_running_loop()

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="mini-mes-server",
    )
    client.on_connect = _on_mqtt_connect
    client.on_disconnect = _on_mqtt_disconnect
    client.on_message = _on_mqtt_message
    mqtt_state["client"] = client

    try:
        client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
        client.loop_start()
    except Exception as exc:
        print(f"[MES-MQTT] 경고: 브로커 연결 실패 ({exc}). Mosquitto 실행 여부를 확인하세요.")

    yield

    client.loop_stop()
    client.disconnect()


app = FastAPI(title="Smart Metal Inspection Mini MES", lifespan=lifespan)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_DIR)), name="snapshots")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(
        {
            "message": "Mini MES 백엔드 정상 작동 중 (프론트엔드 index.html 연결 대기)",
            "mqtt_connected": mqtt_state["connected"],
            "docs_url": "/docs",
        }
    )


@app.get("/api/health")
def api_health():
    return {
        "server": "OK",
        "mqtt_connected": mqtt_state["connected"],
        "heartbeat": latest_heartbeat,
    }


@app.get("/api/summary")
def api_summary():
    return {
        "summary": db.get_summary(),
        "heartbeat": latest_heartbeat,
        "mqtt_connected": mqtt_state["connected"],
    }


@app.get("/api/inspections")
def api_inspections(verdict: str = "ALL", limit: int = 50):
    return {"items": db.get_inspections(verdict=verdict.upper(), limit=limit)}


@app.post("/api/inspections/{part_id}/note")
def api_update_note(part_id: str, req: NoteRequest):
    ok = db.update_operator_note(
        part_id=part_id,
        note=req.operator_note,
        final_verdict=req.final_verdict.upper() if req.final_verdict else None,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="해당 부품 ID를 찾을 수 없습니다.")
    return {"updated": True, "summary": db.get_summary()}


@app.post("/api/control")
def api_control(req: ControlRequest):
    cmd = req.command.upper()
    if cmd not in {"SET_THRESHOLD", "PAUSE", "RESUME"}:
        raise HTTPException(status_code=400, detail="지원하지 않는 제어 명령입니다.")

    payload: dict[str, Any] = {"command": cmd}
    if cmd == "SET_THRESHOLD":
        if req.threshold_review is None or req.threshold_ng is None:
            raise HTTPException(status_code=400, detail="임계치 값이 필요합니다.")
        if req.threshold_review >= req.threshold_ng:
            raise HTTPException(status_code=400, detail="REVIEW 임계치는 NG 임계치보다 작아야 합니다.")
        payload["threshold_review"] = round(req.threshold_review, 4)
        payload["threshold_ng"] = round(req.threshold_ng, 4)

    client = mqtt_state.get("client")
    if not client or not mqtt_state.get("connected"):
        raise HTTPException(status_code=503, detail="MQTT 브로커에 연결되어 있지 않습니다.")

    client.publish(TOPIC_CONTROL, json.dumps(payload, ensure_ascii=False))
    log_entry = db.insert_control_log(cmd, payload)
    _broadcast_from_thread({"type": "control", "data": log_entry})
    return {"sent": True, "log": log_entry}


@app.get("/api/control/logs")
def api_control_logs(limit: int = 20):
    return {"items": db.get_control_logs(limit=limit)}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json(
            {
                "type": "init",
                "summary": db.get_summary(),
                "heartbeat": latest_heartbeat,
                "recent": db.get_inspections(limit=30),
            }
        )
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)