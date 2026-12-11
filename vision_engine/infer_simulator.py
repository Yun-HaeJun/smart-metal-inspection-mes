import argparse
import json
import os
import random
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt

from vision_engine.baseline_opencv import load_test_dataset
from vision_engine.benchmark_patchcore import create_heatmap_overlay
from vision_engine.preprocess import load_image_bgr, preprocess_image, save_image_bgr
from vision_engine.train_patchcore import (
    DATA_ROOT,
    MODEL_DIR,
    bgr_to_tensor_np,
    feature_map_to_patches,
    score_patches,
)

TOPIC_RESULT = "factory/line01/vision/result"
TOPIC_HEARTBEAT = "factory/line01/vision/heartbeat"
TOPIC_CONTROL = "factory/line01/mes/control"
SNAPSHOT_DIR = Path("mes_server/static/snapshots")


class VisionLineSimulator:
    def __init__(self, broker_host: str = "127.0.0.1", broker_port: int = 1883, interval: float = 1.2) -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.interval = interval

        meta = json.loads((MODEL_DIR / "patchcore_meta.json").read_text(encoding="utf-8"))
        self.model_name = meta["model_name"]
        self.input_size = tuple(meta["input_size"])
        self.memory_bank = np.load(MODEL_DIR / "memory_bank.npy")

        self.lock = threading.Lock()
        self.threshold_review = float(meta["threshold_review"])
        self.threshold_ng = float(meta["threshold_ng"])
        self.paused = False
        self.last_fps = 0.0
        self.stop_event = threading.Event()

        n_threads = max(1, (os.cpu_count() or 4) // 2)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = n_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.ort_session = ort.InferenceSession(
            str(MODEL_DIR / "patchcore_backbone.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.ort_session.get_inputs()[0].name

        self.test_items = load_test_dataset(DATA_ROOT)
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="vision-line01-simulator",
        )
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code == 0:
            print(f"[MQTT] 브로커 연결 성공 ({self.broker_host}:{self.broker_port})")
            client.subscribe(TOPIC_CONTROL)
            print(f"[MQTT] 제어 토픽 구독 시작: {TOPIC_CONTROL}")
        else:
            print(f"[MQTT] 연결 실패 코드: {reason_code}")

    def _on_message(self, client, userdata, msg) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            cmd = str(payload.get("command", "")).upper()
            with self.lock:
                if cmd == "PAUSE":
                    self.paused = True
                    print("[CONTROL] 라인 검사 일시정지 (PAUSE)")
                elif cmd == "RESUME":
                    self.paused = False
                    print("[CONTROL] 라인 검사 재개 (RESUME)")
                elif cmd == "SET_THRESHOLD":
                    if "threshold_review" in payload:
                        self.threshold_review = float(payload["threshold_review"])
                    if "threshold_ng" in payload:
                        self.threshold_ng = float(payload["threshold_ng"])
                    print(
                        f"[CONTROL] 임계치 변경 -> REVIEW: {self.threshold_review:.4f}, NG: {self.threshold_ng:.4f}"
                    )
            self._publish_heartbeat()
        except Exception as exc:
            print(f"[CONTROL] 제어 메시지 처리 오류: {exc}")

    def _publish_heartbeat(self) -> None:
        with self.lock:
            hb = {
                "status": "PAUSED" if self.paused else "RUNNING",
                "fps": round(self.last_fps, 1),
                "threshold_review": round(self.threshold_review, 4),
                "threshold_ng": round(self.threshold_ng, 4),
                "model": self.model_name,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        self.client.publish(TOPIC_HEARTBEAT, json.dumps(hb, ensure_ascii=False))

    def _heartbeat_loop(self) -> None:
        while not self.stop_event.is_set():
            self._publish_heartbeat()
            self.stop_event.wait(5.0)

    def run(self, brightness: float = 1.0) -> None:
        try:
            self.client.connect(self.broker_host, self.broker_port, keepalive=60)
        except Exception as exc:
            raise RuntimeError(
                f"MQTT 브로커({self.broker_host}:{self.broker_port})에 연결할 수 없습니다. "
                "Mosquitto가 실행 중인지 확인하세요."
            ) from exc

        self.client.loop_start()
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()

        seq = 0
        rng = random.Random(42)
        queue = list(self.test_items)
        rng.shuffle(queue)
        idx = 0

        print(f"[VISION] 라인 시뮬레이터 시작 (간격: {self.interval}초, 조명 배율: {brightness})")
        try:
            while not self.stop_event.is_set():
                with self.lock:
                    is_paused = self.paused
                if is_paused:
                    time.sleep(0.3)
                    continue

                if idx >= len(queue):
                    rng.shuffle(queue)
                    idx = 0

                img_path, _, dtype = queue[idx]
                idx += 1
                seq += 1

                t0 = time.perf_counter()
                raw = load_image_bgr(img_path)
                proc = preprocess_image(raw, size=self.input_size, use_clahe=True, brightness_factor=brightness)
                inp = bgr_to_tensor_np(proc)
                feat = self.ort_session.run(None, {self.input_name: inp})[0]
                score, amap = score_patches(feature_map_to_patches(feat), self.memory_bank)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                with self.lock:
                    th_rev = self.threshold_review
                    th_ng = self.threshold_ng
                    self.last_fps = 1000.0 / max(latency_ms, 1.0)

                if score >= th_ng:
                    verdict = "NG"
                elif score >= th_rev:
                    verdict = "REVIEW"
                else:
                    verdict = "OK"

                now = datetime.now()
                part_id = f"MN-{now.strftime('%Y%m%d')}-{seq:04d}"
                raw_name = f"{part_id}_raw.png"
                heat_name = f"{part_id}_heat.png"

                save_image_bgr(SNAPSHOT_DIR / raw_name, proc)
                overlay = create_heatmap_overlay(proc, amap, th_rev, th_ng)
                save_image_bgr(SNAPSHOT_DIR / heat_name, overlay)

                payload = {
                    "part_id": part_id,
                    "timestamp": now.isoformat(timespec="milliseconds"),
                    "verdict": verdict,
                    "anomaly_score": round(float(score), 4),
                    "threshold_review": round(th_rev, 4),
                    "threshold_ng": round(th_ng, 4),
                    "latency_ms": round(float(latency_ms), 2),
                    "defect_hint": dtype,
                    "raw_img_url": f"/snapshots/{raw_name}",
                    "heatmap_url": f"/snapshots/{heat_name}",
                }
                self.client.publish(TOPIC_RESULT, json.dumps(payload, ensure_ascii=False))
                print(
                    f"[{part_id}] 판정={verdict:<6} | 점수={score:.4f} | 유형={dtype:<7} | 지연={latency_ms:5.1f} ms"
                )
                time.sleep(self.interval)
        except KeyboardInterrupt:
            print("\n[VISION] 시뮬레이터 종료 요청 수신")
        finally:
            self.stop_event.set()
            self.client.loop_stop()
            self.client.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="금속 부품 외관 검사 라인 시뮬레이터")
    parser.add_argument("--host", default="127.0.0.1", help="MQTT 브로커 호스트")
    parser.add_argument("--port", type=int, default=1883, help="MQTT 브로커 포트")
    parser.add_argument("--interval", type=float, default=1.2, help="부품 투입 간격(초)")
    parser.add_argument("--brightness", type=float, default=1.0, help="조명 변동 배율 (예: 0.8, 1.2)")
    args = parser.parse_args()

    sim = VisionLineSimulator(broker_host=args.host, broker_port=args.port, interval=args.interval)
    sim.run(brightness=args.brightness)