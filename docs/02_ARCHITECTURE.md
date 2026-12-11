# 02. System Architecture & Interface Spec

## 1. 전체 데이터 흐름
```text
[MVTec AD metal_nut]
        │ (0.5–1.0s 간격 투입 시뮬레이션)
        ▼
[vision_engine/infer_simulator.py]
  ├─ OpenCV 전처리 (CLAHE + ROI)
  ├─ PatchCore ONNX 추론 + 히트맵 저장
  └─ MQTT Client (paho-mqtt)
        │ Publish: factory/line01/vision/result
        │ Publish: factory/line01/vision/heartbeat
        ▲ Subscribe: factory/line01/mes/control
        ▼
[Eclipse Mosquitto (localhost:1883)]
        │
        ▼
[mes_server/main.py (FastAPI + SQLite + WebSocket)]
        │
        ▼
[mes_server/static/ (Mini MES Web Dashboard)]
```

## 2. MQTT 토픽 명세

### ① 검사 결과 (`factory/line01/vision/result`)
```json
{
  "part_id": "MN-20261209-0001",
  "timestamp": "2026-12-09T14:30:05.120",
  "verdict": "NG",
  "anomaly_score": 0.842,
  "threshold_review": 0.45,
  "threshold_ng": 0.65,
  "latency_ms": 42.3,
  "defect_hint": "scratch",
  "raw_img_url": "/snapshots/MN-20261209-0001_raw.png",
  "heatmap_url": "/snapshots/MN-20261209-0001_heat.png"
}
```

### ② 엔진 상태 (`factory/line01/vision/heartbeat`) — 5초 주기
```json
{
  "status": "RUNNING",
  "fps": 18.5,
  "threshold_review": 0.45,
  "threshold_ng": 0.65,
  "model": "patchcore_wrn50_onnx"
}
```

### ③ MES 원격 제어 (`factory/line01/mes/control`)
```json
{
  "command": "SET_THRESHOLD",
  "threshold_review": 0.40,
  "threshold_ng": 0.60
}
```
- 지원 `command`: `SET_THRESHOLD`, `PAUSE`, `RESUME`

## 3. SQLite 스키마 (`mes_server/mes.db`)
- **`inspections` 테이블:** `id`, `part_id`, `timestamp`, `verdict` (`OK`/`REVIEW`/`NG`), `anomaly_score`, `latency_ms`, `raw_img_url`, `heatmap_url`, `operator_note`
- **`control_logs` 테이블:** `id`, `timestamp`, `command`, `payload_json`