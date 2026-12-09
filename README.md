# Smart Metal Inspection MES

자동차·정밀기계용 소형 금속 부품의 외관 불량을 실시간으로 검출하고, 로컬 MQTT 브로커를 통해 오프라인 미니 MES 대시보드로 집계·제어하는 **스마트 팩토리 엔드투엔드(OT–IT) 프로토타입**입니다.

## Key Features
- **OpenCV 전처리 + 비지도 이상 탐지(PatchCore):** 정상 이미지(MVTec AD `metal_nut`)만으로 학습하고 조명 편차(CLAHE)를 보정하여 미세 결함(스크래치, 찌그러짐, 변색 등) 검출
- **ONNX Runtime 경량 추론:** 양산 라인 택트 타임 대응을 위한 CPU 기반 저지연 추론 최적화
- **양방향 MQTT 통신:** 검사 결과 실시간 발행(`factory/line01/vision/result`) 및 MES 대시보드에서의 임계치 원격 제어(`factory/line01/mes/control`)
- **오프라인 원클릭 미니 MES:** 외부 API 의존성 없이 Windows 폐쇄망 환경에서 `.bat` 파일로 즉시 실행되는 실시간 관제 대시보드

## Architecture
```text
[Line Camera Simulator] -> [Vision AI (OpenCV + PatchCore ONNX)]
                                  │  MQTT Publish (vision/result)
                                  ▼
                       [Local MQTT Broker (Mosquitto)]
                                  │  MQTT Subscribe / Control
                                  ▼
                 [Mini MES (FastAPI + SQLite + Web UI)]