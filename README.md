# Smart Metal Inspection · Mini MES

> **소형 정밀 금속 부품 외관 불량 검사(PatchCore ONNX) + 오프라인 MQTT·미니 MES 실시간 관제 프로토타입**

중소 제조 현장의 폐쇄망(인터넷 미연결)과 GPU가 없는 일반 산업용 PC 환경을 전제로, **정상 데이터만으로 학습하는 비지도 이상 탐지 AI**와 **OT–IT 양방향 MQTT 관제 시스템**을 엔드투엔드로 구현한 프로젝트입니다.

---

## 1. 핵심 성과 요약 (MVTec AD `metal_nut` 기준)

| 평가 항목 | 기존 규칙 기반 (OpenCV + CLAHE) | 개선 모델 (PatchCore ONNX + CLAHE) | 핵심 개선 효과 |
| :--- | ---: | ---: | :--- |
| **이상 탐지 성능 (AUROC)** | 0.4927 | **0.9966** | 미세 결함(`bent`, `scratch`, `flip`) 검출률 **100%** 달성 |
| **조명 +20% 변동 시 과검률(FP)** | 50.0% *(미적용 시 86.4%)* | **4.5% (변동 없음)** | 밝기 ±20% 편차에서도 과검률 완전 고정 |
| **불량 미탐률 (FN, 기본 조명)** | 80.6% | **2.2%** *(밝음 1.1%)* | 불량 유출 97% 이상 차단 |
| **CPU 순수 추론 속도 (9 스레드)** | - | **50.57 ms/장 (19.8 FPS)** | PyTorch(`100.50 ms`) 대비 **+49.7% 속도 개선** |
| **이중 임계치 양품 오판 (실제 양품→NG)** | - | **0건 / 22장** | 애매한 불량 20건을 `REVIEW` 구간이 포착해 작업자 재검토 유도 |

상세 실험 데이터 및 CPU 스레드 경합 트러블슈팅 과정은 [`docs/03_BENCHMARK_REPORT.md`](docs/03_BENCHMARK_REPORT.md)에서 확인할 수 있습니다.

---

## 2. 시스템 아키텍처

```mermaid
flowchart LR
    A[MVTec AD metal_nut<br/>라인 투입 시뮬레이션] --> B[Vision Engine<br/>OpenCV CLAHE + PatchCore ONNX]
    B -->|Publish: vision/result<br/>Publish: vision/heartbeat| C[(Eclipse Mosquitto<br/>localhost:1883)]
    C -->|Subscribe: mes/control<br/>PAUSE / RESUME / SET_THRESHOLD| B
    C --> D[Mini MES Server<br/>FastAPI + SQLite + WebSocket]
    D --> E[Offline Web Dashboard<br/>실시간 관제 · 재판정 · 원격 제어]
    D --> F[Daily Quality Report<br/>Markdown + UTF-8 CSV]
```

- **100% 로컬 폐쇄망 동작:** 외부 클라우드·유료 API·CDN 의존성 없이 로컬 Mosquitto, SQLite, 순수 HTML/Canvas JS로 동작합니다.
- **이중 임계치 3단계 판정:** 미학습 정상 30장 검증 기준으로 `OK`(0.0677 미만) / `REVIEW`(0.0677–0.0927) / `NG`(0.0927 이상)를 분리해 과검과 미탐을 동시에 제어합니다.

---

## 3. 시연 화면 및 결함 히트맵

### ① 실시간 관제 대시보드
![실시간 관제 대시보드](docs/assets/dashboard_live.png)

### ② 검사 이력 조회 · 작업자 재판정 및 원격 제어
| 검사 이력 · 작업자 재판정 | MQTT 원격 제어 · 로그 |
| :---: | :---: |
| ![검사 이력 및 재판정](docs/assets/dashboard_history.png) | ![원격 제어 및 로그](docs/assets/dashboard_control.png) |

### ③ PatchCore 결함 위치 히트맵 (좌: CLAHE 전처리 원본 / 우: 이상 히트맵)
| 스크래치 결함 (`scratch`) | 찌그러짐 결함 (`bent`) | 정상 부품 (`good`) |
| :---: | :---: | :---: |
| ![scratch 히트맵](docs/assets/sample_heatmap_scratch.png) | ![bent 히트맵](docs/assets/sample_heatmap_bent.png) | ![good 히트맵](docs/assets/sample_heatmap_good.png) |

---

## 4. 주요 기능

1. **Vision AI 검사 엔진 (`vision_engine/`)**
   - LAB 색공간 기반 CLAHE 조명 보정 전처리 (`preprocess.py`)
   - 정상 이미지만으로 Coreset 메모리 뱅크(2,000 패치)를 구축하고 ONNX로 변환 (`train_patchcore.py`)
   - 물리 코어 기반 `intra_op_num_threads` 튜닝으로 CPU 스레드 경합 제거 (`benchmark_patchcore.py`, `infer_simulator.py`)
2. **OT–IT 양방향 MQTT 연동 & 미니 MES (`mes_server/`)**
   - `factory/line01/vision/result`, `vision/heartbeat`, `mes/control` 3종 토픽 기반 실시간 연동
   - SQLite(`mes.db`) 검사 이력·제어 로그 영구 저장 및 WebSocket 실시간 브라우저 푸시
   - 작업자 `REVIEW` 재판정·메모 기록 및 일일 품질 리포트(`.md`, `.csv`) 자동 생성 (`report_generator.py`)

---

## 5. 실행 방법 (Windows 기준)

### 사전 준비
1. Python 3.12 가상환경 구성 및 패키지 설치
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. 로컬 MQTT 브로커 설치 ([Eclipse Mosquitto](https://mosquitto.org/download/))
   ```powershell
   winget install -e --id EclipseFoundation.Mosquitto
   ```
3. [MVTec AD `metal_nut`](https://www.mvtec.com/company/research/datasets/mvtec-ad) 데이터셋을 `data/mvtec_ad/metal_nut/` 경로에 배치 후 모델 학습(최초 1회)
   ```powershell
   python -m vision_engine.train_patchcore
   ```

### 원클릭 데모 실행
프로젝트 최상위 폴더의 **`run_demo.bat`**을 실행하면 Mosquitto 상태 확인 → FastAPI 서버 → Vision 시뮬레이터 → 웹 대시보드(`http://127.0.0.1:8000`)가 순서대로 자동 실행됩니다.

### 개별 실험 및 리포트 실행
```powershell
# 1) OpenCV 규칙 기반 베이스라인 측정
python -m vision_engine.baseline_opencv

# 2) PatchCore ONNX 3대 핵심 실험 벤치마크 측정
python -m vision_engine.benchmark_patchcore

# 3) SQLite 누적 데이터 기반 일일 품질 리포트(.md / .csv) 생성
python -m mes_server.report_generator
```

---

## 6. 프로젝트 구조 및 문서

```text
smart-metal-inspection-mes/
├── docs/
│   ├── 01_PRD.md                   # 프로젝트 기획 및 현장 요구사항 정의
│   ├── 02_ARCHITECTURE.md          # 시스템 아키텍처, MQTT 토픽, DB 스키마 명세
│   ├── 03_BENCHMARK_REPORT.md      # 3대 실험 결과 및 스레드 경합 트러블슈팅 리포트
│   └── assets/                     # README용 대시보드 캡처 및 대표 히트맵
├── vision_engine/
│   ├── preprocess.py               # CLAHE 조명 보정 및 이미지 I/O
│   ├── baseline_opencv.py          # 규칙 기반 베이스라인 실험 스크립트
│   ├── train_patchcore.py          # PatchCore 학습, Coreset 압축, ONNX 변환
│   ├── benchmark_patchcore.py      # 조명 강건성·추론 속도·3단계 판정 벤치마크
│   └── infer_simulator.py          # 실시간 라인 투입 시뮬레이터 (MQTT 양방향)
├── mes_server/
│   ├── database.py                 # SQLite 스키마 및 집계 쿼리
│   ├── main.py                     # FastAPI 백엔드, MQTT 구독, WebSocket 브로드캐스트
│   ├── report_generator.py         # 일일 품질 리포트(.md, .csv) 자동 생성기
│   └── static/                     # 오프라인 미니 MES 대시보드 (index.html, app.js)
├── run_demo.bat                    # Windows 원클릭 데모 실행 스크립트
└── requirements.txt
```