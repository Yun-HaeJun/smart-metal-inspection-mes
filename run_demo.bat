@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto NO_VENV

echo [1/4] MQTT 브로커 1883 포트 상태 확인 중...
netstat -ano | findstr ":1883 " >nul
if errorlevel 1 goto START_MQTT
echo       Mosquitto 1883 포트 정상 실행 중 확인.
goto START_MES

:START_MQTT
if exist "C:\Program Files\mosquitto\mosquitto.exe" goto RUN_MQTT
echo [경고] Mosquitto가 실행 중이 아니며 기본 경로에서도 찾지 못했습니다.
echo        수동으로 Mosquitto를 켠 뒤 다시 실행해 주세요.
pause
exit /b 1

:RUN_MQTT
echo       Mosquitto가 꺼져 있어 새 창에서 실행합니다.
start "Mosquitto MQTT Broker" cmd /k ""C:\Program Files\mosquitto\mosquitto.exe" -v"
timeout /t 2 /nobreak >nul

:START_MES
echo [2/4] Mini MES 서버 시작 중...
start "Mini MES Server" cmd /k ".venv\Scripts\python.exe -m uvicorn mes_server.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul

echo [3/4] Vision AI 라인 시뮬레이터 시작 중...
start "Vision AI Simulator" cmd /k ".venv\Scripts\python.exe -m vision_engine.infer_simulator --interval 1.5"
timeout /t 2 /nobreak >nul

echo [4/4] 웹 브라우저에서 대시보드 열기...
start http://127.0.0.1:8000

echo.
echo 데모 실행 완료! 종료하려면 열린 서버/시뮬레이터 창을 닫아 주세요.
pause
exit /b 0

:NO_VENV
echo [오류] .venv 가상환경을 찾을 수 없습니다. 프로젝트 루트에서 실행해 주세요.
pause
exit /b 1