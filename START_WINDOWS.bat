@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Put this BAT in the EduRAG folder.
    goto fail
)
if not exist "backend\main.py" (
    echo EduRAG backend not found.
    goto fail
)
if not exist "app.py" (
    echo EduRAG interface not found.
    goto fail
)
set "RAG_DEVICE=cuda"
set "RAG_4BIT=1"
set "HF_HUB_DOWNLOAD_TIMEOUT=120"
set "RAG_API_URL=http://127.0.0.1:8000/api/v1"
if not defined RAG_DATA_DIR set "RAG_DATA_DIR=%CD%\data"
".venv\Scripts\python.exe" -c "import socket,sys; socket.setdefaulttimeout(0.5); ports=[p for p in (8000,8501) if socket.socket().connect_ex(('127.0.0.1',p))==0]; print('Ports already in use:',ports) if ports else None; sys.exit(1 if ports else 0)"
if errorlevel 1 (
    echo Stop the previous EduRAG API and Streamlit windows with Ctrl+C and retry.
    goto fail
)
".venv\Scripts\python.exe" -c "import torch, bitsandbytes; assert torch.cuda.is_available(), 'CUDA is unavailable'; torch.rand(1,device='cuda'); print('GPU:',torch.cuda.get_device_name(0))"
if errorlevel 1 (
    echo CUDA or bitsandbytes check failed. See output above.
    goto fail
)
if not exist "%RAG_DATA_DIR%\metadata.sqlite3" (
    echo Initializing knowledge base...
    ".venv\Scripts\python.exe" -m scripts.seed
    if errorlevel 1 goto fail
)
echo Starting EduRAG API...
start "EduRAG API" cmd /k .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
".venv\Scripts\python.exe" -m scripts.wait_api
if errorlevel 1 (
    echo API did not start. Check the EduRAG API window.
    goto fail
)
echo Starting EduRAG interface...
start "EduRAG Streamlit" cmd /k .venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.headless true --server.address 127.0.0.1
".venv\Scripts\python.exe" -c "import time,urllib.request; exec('for i in range(60):\n try:\n  if urllib.request.urlopen(\'http://127.0.0.1:8501/_stcore/health\',timeout=1).status==200: raise SystemExit(0)\n except Exception: pass\n time.sleep(1)'); raise SystemExit(1)"
if errorlevel 1 (
    echo Streamlit did not start. Check the EduRAG Streamlit window.
    goto fail
)
start "" "http://127.0.0.1:8501"
exit /b 0
:fail
pause
exit /b 1
