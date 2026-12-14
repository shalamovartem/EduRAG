@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m scripts.evaluate_hf --limit 20
pause
