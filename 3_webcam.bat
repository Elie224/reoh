@echo off
cd /d "%~dp0"
.venv\Scripts\python roeh.py %*
if errorlevel 1 pause
