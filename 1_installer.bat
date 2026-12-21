@echo off
cd /d "%~dp0"
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY="%USERPROFILE%\anaconda3\python.exe""
if not defined PY echo Python 3.10 ou plus est introuvable.& goto erreur
if not exist .venv\Scripts\python.exe %PY% -m venv .venv || goto erreur
echo Installation de PyTorch pour la RTX 5060 (plusieurs Go)...
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto erreur
.venv\Scripts\python -m pip install -r requirements.txt || goto erreur
.venv\Scripts\python -c "import torch; x=torch.ones(64,64,device='cuda'); print('Carte OK :', torch.cuda.get_device_name(0), float((x@x).sum()))" || goto erreur
echo.
echo Roeh est installee.
pause
exit /b 0
:erreur
echo.
echo L'installation a echoue. Copie le message ci-dessus a Claude.
pause
exit /b 1
