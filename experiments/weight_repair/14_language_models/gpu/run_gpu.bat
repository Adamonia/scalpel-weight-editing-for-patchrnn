@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY="
for %%P in ("%USERPROFILE%\Downloads\repcov\.venv\Scripts\python.exe" "%OneDrive%\Downloads\repcov\.venv\Scripts\python.exe" "%OneDrive%\Pobrane\repcov\.venv\Scripts\python.exe" "%USERPROFILE%\repcov\.venv\Scripts\python.exe" "%USERPROFILE%\anaconda3\python.exe") do call :try "%%~P"
for /d %%E in ("%USERPROFILE%\anaconda3\envs\*") do call :try "%%~E\python.exe"
if not defined PY (
  echo NO PYTHON WITH CUDA AND TRANSFORMERS FOUND > log.txt
  type log.txt
  pause
  exit /b 1
)
echo Python: %PY%
echo Running. The output goes to log.txt. Time: about 5 to 15 minutes.
echo Python: %PY% > log.txt
"%PY%" -u gpu_ft.py %* >> log.txt 2>&1
type log.txt
exit /b 0
:try
if defined PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import torch,transformers;assert torch.cuda.is_available()" >nul 2>&1
if not errorlevel 1 set "PY=%~1"
exit /b 0
