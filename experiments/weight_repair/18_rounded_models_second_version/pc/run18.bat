@echo off
if not "%~1"=="m" (
  start "photo sessions" /min "%~f0" m
  exit /b
)
cd /d "%~dp0"
set PYTHONUTF8=1
set /p A=<args.txt
"%USERPROFILE%\anaconda3\python.exe" -u run18.py %A% > run18_log.txt 2>&1
exit
