@echo off
setlocal
cd /d "%~dp0"

set "TARGET_PROJECT=%~1"
if "%TARGET_PROJECT%"=="" set "TARGET_PROJECT=%~dp0studio_workspace"

echo ==================================================
echo  CueCraft Studio (with Local AI Worker)
echo  Project: %TARGET_PROJECT%
echo  URL    : http://127.0.0.1:8200
echo ==================================================
echo.
"%~dp0.venv\Scripts\soundforge.exe" ui "%TARGET_PROJECT%" --port 8200 --worker-port 8100 --with-worker --browser
pause
