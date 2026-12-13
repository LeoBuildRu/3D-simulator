@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
cd web || goto failed
call npm ci || goto failed
call npm run build || goto failed
popd
exit /b 0

:failed
popd
exit /b 1
