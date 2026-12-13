@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.cmd first. 1>&2
    popd
    exit /b 1
)
".venv\Scripts\python.exe" standalone_viewer.py %*
set "VIEWER_EXIT=%ERRORLEVEL%"
popd
exit /b %VIEWER_EXIT%
