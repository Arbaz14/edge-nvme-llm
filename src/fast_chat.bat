@echo off
set "PY=%~dp0..\.venv_pytorch\Scripts\python.exe"
set "APP=%~dp0fast_chat.py"
if "%*"=="" (
    "%PY%" "%APP%"
) else (
    "%PY%" "%APP%" %*
)
pause
