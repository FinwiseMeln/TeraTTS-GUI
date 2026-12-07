@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "venv\Scripts\pythonw.exe" (
    echo ERROR: venv\Scripts\pythonw.exe not found. Restore or install the portable environment.
    pause
    popd
    exit /b 1
)
if exist "venv\pyvenv.cfg" if exist "python\python.exe" (
    set "pypath=home = %~dp0python"
    powershell -NoProfile -Command "$p='venv\pyvenv.cfg'; $s=[IO.File]::ReadAllText($p) -replace '(?m)^home\s*=.*$', $env:pypath; [IO.File]::WriteAllText($p,$s,[Text.UTF8Encoding]::new($false))"
)
set "PATH=%~dp0venv\Scripts;%~dp0ffmpeg;%PATH%"
set "PYTHONUTF8=1"
set "TRANSFORMERS_VERBOSITY=error"
if not exist "app\teratts_gui.py" (
    echo ERROR: app\teratts_gui.py not found.
    pause
    popd
    exit /b 1
)
cd /d "%~dp0"
start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0app\teratts_gui.py"
popd
endlocal
