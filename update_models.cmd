@echo off
title TeraTTS-GUI - obnovlenie modeli s Hugging Face
setlocal
set "ROOT=%~dp0"
chcp 65001 >nul
cd /d "%ROOT%"

if not exist "%ROOT%venv\Scripts\python.exe" (
    echo Oshibka: venv ne naiden. Zapustite iz sborki TeraTTS-GUI.
    pause
    exit /b 1
)

call "%ROOT%venv\Scripts\activate.bat"
python -X utf8 "%ROOT%update_models.py" %*
set "CODE=%ERRORLEVEL%"
call "%ROOT%venv\Scripts\deactivate.bat" >nul 2>nul

echo.
if "%CODE%"=="0" (echo Gotovo.) else (echo Zaversheno s oshibkoi (kod %CODE%).)
echo.
pause
exit /b %CODE%
