@echo off
cd /d "%~dp0"
if not exist "%~dp0main.py" (
  echo [ERROR] main.py not found. Extract the whole zip to a folder first ^(do not run from inside the zip^).
  pause
  exit /b 1
)
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
set "PYVER="
if defined PY for /f "tokens=2" %%v in ('%PY% -V 2^>^&1') do set "PYVER=%%v"
if not defined PYVER (
  echo.
  echo [ERROR] Python is not installed.
  echo         Windows only has the Microsoft Store shortcut named "python", which cannot run programs.
  echo.
  echo   1. Download "Windows installer ^(64-bit^)" from https://www.python.org/downloads/
  echo   2. On the first setup screen, CHECK "Add python.exe to PATH", then Install Now
  echo   3. Close this window and run install.bat again
  echo.
  pause
  exit /b 1
)
%PY% -c "import cv2, numpy, mss, PyQt6.QtWidgets" 2>nul
if errorlevel 1 (
  echo [ERROR] Required packages are missing. Run install.bat first.
  pause
  exit /b 1
)
set "PYW="
where pyw >nul 2>nul && set "PYW=pyw -3"
if not defined PYW ( where pythonw >nul 2>nul && set "PYW=pythonw" )
if defined PYW (
  start "" %PYW% "%~dp0main.py"
) else (
  start "" %PY% "%~dp0main.py"
)
echo Started. Look for the tray icon at the bottom-right of the taskbar.
echo If nothing appears, run run_console.bat and check buffaura.log
timeout /t 4 >nul
