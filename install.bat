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
echo Using: %PY%
%PY% -c "import sys,struct;print('Python',sys.version.split()[0],'/',struct.calcsize('P')*8,'bit');print('Path:',sys.executable)"
if errorlevel 1 (
  echo [ERROR] Python does not run. If the Microsoft Store opens, install Python from https://www.python.org instead.
  pause
  exit /b 1
)
%PY% -c "import struct,sys;sys.exit(0 if struct.calcsize('P')==8 else 1)"
if errorlevel 1 (
  echo.
  echo [ERROR] This is 32-bit Python. PyQt6 has no 32-bit version.
  echo         Uninstall it and install "Windows installer ^(64-bit^)" from https://www.python.org
  pause
  exit /b 1
)
%PY% -c "import sys;sys.exit(0 if sys.version_info[:2]>=(3,9) else 1)"
if errorlevel 1 (
  echo [ERROR] Python is too old. Install 64-bit Python 3.10 or newer.
  pause
  exit /b 1
)

echo.
echo Installing packages... (full log: install_log.txt)
%PY% -m pip install --upgrade pip > install_log.txt 2>&1
%PY% -m pip install --only-binary=:all: -r requirements.txt >> install_log.txt 2>&1
if errorlevel 1 (
  echo First attempt failed, retrying as user install... >> install_log.txt
  %PY% -m pip install --user --only-binary=:all: -r requirements.txt >> install_log.txt 2>&1
)
%PY% -c "import cv2, numpy, mss, PyQt6.QtWidgets; print('OK - all packages loaded. Now run run.bat')" >> install_log.txt 2>&1
if errorlevel 1 (
  type install_log.txt
  echo.
  echo [ERROR] Package install failed. Send install_log.txt to whoever gave you this program.
  echo   - "No matching distribution" / "Could not find a version": usually 32-bit or unusual Python
  echo   - "Connection" / "SSL" / "timed out": network blocks pypi.org ^(PC room, company, school, VPN^)
  echo   - "Access is denied" / "Permission": run install.bat as administrator
  pause
  exit /b 1
)
echo OK - all packages installed. Now run run.bat
pause
