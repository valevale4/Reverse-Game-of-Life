@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
echo Erstellt eine lokale Python-Umgebung und installiert die Pakete aus requirements.txt.
if exist ".venv\Scripts\python.exe" goto packages
py -3.11 -c "import tkinter" >nul 2>&1
if not errorlevel 1 (
 py -3.11 -m venv .venv
) else (
 python -c "import sys,tkinter;assert sys.version_info[:2]==(3,11)" || goto fail
 python -m venv .venv
)
if errorlevel 1 goto fail
:packages
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt || goto fail
call Start.bat test || goto fail
echo Einrichtung erfolgreich. Zum Oeffnen Start.bat doppelklicken.
popd
pause
exit /b 0
:fail
echo Bitte Python 3.11 x64 mit Tcl/Tk, Internetzugang und Schreibrechte pruefen.
popd
pause
exit /b 1
