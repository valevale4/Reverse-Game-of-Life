@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "RUN=python"
if exist ".venv\Scripts\python.exe" set "RUN=.venv\Scripts\python.exe"
"%RUN%" -c "import tkinter,engine; from pysat.solvers import Solver; Solver(name='cadical300').delete();Solver(name='glucose3').delete()" >nul 2>&1
if errorlevel 1 (
 echo Bitte zuerst Einrichten.bat ausfuehren. Hinweise stehen in README.md.
 goto fail
)
if /i "%~1"=="test" (
 "%RUN%" selbsttest.py
) else (
 "%RUN%" demo.py
)
if errorlevel 1 goto fail
popd
exit /b 0
:fail
echo Der Start ist fehlgeschlagen. Bitte die Meldung oben beachten.
if /i not "%~1"=="test" pause
popd
exit /b 1
