@echo off
rem Finds the project's Python and sets PY (python.exe) and PYW (pythonw.exe). Used by the other .bat files.
rem   call "%~dp0find_python.bat" "import torch, carla, cv2"
rem Looks, in this order, for the first one where the given import works:
rem   1. .venv inside the project folder          (snowdrive\.venv)
rem   2. snowdrive-env* next to the project folder (e.g. C:\Pulsemo\snowdrive-env2)
rem   3. Python 3.10 from the py launcher
rem Each candidate is tested, so an environment that Windows blocks or that misses packages is skipped.
set "PY="
set "PYW="
set "FP_TEST=%~1"
if "%FP_TEST%"=="" set "FP_TEST=import sys"

call :try "%~dp0.venv"
if defined PY goto :eof
for /d %%D in ("%~dp0..\snowdrive-env*") do if not defined PY call :try "%%~fD"
if defined PY goto :eof
py -3.10 -c "%FP_TEST%" >nul 2>nul || goto :eof
for /f "delims=" %%E in ('py -3.10 -c "import sys; print(sys.executable)"') do set "PY=%%E"
for %%E in ("%PY%") do set "PYW=%%~dpEpythonw.exe"
goto :eof

:try
if not exist "%~1\Scripts\python.exe" goto :eof
"%~1\Scripts\python.exe" -c "%FP_TEST%" >nul 2>nul || goto :eof
set "PY=%~1\Scripts\python.exe"
set "PYW=%~1\Scripts\pythonw.exe"
goto :eof
