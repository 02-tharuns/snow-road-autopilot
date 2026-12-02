@echo off
REM Extra training data: sharp bends and single-path corners, from the TRAINING towns only
REM (Town02 stays unseen). One fresh CARLA per town, at most ~4 minutes of collecting per town.
rem CARLA: next to the project folder (e.g. C:\Pulsemo\WindowsNoEditor), else the usual place.
set CARLA=%~dp0..\WindowsNoEditor\CarlaUE4.exe
if not exist "%CARLA%" set CARLA=C:\Pulsemo\WindowsNoEditor\CarlaUE4.exe
set OUT=C:\Pulsemo\data\bends
set FRAMES=500

set TOWNS=%*
if "%TOWNS%"=="" set TOWNS=Town01 Town03 Town05 Town10HD_Opt Town04

cd /d %~dp0
call "%~dp0find_python.bat" "import carla, cv2"
if not defined PY (
    echo No working Python environment found. See requirements.txt for the setup.
    exit /b 1
)
echo Using %PY%
for %%T in (%TOWNS%) do (
    echo.
    echo ===== %%T : bends and corners =====
    taskkill /IM CarlaUE4-Win64-Shipping.exe /F >nul 2>&1
    timeout /t 3 /nobreak >nul
    start "CARLA" "%CARLA%" -ResX=640 -ResY=360
    timeout /t 50 /nobreak >nul
    "%PY%" -m sim.collect_data --bends --save-every 2 --max-minutes 4 --towns %%T --frames-per-town %FRAMES% --out "%OUT%"
    taskkill /IM CarlaUE4-Win64-Shipping.exe /F >nul 2>&1
    timeout /t 5 /nobreak >nul
)
echo.
echo All done. Data is in %OUT%
dir "%OUT%\rgb" | find "File(s)"
