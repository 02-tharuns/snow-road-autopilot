@echo off
REM Collect training data one town at a time.
REM CARLA is started directly IN each town (no map switching), because CARLA 0.9.15
REM can crash when it switches maps.
REM Usage:  run_collect.bat                -> all towns
REM         run_collect.bat Town05 Town02  -> only the towns you list

rem CARLA: next to the project folder (e.g. C:\Pulsemo\WindowsNoEditor), else the usual place.
set CARLA=%~dp0..\WindowsNoEditor\CarlaUE4.exe
if not exist "%CARLA%" set CARLA=C:\Pulsemo\WindowsNoEditor\CarlaUE4.exe
set OUT=C:\Pulsemo\data\raw
set FRAMES=2000

set TOWNS=%*
if "%TOWNS%"=="" set TOWNS=Town01 Town03 Town04 Town05 Town10HD_Opt Town02

cd /d %~dp0
call "%~dp0find_python.bat" "import carla, cv2"
if not defined PY (
    echo No working Python environment found. See requirements.txt for the setup.
    exit /b 1
)
echo Using %PY%
for %%T in (%TOWNS%) do (
    echo.
    echo ===== %%T : starting CARLA directly in this town =====
    taskkill /IM CarlaUE4-Win64-Shipping.exe /F >nul 2>&1
    timeout /t 3 /nobreak >nul
    start "CARLA" "%CARLA%" /Game/Carla/Maps/%%T -ResX=640 -ResY=360
    timeout /t 50 /nobreak >nul
    "%PY%" -m sim.collect_data --towns %%T --frames-per-town %FRAMES% --out "%OUT%"
    taskkill /IM CarlaUE4-Win64-Shipping.exe /F >nul 2>&1
    timeout /t 5 /nobreak >nul
)
echo.
echo All done. Data is in %OUT%
dir "%OUT%\rgb" | find "File(s)"
