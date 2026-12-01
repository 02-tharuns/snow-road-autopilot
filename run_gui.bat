@echo off
rem SnowDrive launcher. Double-click this file (it uses the project's Python environment).
cd /d "%~dp0"
set PY=C:\Pulsemo\snowdrive-env\Scripts\pythonw.exe
if not exist "%PY%" set PY=pythonw
start "" "%PY%" -m gui.launcher
