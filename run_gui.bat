@echo off
rem SnowDrive launcher. Double-click this file.
rem The window itself only needs plain Python; it finds the project's environment for the runs by itself.
cd /d "%~dp0"
call "%~dp0find_python.bat" "import tkinter"
if not defined PYW set "PYW=pyw"
start "" "%PYW%" -m gui.launcher
