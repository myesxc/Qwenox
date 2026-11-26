@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_decode_win.ps1" %*
if errorlevel 1 pause
