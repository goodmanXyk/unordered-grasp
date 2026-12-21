@echo off
rem Graceful Fusion shutdown / Fusion 服务安全停止入口
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_detect.ps1"
exit /b %errorlevel%
