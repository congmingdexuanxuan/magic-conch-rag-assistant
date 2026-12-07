@echo off
if not "%*"=="spring-boot:run" exit /b 64
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\bin\listener.ps1" 8080
