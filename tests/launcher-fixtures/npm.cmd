@echo off
if not "%*"=="run dev -- --host 127.0.0.1 --port 5173 --strictPort" exit /b 64
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0listener.ps1" 5173
