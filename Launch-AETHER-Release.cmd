@echo off
setlocal
set "AETHER_ROOT=%~dp0"
set "AETHER_EXE=%AETHER_ROOT%build\Release\aether_app.exe"

if not exist "%AETHER_EXE%" (
    echo AETHER Release build was not found. Building it now...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AETHER_ROOT%scripts\build.ps1"
    if errorlevel 1 (
        echo Build failed.
        pause
        exit /b 1
    )
)

start "" "%AETHER_EXE%"
endlocal
