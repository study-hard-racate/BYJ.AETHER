@echo off
setlocal
set "AETHER_ROOT=%~dp0"
set "QTC_EXE=%AETHER_ROOT%third_party\QtCreator\bin\qtcreator.exe"
set "QTC_SETTINGS=%AETHER_ROOT%.qtcreator-ready"
set "PATH=%AETHER_ROOT%third_party\QtCreator\bin;%PATH%"

if not exist "%QTC_EXE%" (
    echo Qt Creator was not found: %QTC_EXE%
    pause
    exit /b 1
)

if not exist "%QTC_SETTINGS%" mkdir "%QTC_SETTINGS%"
start "" "%QTC_EXE%" -settingspath "%QTC_SETTINGS%" "%AETHER_ROOT%CMakeLists.txt"
endlocal
