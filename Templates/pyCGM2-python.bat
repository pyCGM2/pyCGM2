@echo off
rem pyCGM2 - sets PYCGM2_PYTHON to the Python interpreter of pyCGM2.
rem It is the interpreter chosen in QTM with the menu pyCGM2 > Python interpreter...,
rem stored in %APPDATA%\pyCGM2\qtm-menu.json: one setting for the menu and the Processing.
set "PYCGM2_PYTHON="
set "PYCGM2_CONFIG=%APPDATA%\pyCGM2\qtm-menu.json"
if not exist "%PYCGM2_CONFIG%" (
    echo [pyCGM2] %PYCGM2_CONFIG% not found.
    echo [pyCGM2] Choose the Python interpreter once in QTM: menu pyCGM2 ^> Python interpreter...
    exit /b 1
)
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "(Get-Content -Raw -LiteralPath $env:PYCGM2_CONFIG | ConvertFrom-Json).python"`) do set "PYCGM2_PYTHON=%%p"
if not exist "%PYCGM2_PYTHON%" (
    echo [pyCGM2] Python interpreter not found: "%PYCGM2_PYTHON%"
    echo [pyCGM2] Choose it again in QTM: menu pyCGM2 ^> Python interpreter...
    exit /b 1
)
echo [pyCGM2] Python: %PYCGM2_PYTHON%
exit /b 0
