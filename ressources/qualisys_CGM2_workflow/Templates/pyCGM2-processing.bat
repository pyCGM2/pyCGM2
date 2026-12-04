@echo off
rem pyCGM2 - QTM Processing: gait cycle analysis and Word report.
rem Run by QTM in the session folder (session.xml and c3d files exported by "Generate Session").
call "%~dp0pyCGM2-python.bat" || goto :error
"%PYCGM2_PYTHON%" -m pyCGM2.Apps.Commands.rullThemAllCommands QTM CGM Processing %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo [pyCGM2] Processing ended with errors or anomalies - see pyCGM2-QTM-CGM2-Processing.log in
echo          %CD%
pause
exit /b 1
