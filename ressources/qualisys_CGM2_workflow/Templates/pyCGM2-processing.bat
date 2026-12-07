@echo off
rem pyCGM2 - QTM Processing: gait cycle analysis and Word report.
rem Run by QTM in the session folder (session.xml and c3d files exported by "Generate Session").
rem
rem QTM captures the output of the program and only reads it at the end: the console output
rem (pyCGM2 and OpenSim, several hundred kB) would fill that pipe and block the run. It is
rem written to a file of the session folder instead, and opened in Notepad if the step fails.
set "PYCGM2_CONSOLE=%CD%\pyCGM2-QTM-CGM2-Processing-console.log"
rem session folder too deep for Windows (260 characters): console output in the temporary folder
type nul > "%PYCGM2_CONSOLE%" 2>nul || set "PYCGM2_CONSOLE=%TEMP%\pyCGM2-QTM-CGM2-Processing-console.log"
rem "Report template" field of the session: file name looked for in this folder, then in pyCGM2
set "PYCGM2_QTM_TEMPLATES=%~dp0"
call "%~dp0pyCGM2-python.bat" > "%PYCGM2_CONSOLE%" 2>&1 || goto :error
"%PYCGM2_PYTHON%" -m pyCGM2.Apps.Commands.rullThemAllCommands QTM CGM Processing %* >> "%PYCGM2_CONSOLE%" 2>&1
if errorlevel 1 goto :error
exit /b 0

:error
start "" notepad.exe "%PYCGM2_CONSOLE%"
exit /b 1
