@echo off
setlocal EnableExtensions DisableDelayedExpansion
title A-Share Paper - Windows
pushd "%~dp0" || exit /b 1
if not exist "bin\runtime\python.exe" goto :missing
if not exist "bin\app\portable.py" goto :missing
"bin\runtime\python.exe" -I -B -X utf8 -u "bin\app\portable.py"
set "code=%ERRORLEVEL%"
if not "%code%"=="0" pause
popd
exit /b %code%
:missing
echo Please extract the entire ZIP into a local folder before starting.
pause
popd
exit /b 1
