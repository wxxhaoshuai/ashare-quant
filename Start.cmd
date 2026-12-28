@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if /i "%~1"=="--install" goto research
py -3 -I -c "import sys;sys.exit(sys.version_info < (3,9))" >nul 2>&1
if not errorlevel 1 (
  py -3 -I -B -X utf8 start.py %*
  goto done
)
where python.exe 2>nul | findstr /i /v /c:"WindowsApps" >nul
if errorlevel 1 goto bundled
python -I -c "import sys;sys.exit(sys.version_info < (3,9))" >nul 2>&1
if errorlevel 1 goto bundled
python -I -B -X utf8 start.py %*
goto done
:research
py -3.12 -I -c "import sys" >nul 2>&1
if not errorlevel 1 (
  py -3.12 -I -B -X utf8 start.py %*
  goto done
)
where python.exe 2>nul | findstr /i /v /c:"WindowsApps" >nul
if errorlevel 1 (
  echo Install Python 3.12 first. For the offline demo, open demo\index.html.
  goto failed
)
python -I -B -X utf8 start.py %*
goto done
:bundled
if not exist "demo\index.html" (
  echo Extract the entire ZIP first.
  goto failed
)
if /i "%~1"=="--no-open" goto success
start "" "%CD%\demo\index.html"
:done
if errorlevel 1 goto failed
:success
popd
exit /b 0
:failed
echo Open demo\index.html to view the offline replay.
popd
pause
exit /b 1
