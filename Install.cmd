@echo off
call "%~dp0Start.cmd" --install %*
exit /b %errorlevel%
