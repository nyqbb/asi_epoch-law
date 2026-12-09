@echo off
setlocal
set "EL_HOME=%~dp0"
set "PYTHONPATH="
python "%~dp0superintelligence.pyz" %*
exit /b %ERRORLEVEL%
