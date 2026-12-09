@echo off
setlocal EnableExtensions EnableDelayedExpansion
set "EL_HOME=%~dp0"
set "EL_BIN_DIR=%~dp0"
if not defined EL_PYTHON if exist "%LOCALAPPDATA%\Programs\Python\Python315\python.exe" set "EL_PYTHON=%LOCALAPPDATA%\Programs\Python\Python315\python.exe"
if not defined EL_PYTHON set "EL_PYTHON=python"
if not defined EL_STATE_ROOT set "EL_STATE_ROOT=%EL_HOME%state"
set "ARGS="
set "UPSTREAM="
:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="http" (set "UPSTREAM=http") else (set ARGS=!ARGS! "%~1")
shift
goto parse_args
:args_done
if /I not "%UPSTREAM%"=="http" goto launch
if not defined EL_MODEL_CONFIG set "EL_MODEL_CONFIG=%EL_HOME%config\model.json"
"%EL_PYTHON%" "%EL_BIN_DIR%client.pyz" reply --http-config "%EL_MODEL_CONFIG%" --check-config
if errorlevel 1 exit /b 2
set "FILE_ROOT=%EL_STATE_ROOT%\client\file-model"
start "epoch-law-bin-http-responder" /MIN "%EL_PYTHON%" "%EL_BIN_DIR%client.pyz" reply --root "%FILE_ROOT%" --watch --http-config "%EL_MODEL_CONFIG%"
set "HOST_ARGS=--file-model --file-model-root "%FILE_ROOT%" --no-browser"
:launch
"%EL_PYTHON%" "%EL_BIN_DIR%client.pyz" --host 127.0.0.1 --port 11433 --state-root "%EL_STATE_ROOT%\client" %HOST_ARGS% %ARGS%
set "RC=%ERRORLEVEL%"
if defined HOST_ARGS taskkill /FI "WINDOWTITLE eq epoch-law-bin-http-responder" /T /F >nul 2>&1
exit /b %RC%
