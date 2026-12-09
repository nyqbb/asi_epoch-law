@echo off
rem epoch-law unified launcher (all web/protocol files live in web\).
rem   start-epoch-law.bat [core|web|sanic] [port] [http]
rem   start-epoch-law.bat 11433            compatibility: core on port 11433
rem
rem Choose ONE host mode; do not start core separately for web or sanic.
rem core  = OpenAI + Ollama HTTP protocol only (default 11433)
rem web   = HTML + dispatch + the SAME real protocol core in-process (11433)
rem sanic = Sanic HTML + dispatch + the SAME real protocol core in-process (11433)
rem web http / sanic http additionally starts the config/model.json HTTP responder.
rem Without "http", replies are the local deterministic service, not a public LLM.
rem Python: EL_PYTHON=C:\path\to\python.exe overrides auto-detection;
rem         otherwise Python 3.15 is preferred, then the PATH python.
rem Task/file-model state is written under state\, never authoritative data\.
setlocal
set "ROOT=%~dp0.."
set "PYTHONPATH=%ROOT%\python"
if not defined EL_PYTHON if exist "%LOCALAPPDATA%\Programs\Python\Python315\python.exe" set "EL_PYTHON=%LOCALAPPDATA%\Programs\Python\Python315\python.exe"
if not defined EL_PYTHON (
  for /f "delims=" %%P in ('py -3.15 -c "import sys; print(sys.executable)" 2^>nul') do set "EL_PYTHON=%%P"
)
if not defined EL_PYTHON set "EL_PYTHON=python"
if not "%EL_PYTHON%"=="python" if not exist "%EL_PYTHON%" (
  echo Python not found: %EL_PYTHON%
  echo Set EL_PYTHON to a valid python.exe, or install Python 3.15.
  exit /b 1
)
if not defined EL_STATE_ROOT set "EL_STATE_ROOT=%ROOT%\state"
if not exist "%EL_STATE_ROOT%" mkdir "%EL_STATE_ROOT%"
set "MODE=%~1"
set "PORT=%~2"
set "UPSTREAM=%~3"
if /I "%PORT%"=="http" (
  set "UPSTREAM=http"
  set "PORT="
)
if "%MODE%"=="" set "MODE=core"
if "%MODE%"=="core" goto select_port
if "%MODE%"=="web" goto select_port
if "%MODE%"=="sanic" goto select_port
rem Compatibility with the former ollama\start-epoch-law.bat PORT-only form.
set "PORT=%~1"
set "MODE=core"

:select_port
if not "%PORT%"=="" goto run
set "PORT=11433"

:run
set "FILE_ROOT=%EL_STATE_ROOT%\client\file-model"
set "HOST_ARGS="
set "RESPONDER_STARTED=0"
if /I not "%UPSTREAM%"=="http" goto launch_host
if "%MODE%"=="core" (
  echo http upstream is available with web or sanic, not core mode.
  exit /b 2
)
if not defined EL_MODEL_CONFIG set "EL_MODEL_CONFIG=%ROOT%\config\model.json"
if not exist "%EL_MODEL_CONFIG%" (
  echo Missing %EL_MODEL_CONFIG%
  exit /b 2
)
"%EL_PYTHON%" "%ROOT%\web\file_model_reply.py" --http-config "%EL_MODEL_CONFIG%" --check-config
if errorlevel 1 (
  echo Model configuration check failed; no service was started.
  exit /b 2
)
set "HOST_ARGS=--file-model --file-model-root "%FILE_ROOT%" --no-browser"
start "epoch-law-http-responder" /MIN "%EL_PYTHON%" "%ROOT%\web\file_model_reply.py" --root "%FILE_ROOT%" --watch --http-config "%EL_MODEL_CONFIG%"
set "RESPONDER_STARTED=1"

:launch_host
echo epoch-law mode=%MODE% port=%PORT%
echo   python    %EL_PYTHON%
echo   topology  one selected host; its protocol core is already included
if "%MODE%"=="core" echo   web UI    disabled in core mode; use web or sanic for HTML
if not "%MODE%"=="core" echo   web UI    http://127.0.0.1:%PORT%/
echo   openai    http://127.0.0.1:%PORT%/v1/chat/completions
echo   ollama    http://127.0.0.1:%PORT%/api/chat
echo   health    http://127.0.0.1:%PORT%/health
echo   state     %EL_STATE_ROOT%
if /I "%UPSTREAM%"=="http" (
  echo   model     OpenAI-compatible HTTP via separate file responder; key from environment
) else (
  echo   model     local deterministic service; no Ollama app/public LLM autostart
)
echo   stop      Ctrl+C; HTTP responder stops with this window
if "%MODE%"=="core" "%EL_PYTHON%" -m superintelligence.openai_service --host 127.0.0.1 --port %PORT% --state-root "%EL_STATE_ROOT%"
if "%MODE%"=="web" "%EL_PYTHON%" "%ROOT%\web\server.py" --host 127.0.0.1 --port %PORT% --state-root "%EL_STATE_ROOT%\client" %HOST_ARGS%
if "%MODE%"=="sanic" "%EL_PYTHON%" "%ROOT%\web\sanic_bridge.py" --host 127.0.0.1 --port %PORT% --state-root "%EL_STATE_ROOT%\client" %HOST_ARGS%
if "%RESPONDER_STARTED%"=="1" taskkill /FI "WINDOWTITLE eq epoch-law-http-responder" /T /F >nul 2>&1
endlocal
