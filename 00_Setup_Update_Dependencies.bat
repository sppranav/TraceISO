@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Use the repository's public-index settings for this setup only.
rem This does not modify the user's global pip configuration.
set "PIP_CONFIG_FILE=%~dp0pip-public.ini"

echo ===================================================
echo      TraceISO - Setup / Dependency Update
echo ===================================================
echo.

rem Try each interpreter in turn and take the first that is 3.10 or newer,
rem so an old "python" on PATH does not hide a compatible "py -3".
set "PYTHON_CMD="
set "PYTHON_FOUND="
call :try_python python
if not defined PYTHON_CMD call :try_python py -3
if not defined PYTHON_CMD (
    if defined PYTHON_FOUND (
        echo Error: TraceISO requires Python 3.10 or newer.
        echo Install Python 3.10+ and run this setup again.
    ) else (
        echo Error: Python is not installed or is not available on PATH.
        echo Install Python 3.10+ and run this setup again.
    )
    pause
    exit /b 1
)
rem An existing environment is used as it is, so check its own Python:
rem every pip step below runs with it, not with the interpreter found above.
if exist "venv\Scripts\python.exe" goto :check_venv
%PYTHON_CMD% -c "import sys; print('[Setup] Using Python ' + sys.version.split()[0] + ' at ' + sys.executable)"
set "VENV_PLAN=create"
goto :confirm

:check_venv
venv\Scripts\python.exe -c "import sys; print('[Setup] Using the existing environment in venv: Python ' + sys.version.split()[0] + ' at ' + sys.executable)"
if errorlevel 1 goto :venv_broken
venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 goto :venv_too_old
set "VENV_PLAN=update"

rem Nothing has been written yet: say what setup will do and ask first.
rem An empty or closed input makes choice return 255, which cancels.
:confirm
echo.
echo [Setup] Folder: "%CD%"
if "%VENV_PLAN%"=="create" echo [Setup] A new environment will be created in the venv folder.
if "%VENV_PLAN%"=="update" echo [Setup] The packages in the existing venv folder will be installed or updated.
echo [Setup] Internet access is needed to download packages from the Python Package Index (pypi.org).
echo.
choice /c YN /m "Continue with setup"
if errorlevel 2 goto :cancelled
if "%VENV_PLAN%"=="update" goto :venv_ready
set "STAGE=Creating the virtual environment"
set "NEXT_STEP=make sure this folder is writable and is not inside a ZIP preview, then run this setup again."
echo [Setup] Creating virtual environment...
%PYTHON_CMD% -m venv venv
if errorlevel 1 (
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :failed
)

:venv_ready

set "STAGE=Updating pip"
set "NEXT_STEP=check that this computer can reach pypi.org, then run this setup again."
echo [Setup] Updating pip...
venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 (
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :failed
)

set "STAGE=Installing application dependencies"
set "NEXT_STEP=check that this computer can reach pypi.org and look above for the first package named in an error, then run this setup again."
echo [Setup] Installing application dependencies...
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :failed
)

set "STAGE=Installing GUI dependencies"
set "NEXT_STEP=check that this computer can reach pypi.org, then run this setup again. The launcher window needs PyQt5."
echo [Setup] Installing GUI dependencies...
venv\Scripts\python.exe -m pip install --upgrade PyQt5 PyQt5-sip
if errorlevel 1 (
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :failed
)

set "STAGE=Checking dependency compatibility"
set "NEXT_STEP=the installed packages conflict. Delete the venv folder, then run this setup again to create a clean environment."
echo [Setup] Checking dependency compatibility...
venv\Scripts\python.exe -m pip check
if errorlevel 1 (
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :failed
)

set "STAGE=Recording the installed requirements"
set "NEXT_STEP=make sure the venv folder is writable, then run this setup again."
copy /y "requirements.txt" "venv\.requirements.snapshot" >nul
if errorlevel 1 (
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :failed
)

echo.
echo Setup completed successfully.
echo Next: open 01_TraceISO_Launcher.bat.
echo Normal launchers will now open without contacting package servers.
echo.
pause
exit /b 0

rem LA3 (UI/UX plan 2): every jump here sets STAGE and NEXT_STEP before the
rem stage runs and keeps EXIT_CODE from ERRORLEVEL before the jump. Echoed
rem outside any parenthesised block, so the text is printed as it is.
:failed
echo.
echo Setup failed at: %STAGE% (exit code %EXIT_CODE%).
echo Next step: %NEXT_STEP%
echo.
pause
exit /b 1

:cancelled
echo.
echo Setup cancelled. Nothing was changed.
echo Run this setup again and press Y to continue.
echo.
pause
exit /b 1

:venv_broken
echo.
echo Error: the existing environment in the venv folder does not run.
echo Its Python may have been removed or moved.
goto :venv_guidance

:venv_too_old
echo.
echo Error: the existing environment in the venv folder uses Python older than 3.10.
echo TraceISO requires Python 3.10 or newer.
goto :venv_guidance

:venv_guidance
echo No packages were changed. Rename or delete the venv folder,
echo then run this setup again to create a new environment.
echo.
pause
exit /b 1

rem Sets PYTHON_CMD to the given command if it runs and is Python 3.10+.
:try_python
%* --version >nul 2>&1
if errorlevel 1 exit /b 1
set "PYTHON_FOUND=1"
%* -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [Setup] Skipping %*: TraceISO requires Python 3.10 or newer.
    %* --version
    exit /b 1
)
set "PYTHON_CMD=%*"
exit /b 0
