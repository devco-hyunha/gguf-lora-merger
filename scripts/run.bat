@echo off
rem scripts/run.bat - double-click launcher: finds/installs Python and numpy, then runs the merge tool.
rem ASCII-only output on purpose: avoids batch file encoding problems.
setlocal EnableExtensions
chcp 65001 >nul

rem Run from the repository root (this file lives in <repo>\scripts)
cd /d "%~dp0.."

rem --- step 1: find a Python 3.10+ interpreter: "py -3" first, then "python" ---
rem PYEXE holds the interpreter only, PYARGS its extra flags, so "%PYEXE%" stays safely quoted everywhere.
set "PYEXE="
set "PYARGS="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && (set "PYEXE=py" & set "PYARGS=-3")
if not defined PYEXE python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PYEXE=python"

if not defined PYEXE goto :install_python

:have_python
rem --- step 2: numpy check, install with pip if missing ---
"%PYEXE%" %PYARGS% -c "import numpy" >nul 2>nul
if errorlevel 1 (
    echo numpy not found, installing with pip...
    "%PYEXE%" %PYARGS% -m pip install numpy
    if errorlevel 1 (
        echo Failed to install numpy. Check your network or install it manually: %PYEXE% %PYARGS% -m pip install numpy
        echo.
        pause
        exit /b 1
    )
)

rem --- step 3: run ---
rem With arguments given (e.g. run.bat merge --model ... --lora ...), pass them straight through, no prompts.
if not "%~1"=="" (
    rem --strata in the arguments: show the PLE note once, still without any prompt.
    echo %* | findstr /i /c:"--strata" >nul && call :strata_note
    "%PYEXE%" %PYARGS% -m qwen4_lora_merger %*
    goto :finished
)

rem No arguments: interactive prompts.
echo === Qwen4 LoRA merger ===
set "MODEL="
set "LORA="
set "LORA2="
set "OUT="
set "STRATA="
call :ask_path MODEL "Model GGUF file (local path, or a hub spec like hf-repo:org/repo/file.gguf)" || goto :prompt_failed
call :ask_path LORA "LoRA file 1" || goto :prompt_failed
call :ask_opt  LORA2 "LoRA file 2 (optional, press Enter to skip)" || goto :prompt_failed
call :ask_opt  OUT "Output path (optional, Enter = default name next to the model)" || goto :prompt_failed
call :ask_yn   STRATA "Use --strata mode (merge, then convert for the Strata engine)? Type y or press Enter for No" || goto :prompt_failed

echo.
echo Model  : %MODEL%
echo LoRA 1 : %LORA%
if defined LORA2 echo LoRA 2 : %LORA2%
if defined OUT   echo Output : %OUT%
echo Strata : %STRATA%
if /i "%STRATA%"=="y" call :strata_note
echo.
rem Build the optional arguments from the answers
set "ADDS="
if defined LORA2 set ADDS=%ADDS% --lora2 "%LORA2%"
if defined OUT   set ADDS=%ADDS% --out "%OUT%"
if /i "%STRATA%"=="y" set ADDS=%ADDS% --strata
set "CONFIRM="
set /p CONFIRM=Start the merge? [Y/n] 
if /i "%CONFIRM%"=="n" (
    echo Cancelled, nothing was run.
    echo.
    pause
    exit /b 0
)

"%PYEXE%" %PYARGS% -m qwen4_lora_merger merge --model "%MODEL%" --lora "%LORA%" %ADDS%
goto :finished

rem --- helper: one-line note shown whenever --strata is on, both in argument mode and interactive mode ---
:strata_note
echo Note: the Strata output has no PLE table. Give the original shard 2
echo       to the engine with --ple (or --ple-gguf) as well.
exit /b 0

rem --- helper: required path input, with one reconfirmation of what was typed ---
:ask_path
setlocal EnableDelayedExpansion
set "VALUE="
set "TRIES=0"
:ask_path_empty
set /p VALUE=%~2: 
if not defined VALUE (
    set /a TRIES+=1
    if !TRIES! geq 5 (
        endlocal
        exit /b 5
    )
    echo   A value is required.
    goto :ask_path_empty
)
echo   You entered: !VALUE!
set "OK="
set /p OK=   Correct? [Y/n] 
if /i "!OK!"=="n" (
    set /a TRIES+=1
    if !TRIES! geq 5 (
        endlocal
        exit /b 5
    )
    goto :ask_path_empty
)
endlocal & set "%~1=%VALUE%"
exit /b 0

rem --- helper: optional path input, Enter keeps it empty; a typed value is returned like :ask_path ---
:ask_opt
setlocal EnableDelayedExpansion
set "VALUE="
set /p VALUE=%~2: 
endlocal & set "%~1=%VALUE%"
exit /b 0

rem --- helper: y/N question, same setlocal/endlocal pattern as :ask_path ---
:ask_yn
setlocal EnableDelayedExpansion
set "VALUE="
set /p VALUE=%~2: 
if /i "%VALUE%"=="y" (
    endlocal & set "%~1=y"
) else (
    endlocal & set "%~1=n"
)
exit /b 0

rem --- Python is missing: try a winget install, otherwise stop with guidance ---
:install_python
echo Python 3.10 or newer was not found on this system.
where winget >nul 2>nul
if errorlevel 1 (
    echo winget is not available here.
    echo Install Python 3.10+ from https://www.python.org/downloads/ ^(check "Add python.exe to PATH"^),
    echo then run this file again.
    echo.
    pause
    exit /b 1
)
echo Trying to install Python 3.12 with winget...
winget install -e --id Python.Python.3.12 --scope user
if errorlevel 1 (
    echo winget install failed ^(company policy, network, or winget problem^).
    echo Install Python 3.10+ from https://www.python.org/downloads/ ^(check "Add python.exe to PATH"^),
    echo then run this file again.
    echo.
    pause
    exit /b 1
)
rem Re-detect; a fresh winget install usually needs a new terminal for PATH to update.
set "PYEXE="
set "PYARGS="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && (set "PYEXE=py" & set "PYARGS=-3")
if defined PYEXE goto :have_python
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PYEXE=python"
if defined PYEXE goto :have_python
echo Python was installed but is not visible in this window.
echo Close this window, open a new one, and run this file again.
echo.
pause
exit /b 1

:prompt_failed
echo Nothing was merged.
echo.
pause
exit /b 1

:finished
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished successfully.) else (echo Finished with errors, exit code %RC%.)
rem Pause so a double-clicked window does not close before the result is read.
pause
endlocal & exit /b %RC%
