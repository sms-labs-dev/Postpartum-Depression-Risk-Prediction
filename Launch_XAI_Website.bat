@echo off
setlocal EnableExtensions DisableDelayedExpansion

title PPD Risk Prediction Website

pushd "%~dp0"

if errorlevel 1 exit /b 1

set "PPD_PYTHON="

if exist ".ppd-python.local.txt" set /p "PPD_PYTHON="<".ppd-python.local.txt"

if defined PPD_PYTHON if not exist "%PPD_PYTHON%" set "PPD_PYTHON="

if not defined PPD_PYTHON if exist ".venv\Scripts\python.exe" set "PPD_PYTHON=%CD%\.venv\Scripts\python.exe"

if not defined PPD_PYTHON if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PPD_PYTHON=%CONDA_PREFIX%\python.exe"

if not defined PPD_PYTHON set "PPD_PYTHON=python"

"%PPD_PYTHON%" -B "%CD%\launch_website_xai.py" %*

set "PPD_EXIT_CODE=%ERRORLEVEL%"

popd

if /i "%~1"=="--check" exit /b %PPD_EXIT_CODE%

if not "%PPD_EXIT_CODE%"=="0" pause

exit /b %PPD_EXIT_CODE%
