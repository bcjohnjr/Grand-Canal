@echo off
rem Downloads the weather, solar, river and grid data for the Grand Canal d'Alsace model,
rem then makes GCA_data_upload.zip in this folder. Safe to run again: it resumes.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if "%PY%"=="" (where python >nul 2>nul && set PY=python)
if "%PY%"=="" (
  echo Python 3 was not found. Install it from https://www.python.org/downloads/ and tick "Add to PATH".
  pause
  exit /b 1
)
echo Installing the two packages the script needs...
%PY% -m pip install --quiet --upgrade requests pandas
echo.
echo Downloading. ERA5 weather for 16 years takes the longest (about 20-40 minutes).
%PY% "%~dp0gca_fetch_data.py" %*
echo.
echo Finished. Upload GCA_data_upload.zip from this folder to the chat.
pause
