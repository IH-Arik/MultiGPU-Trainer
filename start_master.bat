@echo off
setlocal

set SCRIPT=%1
if "%SCRIPT%"=="" set SCRIPT=ddp_train_wifi.py

set MASTER_IP=%2
if "%MASTER_IP%"=="" set MASTER_IP=192.168.1.100

set MASTER_PORT=29500
set WORLD_SIZE=2
set WSL_DISTRO=Ubuntu-24.04
set VENV_PYTHON=/root/ddp_env/bin/python

echo ===================================================
echo   Master Node (Rank 0)
echo   Script: %SCRIPT%
echo   Master: %MASTER_IP%:%MASTER_PORT%
echo ===================================================
echo.
echo Waiting for worker node (Rank 1) to connect...
echo.

wsl -d %WSL_DISTRO% -u root -- %VENV_PYTHON% /root/%SCRIPT% --rank 0 --world_size %WORLD_SIZE% --master_ip %MASTER_IP% --master_port %MASTER_PORT%

echo.
echo ===================================================
echo   Training process ended.
echo ===================================================
pause
