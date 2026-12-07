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
echo   Worker Node (Rank 1)
echo   Script: %SCRIPT%
echo   Connecting to Master: %MASTER_IP%:%MASTER_PORT%
echo ===================================================
echo.
echo Make sure the Master node has already started Rank 0!
echo.

wsl -d %WSL_DISTRO% -u root -- %VENV_PYTHON% /root/%SCRIPT% --rank 1 --world_size %WORLD_SIZE% --master_ip %MASTER_IP% --master_port %MASTER_PORT%

echo.
echo ===================================================
echo   Training process ended.
echo ===================================================
pause
