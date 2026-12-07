param(
    [string]$ScriptName = "ddp_train_wifi.py",
    [string]$MasterIp = "192.168.1.100",
    [int]$MasterPort = 29500,
    [int]$WorldSize = 2,
    [string]$WslDistro = "Ubuntu-24.04",
    [string]$VenvPython = "/root/ddp_env/bin/python"
)

Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  Master Node (Rank 0)" -ForegroundColor Cyan
Write-Host "  Script: $ScriptName"
Write-Host "  Master: $($MasterIp):$MasterPort"
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Waiting for worker node (Rank 1) to connect..."
Write-Host ""

wsl -d $WslDistro -u root -- $VenvPython /root/$ScriptName --rank 0 --world_size $WorldSize --master_ip $MasterIp --master_port $MasterPort

Write-Host ""
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  Training process ended." -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Read-Host "Press Enter to close"
