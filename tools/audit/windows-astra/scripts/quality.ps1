Set-Location "$PSScriptRoot/../gi"
$receiver=Start-Process py -ArgumentList '-3.12 ../scripts/receive.py' -WindowStyle Hidden -PassThru -RedirectStandardError ../reports/receiver.log
& ../scripts/web.ps1 web-quality gi12-rays 300 -Quality
& ../scripts/web.ps1 sharc-quality sharc 300 -Quality

& ../scripts/cap.ps1 cap-depth VisibilityDepth
