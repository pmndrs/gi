Set-Location "$PSScriptRoot/../gi"
$ErrorActionPreference='Stop'
py -3.12 ../scripts/align.py
& ../scripts/cap.ps1 cap-aligned GlobalIllumination 360 aligned
& ../scripts/cap.ps1 cap-b60 '' 120
$env:VITE_RC_VARIANT_TIMING_PAUSE_MS='30000'
& ../scripts/web.ps1 web-b300 gi12-rays 300
& ../scripts/web.ps1 sharc-b300 sharc 300
