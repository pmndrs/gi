Set-Location "$PSScriptRoot/../gi"
$ErrorActionPreference='Stop'
& ../scripts/cap.ps1 cap-b60r2 '' 120
& ../scripts/web.ps1 web-b60r2 gi12-rays 60
& ../scripts/web.ps1 web-b60r3 gi12-rays 60
& ../scripts/cap.ps1 cap-b60r3 '' 120
$env:VITE_RC_VARIANT_TIMING_PAUSE_MS='45000'
$env:VITE_ASTRA_BLACK='1'
& ../scripts/web.ps1 sponza-web-b60r2 gi12-rays 60 -Scene sponza
