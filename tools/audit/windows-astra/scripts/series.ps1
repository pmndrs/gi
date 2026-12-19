$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/../gi"
& ../scripts/web.ps1 sharc-1 sharc
& ../scripts/web.ps1 sharc-2 sharc
& ../scripts/web.ps1 web-2
& ../scripts/cap.ps1 cap-2
& ../scripts/cap.ps1 cap-3
& ../scripts/web.ps1 web-3
& ../scripts/web.ps1 sharc-3 sharc
& ../scripts/web.ps1 web-b60 gi12-rays 60
& ../scripts/web.ps1 sharc-b60 sharc 60
