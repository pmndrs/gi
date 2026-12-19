param([string]$Name,[string]$Variant='gi12-rays',[int]$Count=300,[switch]$Quality,[string]$Scene='two-room')
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/../gi"
$env:VITE_RC_VARIANTS=$Variant
$env:VITE_RC_VARIANT_SCENES=$Scene
$env:VITE_RC_VARIANT_TIMING_WARM_FRAMES='60'
$env:VITE_RC_VARIANT_TIMING_TIMED_FRAMES="$Count"
$env:VITE_ASTRA_QUALITY=if($Quality){$Name}else{''}
if(Test-Path "../reports/$Name.json"){throw 'use fresh name'}
node tools/reference/bench-lock.ts run --cpu-timed --cool-below 62 --clock-file "../clocks/$Name.json" --what $Name -- node tools/gpu/run.ts --gpu nvidia --filter radiance-cache-variants-timing --json "../reports/$Name.json" --out "../images/$Name" *> "../reports/$Name.log"
Get-Content "../reports/$Name.log" -Tail 9 | ForEach-Object {$_.Substring(0,[Math]::Min(220,$_.Length))}
if($LASTEXITCODE){throw 'web failure'}
