param([string]$Name='ch-live',[switch]$Archive)
Set-Location "$PSScriptRoot/../gi"
$ErrorActionPreference='Stop'
if(Test-Path "../reports/$Name.json"){throw 'fresh name needed'}
if($Archive){
 $env:GI_CHANDRA_ROOT=(Resolve-Path ../archived).Path
 $env:GI_CHANDRA_LINEAR="$env:GI_CHANDRA_ROOT/diffuse.rgb32f"
 $env:GI_CHANDRA_PRIMARY="$env:GI_CHANDRA_ROOT/primary.u8"
 $env:GI_CHANDRA_SPECULAR="$env:GI_CHANDRA_ROOT/specular.rgb32f"
}else{
 & tools/reference/chandra/run.ps1 -BuildRoot (Resolve-Path ../chandra-build).Path -OutputDirectory "../images/$Name-upstream"
}
$env:VITE_RC_CHANDRA_NATIVE_ONLY='1'
$env:VITE_ASTRA_CH=$Name
if(!(Get-NetTCPConnection -LocalPort 53991 -State Listen -ErrorAction SilentlyContinue)){Start-Process py -ArgumentList '-3.12 ../scripts/receive.py' -WindowStyle Hidden -RedirectStandardError "../reports/$Name-server.log"}
node tools/reference/bench-lock.ts run --cpu-timed --cool-below 62 --clock-file "../clocks/$Name.json" --what $Name -- node tools/gpu/run.ts --gpu nvidia --filter rc-chandra --json "../reports/$Name.json" --out "../images/$Name" *> "../reports/$Name.log"
Get-Content "../reports/$Name.log" -Tail 6
