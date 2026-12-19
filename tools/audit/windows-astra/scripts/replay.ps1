param([ValidateSet('Setup','Timing','Quality','Sponza','Build','Chandra','Archive','Report')][string]$Step='Report')
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/../gi"
if((git rev-parse HEAD) -ne 'e6b7e0beddcc1c06d394b0fe51d899b0699e0e26'){throw 'Unexpected GI revision'}
$env:VITE_RC_VARIANT_TIMING_PAUSE_MS=''
$env:VITE_ASTRA_BLACK=''
switch($Step){
 Setup {
  if(Test-Path ../reports/cap-binaries.json){throw 'Use a fresh checkout and sibling outputs'}
  pnpm install --frozen-lockfile
  & ../scripts/stage.ps1
  node ../scripts/web-hook.cjs
  node ../scripts/chandra-hook.cjs
  py -3.12 -m pip install --no-deps --target ../pylibs OpenEXR==3.5.5
 }
 Timing {
  & ../scripts/cap.ps1 cap-1
  & ../scripts/web.ps1 web-1
  & ../scripts/series.ps1
 }
 Quality {
  & ../scripts/cap.ps1 cap-gi-quality GlobalIllumination
  & ../scripts/quality.ps1
  & ../scripts/masks.ps1
  & ../scripts/supplement.ps1
 }
 Sponza { & ../scripts/sp.ps1; & ../scripts/bursts.ps1 }
 Build { & tools/reference/chandra/build.ps1 -Root ((Resolve-Path ..).Path+'/chandra-build') }
 Chandra { & ../scripts/chandra.ps1 ch-live *> ../reports/ch-live-upstream.log }
 Archive {
  New-Item -ItemType Directory ../archived/assets -Force|Out-Null
  Expand-Archive bench/results/chandra-sponza-linear.zip ../archived
  Copy-Item ../chandra-build/chandra/assets/sponza.obj ../archived/assets
  & ../scripts/chandra.ps1 ch-archive -Archive
 }
 Report {
  foreach($script in 'stats','compare','report','manifest'){
   py -3.12 "../scripts/$script.py"
   if($LASTEXITCODE){throw "failed $script"}
  }
 }
}
