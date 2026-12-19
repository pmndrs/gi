param([string]$Name,[string]$View='', [int]$Frames=360,[string]$Scene='two-room')
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/../gi"
$exe=(Get-Process -Id $PID).Path
$base='tools/reference/capsaicin/run-capsaicin.ps1'
$shim='tools/reference/capsaicin/astra-local.ps1'
$script=(Get-Content $base -Raw).Replace('Start-Process -FilePath','Start-Process -WindowStyle Hidden -FilePath')
if(!$View){$script=$script.Replace("'--benchmark-capture-frames','true'","'--benchmark-capture-frames','false'")}
$script | Set-Content $shim
$ext=if($Scene -eq 'sponza-curtains'){'gltf'}else{'glb'}
$glb=(Resolve-Path "artifacts/native/capsaicin/scenes/$Scene.$ext").Path
if(Test-Path "artifacts/native/capsaicin/runs/$Name"){throw 'fresh name needed'}
$args2=@('-NoProfile','-File',$shim,'-Renderer','gi','-ExternalScene',$glb,'-Camera','1','-EnvironmentMap','0','-Width','1280','-Height','720','-Frames',"$Frames",'-TimingFirstFrame','60','-RunName',$Name)
if($View){$args2+=@('-DebugView',$View,'-RenderOptions','gi1_disable_specular_materials=true')}
node tools/reference/bench-lock.ts run --cpu-timed --cool-below 62 --clock-file "../clocks/$Name.json" --what $Name -- $exe @args2 *> "../reports/$Name.log"
Get-Content "../reports/$Name.log" -Tail 8
$dir="artifacts/native/capsaicin/runs/$Name"
if(Test-Path "$dir/run.json"){if(!$View){python tools/reference/capsaicin/summarize.py $dir > "../reports/$Name.groups.txt"}; Get-ChildItem $dir | Format-Table Name,Length}else{throw 'no output'}
