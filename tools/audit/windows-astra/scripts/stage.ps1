$c=$env:ASTRA_CAP_SOURCE
$r=$env:ASTRA_CAP_RELEASE
$wg=$env:ASTRA_WG
$ErrorActionPreference='Stop'
if((git -C $c rev-parse HEAD) -ne '914b91596cd119eda85fbc1d3c7ee6ac391b1452'){throw 'check source'}
if((Get-FileHash "$r/scene_viewer.exe").Hash -ne '950B7E5CAD1C33471D8929011F607494205104591AFEECDA855570F8A0329B1A'){throw 'check binary'}
if((Get-FileHash "$wg/scenes/manifests/two-room.json").Hash -ne (Get-FileHash scenes/manifests/two-room.json).Hash){throw 'scene mismatch'}
New-Item -ItemType Directory -Force ../reports,../scripts,../images,../clocks | Out-Null
git -C $c diff > ../reports/capsaicin.patch
$maker="tools/reference/capsaicin/make_scenes.py"
(Get-Content $maker -Raw) -replace "(?m)^WG = .*", "WG = os.environ['ASTRA_WG']" | Set-Content $maker
foreach($folder in 'src','assets','third_party','shader_cache'){
 robocopy "$c/$folder" "native/capsaicin/$folder" /E /XJ /XD .git /XF .git /R:1 /W:1 /NFL /NDL /NJH /NJS
 if($LASTEXITCODE -gt 7){throw 'runtime copy failed'}
}
robocopy "$r" native/build/capsaicin/bin/Release /E /XJ /R:1 /W:1 /NFL /NDL /NJH /NJS
if($LASTEXITCODE -gt 7){throw 'binary copy failed'}
Get-ChildItem native/build/capsaicin/bin/Release -File | Get-FileHash | Select-Object @{n='name';e={Split-Path $_.Path -Leaf}},Hash | ConvertTo-Json > ../reports/cap-binaries.json
python tools/reference/capsaicin/make_scenes.py two-room
