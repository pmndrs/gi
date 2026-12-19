Set-Location "$PSScriptRoot/../gi"
$ErrorActionPreference='Stop'
$wg=$env:ASTRA_WG
foreach($part in 'sponza-intel/main_sponza_1k','sponza-intel-curtains/pkg_a_curtains_1k'){
 robocopy "$wg/assets/downloads/$part" "assets/downloads/$part" /E /XJ /R:1 /W:1 /NFL /NDL /NJH /NJS
 if($LASTEXITCODE -gt 7){throw 'asset copy failed'}
}
New-Item -ItemType Directory -Force assets/downloads/sponza-intel/main_sponza,assets/downloads/sponza-intel-curtains/pkg_a_curtains|Out-Null
Copy-Item "$wg/assets/downloads/sponza-intel/main_sponza/NewSponza_Main_glTF_003.bin" assets/downloads/sponza-intel/main_sponza/
Copy-Item $env:ASTRA_CURTAIN_BIN assets/downloads/sponza-intel-curtains/pkg_a_curtains/
python tools/reference/capsaicin/make_scenes.py sponza
py -3.12 -c "import json,os;from pathlib import Path;p=Path('artifacts/native/capsaicin/scenes/sponza-curtains.gltf');j=json.load(open(p));items=j['buffers']+j['images'];root=Path('assets/downloads').resolve()
for x in items:
 a=root/x['uri'].split('assets/downloads/')[1];assert a.is_file() and a.stat().st_size==x.get('byteLength',a.stat().st_size);x['uri']=os.path.relpath(a,p.parent).replace(chr(92),'/')
p.write_text(json.dumps(j))"
if($LASTEXITCODE){throw 'asset mismatch'}
$f='tools/gpu/pages/radiance-cache-variants-timing/main.ts'
$s=Get-Content $f -Raw
if(!$s.Contains('VITE_ASTRA_BLACK')){$s.Replace('const manifest = loadManifest(id);',"const manifest = loadManifest(id); if(import.meta.env.VITE_ASTRA_BLACK==='1') Object.assign(manifest,{environment:{type:'none'}});")|Set-Content $f}
$env:VITE_ASTRA_BLACK='1'
& ../scripts/cap.ps1 sp-cap-quality GlobalIllumination 360 sponza-curtains
if(!(Get-ChildItem artifacts/native/capsaicin/runs/sp-cap-quality -Filter '*colonnade*.exr')){throw 'wrong native scene'}
Start-Process py -ArgumentList '-3.12 ../scripts/receive.py' -WindowStyle Hidden -RedirectStandardError ../reports/sp-server.log
& ../scripts/web.ps1 sp-capture gi12-rays 300 -Quality -Scene sponza
& ../scripts/masks.ps1 sp-cap sponza-curtains *> ../reports/sp-masks.log
& ../scripts/web.ps1 sponza-web-b60 gi12-rays 60 -Scene sponza
& ../scripts/cap.ps1 sponza-cap-b60 '' 120 sponza-curtains
