param([string]$Prefix='cap',[string]$Scene='two-room')
Set-Location "$PSScriptRoot/../gi"
$ErrorActionPreference='Stop'
$file=(Resolve-Path native/capsaicin/src/core/src/render_techniques/gi1/gi1.frag).Path
$before=[IO.File]::ReadAllBytes($file)
$s=[IO.File]::ReadAllText($file)
$line='output.lighting = float4(emissiveRadiance + diffuse, 1.0f);'
if(!$s.Contains($line)){throw 'resolve changed'}
try {
 foreach($item in @(@('world','world'),@('albedo','materialBRDF.albedo'),@('normals','normal * 0.5f + 0.5f'))){
  [IO.File]::WriteAllText($file,$s.Replace($line,("output.lighting = float4("+$item[1]+", 1.0f);")))
  & ../scripts/cap.ps1 "$Prefix-$($item[0])" GlobalIllumination 360 $Scene
 }
}finally{[IO.File]::WriteAllBytes($file,$before)}
