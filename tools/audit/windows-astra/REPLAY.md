# Replaying the Windows calibration

From this results branch, use a fresh destination with sibling scripts and gi folders. The runner checks GI e6b7e0be. Use PowerShell 7, Node 24, pnpm 10, Python 3.12 with NumPy and Pillow, and a working python command. For Chandra install the prerequisites in [the reference notes](../../../docs/radiance-cascades/chandra.md).

Set ASTRA_CAP_SOURCE to the patched Capsaicin v1.3 source root and ASTRA_CAP_RELEASE to its Release directory. The staging script verifies the recorded viewer hash. Set ASTRA_WG to the local asset root containing scenes/manifests and assets/generated plus assets/downloads. ASTRA_CURTAIN_BIN should point to NewSponza_Curtains_glTF.bin. Run from the repository root.

```powershell
$dest = Join-Path $HOME ("astra-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory $dest
Copy-Item tools/audit/windows-astra/scripts "$dest/scripts" -Recurse
git clone --no-hardlinks . "$dest/gi"
Set-Location "$dest/gi"
git checkout --detach e6b7e0be
foreach ($step in 'Setup','Timing','Quality','Sponza','Build','Chandra','Archive','Report') {
    pwsh -NoProfile -File ../scripts/replay.ps1 $step
    if ($LASTEXITCODE) { throw "Check $step" }
}
```

Setup copies the runtime and patches the scene builder and two WebGPU pages in the fresh checkout. Diagnostic captures temporarily change the copied native resolve shader, then restore its bytes. Quality-only readbacks use a loopback receiver on port 53991. Native timing disables frame dumps. The Chandra step runs the upstream capture and GPU fixture in one shell. Archive verifies the bundled reference separately.

The original run overlapped dependency downloads with tests. Replay runs serially. Inspect individual reports and clock verdicts before using any timing. The failed GeometryNormal dump, the fallback FlyingWorld scene and failed WebGPU setup attempts were excluded. Report regenerates derived results from full local outputs. The shared package contains summaries, hashes, clocks and selected PNGs only.
