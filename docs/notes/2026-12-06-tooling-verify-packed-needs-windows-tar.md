## Tooling and environment

- **`pnpm verify:packed` fails from Git Bash on Windows: its `tar` reads `C:\...` as a remote host.** The unpack step stops with "tar (child): Cannot connect to C: resolve failed". Windows' own `tar` (bsdtar) handles the path: run `PATH=/c/Windows/System32:$PATH pnpm verify:packed` from Git Bash, or run it from PowerShell. Source: #121, `tools/release/verify-packed.ts` (the `tar -xzf` call), Windows 11.
