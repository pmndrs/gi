## Tooling and environment

- **In Git Bash, `MSYS_NO_PATHCONV=1 pnpm …` breaks the pnpm shim** (`Cannot find module 'C:\c\Program Files\nodejs\node_modules\corepack\dist\pnpm.js'`), so it doesn't work for `PAGES_BASE=/gi/` either. Setting the variable from Node does: `node -e "process.env.PAGES_BASE='/gi/'; require('child_process').execSync('pnpm examples:build', {stdio:'inherit'})"`. Source: #192, Windows, Git Bash.
