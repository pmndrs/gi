import { cp, mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';

const assets = 'examples/audit/local';
await mkdir(assets, { recursive: true });
for (const folder of ['ultra-light', 'curtains']) {
    await cp('node_modules/@pmndrs/sponza/' + folder, assets + '/' + folder, { recursive: true });
}
if (process.argv[2]) {
    for (const name of ['classroom.glb', 'classroom-camera.json']) {
        await cp(resolve(process.argv[2], name), assets + '/' + name);
    }
}
