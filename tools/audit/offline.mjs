// Create a portable copy of the inspector with two synchronized recordings.
// Usage: node tools/audit/offline.mjs baseline.json candidate.json comparison.html
import { readFile, writeFile } from 'node:fs/promises';

const [first, second, out] = process.argv.slice(2);
if (!first || !second || !out?.endsWith('.html')) throw new Error('Specify two lab JSON files and a new .html destination.');
const template = await readFile(new URL('../../examples/audit/lab.html', import.meta.url), 'utf8');
const pair = await Promise.all(
    [first, second].map(async (file) => {
        const data = JSON.parse(await readFile(file, 'utf8'));
        const report = data.lab ?? data;
        if (report.version !== 1 || !report.shots?.length) throw new Error('Missing version 1 lab recording in ' + file);
        return report;
    }),
);
const identity = (r) => JSON.stringify([r.scene ?? 'sponza', r.width, r.height, r.event, r.camera, r.projection, r.patches, r.frames.map((f) => [f.frame, f.transforms])]);
if (identity(pair[0]) !== identity(pair[1])) throw new Error('Scene, camera, event, regions or transforms differ.');
const records = JSON.stringify(pair).replaceAll('<', '\\u003c');
const tag = '<script type="application/json" id="saved-pair">' + records + '</script>';
await writeFile(
    out,
    template.replace('<body>', () => '<body>' + tag),
    { flag: 'wx' },
);
