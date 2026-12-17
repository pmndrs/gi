import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
const dirs = process.argv.slice(2);
if (!dirs.length) throw new Error('Pass one or more result directories.');
const rows = [];
// Exclude initial frames with incomplete lags from the quiet reference.
const windows = [
    { name: 'quiet', start: -50, end: 0 },
    { name: 'spawn', start: 0, end: 5 },
    { name: 'flight', start: 5, end: 26 },
    { name: 'collision', start: 26, end: 55 },
    { name: 'late', start: 55, end: 120 },
];
for (const dir of dirs) {
    for (const file of (await readdir(dir)).filter((f) => f.endsWith('.json')).sort()) {
        const data = JSON.parse(await readFile(join(dir, file), 'utf8'));
        const r = data.lab ?? data;
        if (!r.frames || !r.patches) continue;
        if (r.version !== 1 || r.frames.length !== 180 || r.frames.some((f, i) => f.frame !== i - 60)) throw new Error('Incomplete timeline in ' + file);
        const phases = r.scene === 'classroom' ? [windows[0], { name: 'event', start: 0, end: 120 }] : windows;
        for (const { name, start, end } of phases) {
            const frames = r.frames.filter((f) => f.frame >= start && f.frame < end);
            for (const stage of Object.keys(frames[0].stages)) {
                for (const patch of r.patches) {
                    const samples = frames.map((f) => f.stages[stage][patch.name]);
                    const mean = (field) => {
                        const values = samples.map((s) => s[field]);
                        if (!values.every(Number.isFinite)) throw new Error('Invalid samples in ' + file);
                        return (values.reduce((a, b) => a + b, 0) / values.length).toFixed(8);
                    };
                    rows.push({
                        batch: dir.split(/[\\/]/).at(-1),
                        scene: r.scene ?? 'sponza',
                        method: r.method,
                        event: r.event,
                        window: name,
                        first: start,
                        last: end - 1,
                        stage,
                        area: patch.name,
                        mean: mean('mean'),
                        delta: mean('delta'),
                        reversal: mean('reversal'),
                        reversal4: mean('reversal4'),
                        globalFrames: frames.every((f) => f.reset != null) ? frames.filter((f) => f.reset === 'global').length : '',
                        query: r.query,
                    });
                }
            }
        }
    }
}
if (!rows.length) throw new Error('No lab data found');
const quote = (v) => '"' + String(v).replaceAll('"', '""') + '"';
await writeFile(
    join(dirs.at(-1), 'curtains.csv'),
    [Object.keys(rows[0]).join(','), ...rows.map((row) => Object.values(row).map(quote).join(','))].join('\n') + '\n',
);
console.log(rows.length, 'window measurements');
