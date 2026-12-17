// Build an offline, scene-specific view of the two validated response reports.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
const dir = process.argv[2];
if (!dir) throw new Error('Pass the receiver benchmark output directory.');
const reports = ['directional', 'adaptive'].map((name) => read(join(dir, name + '-response.json')));
const fixture = read(new URL('./throw-fixture.json', import.meta.url));
const { patches } = read(new URL('./throw-bounces.json', import.meta.url));
const material = (p) => p.surfaces.map(({ id, mesh, material }) => ({ id, mesh, material }));
const data = patches.map((p, index) => {
    const pair = reports.map((report) => report.regions.find((r) => r.patch === p.name));
    if (pair.some((r) => !r?.trace || r.trace.length !== p.total.length)) throw new Error('Regenerate both response reports with --score.');
    const { x, y, w, h } = fixture.patches[index];
    return {
        name: p.name, bounds: [x * fixture.width, y * fixture.height, w * fixture.width, h * fixture.height].map(Math.round),
        surfaces: material(p), points: p.points, reference: p.total, original: pair[0].trace, candidate: pair[1].trace,
    };
});
const html = readFileSync(new URL('./light-response.html', import.meta.url), 'utf8');
writeFileSync(join(dir, 'light-response.html'), html.replace('<!--trace-->', () => JSON.stringify(data).replaceAll('<', '\\u003c')));
