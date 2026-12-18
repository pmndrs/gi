// Diagnostic capture only. Energy is unweighted ray luminance, before
// projection, interpolation and temporal filtering. Each row covers 10 frames.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
const pct = (a,b) => b > 0 ? +(100*a/b).toFixed(2) : null;

for (const file of process.argv.slice(2)) {
    const { lab, query } = JSON.parse(readFileSync(file,'utf8'));
    assert.ok(lab.lookupAges && new URLSearchParams(query).has('park'));
    assert.equal(Object.keys(lab.lookupAges).length,24);
    console.log(query);
    const report = [];
    for (const name of ['Left curtain','Right curtain','Floor']) {
        const window = start => lab.lookupAges[start].patches[name];
        const pre = window(110);
        for (const start of [0,10,110,120,130,140,150,170,200,230]) {
            const { counters, frames } = lab.lookupAges[start];
            assert.equal(frames,10);
            const sample = window(start);
            const { rays, selected, fresh, preChange, predicted, delivered, absoluteError, byLevelAndAge } = sample;
            assert.equal(Object.values(byLevelAndAge).reduce((sum,v)=>sum+v.rays,0), rays);
            const energy = pattern => Object.entries(byLevelAndAge).filter(([bin])=>pattern.test(bin)).reduce((sum,[,v])=>sum+v.energy,0);
            assert.ok(Math.abs(predicted-energy(/./)) < 1e-6 * Math.max(predicted, 1));
            report.push({
                patch:name, from:start,
                paths:Math.round(counters.paths/frames), refused:Math.round(counters.refusedPaths/frames), promoted:Math.round((counters.priorityPromoted??0)/frames),
                tailReuse:pct(counters.tailFromCache,counters.tailFromCache+counters.tailFromLight),
                rays, selected:pct(selected,rays),
                freshVsLit:pct(fresh/selected,pre.fresh/pre.selected), deliveredVsLit:pct(delivered/rays,pre.delivered/pre.rays),
                replayError:pct(absoluteError,delivered),
                preChange:pct(preChange,predicted), ageZero:pct(energy(/\/0$/),predicted), age20plus:pct(energy(/\/20\+$/),predicted),
                fine:pct(energy(/^0\//),predicted), coarse:pct(energy(/^[1-9]\//),predicted), own:pct(energy(/^own$/),predicted),
            });
        }
    }
    console.table(report);
}
