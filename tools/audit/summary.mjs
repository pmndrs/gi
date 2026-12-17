// Regenerate a compact table from the per-run JSON without discarding the original traces.
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const root = process.argv[2] ?? 'bench/results/incoming/audit';
const rows = [];
for (const file of (await readdir(root)).filter((name) => name.endsWith('.json')).sort()) {
    const run = JSON.parse(await readFile(join(root, file), 'utf8'));
    if (file === 'sphere-score.json' || file === 'multi-score.json') continue;
    if (!run.summary && Array.isArray(run.regions) && Array.isArray(run.swings)) continue;
    const p = new URLSearchParams(run.query);
    // Exclude startup smoke checks and the Shadow Tree development-server
    // trials that fell back to a main-thread BVH build.
    if (p.get('frames') === '50' || (p.has('shadow') && !p.has('prod') && !p.has('bay'))) continue;
    const q = run.quality?.summary;
    const { fps, p95, late, giMs, MiB, cpuMs } = run.summary;
    const scene = p.has('shadow') ? 'shadow-tree' : (p.get('scene') ?? 'sponza');
    const filters = Object.entries(run.perPass ?? {}).filter(([k]) => k.includes('/gi1 '));
    const method = p.get('method') ?? (p.get('gi') === '0' ? 'direct' : 'cache');
    const cache = run.stats?.counters?.['radiance-cache'];
    rows.push({
        scene,
        method,
        shot: run.mode ?? (p.has('profileThrow') ? 'throw' : p.has('rail') ? 'rail' : p.has('swing') ? 'swing' : scene === 'room' ? 'step' : 'fixed'),
        renderWidth: run.width,
        renderHeight: run.height,
        displayHeight: run.output?.[1],
        frames: run.intervals.length,
        fps,
        p95Ms: p95,
        over20ms: late,
        cpuMs,
        giTimedMs: giMs,
        giSamples: run.gpu.length,
        giP95Ms: run.summary.giP95,
        primaryTraceMs: run.perPass?.['radiance-cache/PopulateScreenProbesCells (trace)'],
        sharcBounce1Ms: run.perPass?.['radiance-cache/SharcBounce1'],
        sharcBounce2Ms: run.perPass?.['radiance-cache/SharcBounce2'],
        sharcLightMs: run.perPass?.['radiance-cache/SharcLight'],
        emitters: cache?.['explicit emitters'],
        sourceTriangles: cache?.['emitter triangles'],
        candidateTriangles: cache?.['emitter candidates'],
        hitOnlyOverflow: cache?.['hit-only overflow'],
        maxShadowRays: cache?.['shadow rays at most'],
        indirectRegions: cache?.['indirect receiver regions'],
        emitterTraceMs: run.perPass?.['radiance-cache/TraceEmitters'],
        emitterListMs: run.perPass?.['radiance-cache/BuildLightLists'],
        samplePairs: run.emitterWork?.pairs,
        inactivePairs: run.emitterWork?.inactive,
        tracedPairs: run.emitterWork?.traced,
        stochasticPairs: run.emitterWork?.stochastic,
        listFraction: run.emitterWork?.listFraction,
        stationaryPairs: run.emitterWork?.stationary,
        staggeredPairs: run.emitterWork?.staggered,
        emitterResolveMs: run.perPass?.['radiance-cache/ResolveEmitters'],
        sphereTraceMs: run.perPass?.['radiance-cache/TraceSphere'],
        sphereResolveMs: run.perPass?.['radiance-cache/ResolveSphere'],
        gi1ReprojectMs: run.perPass?.['radiance-cache/gi1 reproject'],
        interpolateMs: run.perPass?.['radiance-cache/InterpolateScreenProbes'],
        gi1IncludedMs: filters.length ? filters.reduce((s, [, v]) => s + v, 0) : undefined,
        giMiB: MiB,
        meanIrradiance: q?.mean,
        relativeDelta: q?.relativeDelta,
        relativeRms: q?.relativeRms,
        peakDelta: q?.peakDelta,
        p99Reversal: q?.p99Reversal,
        peakReversal: q?.peakReversal,
        receiverTileFraction: run.moving?.summary?.receiverTileFraction,
        receiverP99Reversal: run.moving?.summary?.receiverP99Reversal,
        receiverPeakReversal: run.moving?.summary?.receiverPeakReversal,
        movingPeakReversal: run.moving?.summary?.peakReversal,
        movingP99Reversal: run.moving?.summary?.p99Reversal,
        displayReceiverP99: run.moving?.spikes?.display?.receiver?.p99Reversal,
        displayReceiverPeak: run.moving?.spikes?.display?.receiver?.peakReversal,
        displayPeak: run.moving?.spikes?.display?.all?.peakReversal,
        movingPeakDelta: run.moving?.summary?.peakDelta,
        plateau: q?.plateau,
        delayFrames: q?.delayFrames,
        amplitude: q?.amplitude,
        tail30: q?.tail30,
        probeRays: run.stats?.counters?.['radiance-cache']?.['probe rays at most'],
        splitLanes: Object.values(run.stats?.counters ?? {}).find((c) => c['screen ray lanes'])?.['screen ray lanes'],
        suggestedProbes: run.suggestedProbes,
        rise90: q?.rise90,
        fall10: q?.fall10,
        unassigned: run.probes?.cascades.reduce((s, c) => s + c.unassigned, 0),
        query: run.query,
    });
}
const cell = (value) => (typeof value === 'number' ? Number(value.toFixed(6)) : value == null ? '' : '"' + value.replaceAll('"', '""') + '"');
const csv = [Object.keys(rows[0]).join(','), ...rows.map((row) => Object.values(row).map(cell).join(','))].join('\n');
await writeFile(join(root, 'summary.csv'), csv + '\n');
console.log(rows.length + ' runs');
