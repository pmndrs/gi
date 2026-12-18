import type { WebGPURenderer } from 'three/webgpu';
import type { GIPlatform } from '@pmndrs/gi/core';
import { notifyLab } from './capture.ts';
import { sampleQuality, type QualityRun } from './quality.ts';

interface Run {
    renderer: WebGPURenderer;
    device: GPUDevice;
    gi?: GIPlatform;
    render: () => void;
    move: (frame: number, delta: number) => void;
    texture: () => GPUTexture | null | undefined;
    power: (value: number) => void;
    start: number;
    params: URLSearchParams;
    id: string;
    occluders?: QualityRun['occluders'];
    comparison?: QualityRun['comparison'];
}
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
function percentile(xs: number[], p: number) {
    return xs.slice().sort((a, b) => a - b)[Math.ceil(xs.length * p) - 1];
}

export async function measure(run: Run) {
    const { renderer, device, gi, render, move, params, start, id } = run;
    const warm = Number(params.get('warm') ?? 60);
    // A short late-position rail starts 60 poses earlier to prime the cache.
    // Opening bursts retain the original stationary warmup.
    const railStart = Number(params.get('railStart') ?? 0);
    if (params.has('railStart') && (!params.has('rail') || !Number.isSafeInteger(railStart) || railStart < warm || id !== 'sponza' || !params.has('lights')))
        throw new Error('railStart needs a Sponza lights rail with enough poses for warmup');
    const frames = Number(params.get('frames') ?? 120);
    if (!Number.isInteger(warm) || warm < 1 || !Number.isInteger(frames) || frames < 1) throw new Error('Use positive frame counts.');
    const cpu: number[] = [],
        intervals: number[] = [],
        gpu: number[] = [];
    const times: Record<string, number>[] = [];
    // Pass timestamps are delayed and can skip frames. Preserve the source
    // frame and when we learned its timing. No waits during measurement.
    const pacing = params.has('pacing') ? {
        startMs: 0,
        railStart,
        // Keep both clocks at both endpoints of every interval. The animation
        // timeline is a browser signal, not a completed presentation fence.
        animation: [] as { timestamp: number; callback: number }[],
        frames: [] as { frame: number; hidden: boolean; encodeMs?: number }[],
        passes: [] as { frame: number; received: number; ms: Record<string, number> }[],
        completed: [] as { tick: number; ms: number }[],
    } : undefined;
    const pending: Promise<void>[] = [];
    let previous = 0,
        tick = -warm,
        lastPass = -1,
        loaded = 0;
    document.querySelector('.example-nav')?.remove();
    await new Promise<void>((resolve, reject) => {
        renderer.setAnimationLoop((timestamp: number) => {
            try {
                const now = performance.now();
                if (pacing && tick >= 0) pacing.animation.push({ timestamp, callback: now });
                if (tick === 0) {
                    loaded = now - start;
                    if (pacing) pacing.startMs = performance.timeOrigin + now;
                    lastPass = gi?.stats.frame ?? -1;
                }
                if (tick > 0) intervals.push(now - previous);
                previous = now;
                if (tick === frames) {
                    renderer.setAnimationLoop(null);
                    resolve();
                    return;
                }
                if (tick >= 0 || railStart) move(railStart + tick, 1 / 60);
                render();
                if (tick >= 0) {
                    cpu.push(performance.now() - now);
                    const snapshot = gi?.stats;
                    if (pacing) {
                        pacing.frames.push({ frame: snapshot?.frame ?? tick, hidden: document.hidden, encodeMs: snapshot?.encodeCpuMs });
                        // Submission through JS callback, including any outstanding
                        // GPU queue and callback delay. Separate from GPU timestamps.
                        if (tick % 15 === 0) {
                            const sample = tick;
                            const submitted = performance.now();
                            pending.push(device.queue.onSubmittedWorkDone().then(() => {
                                pacing.completed.push({ tick: sample, ms: performance.now() - submitted });
                            }));
                        }
                    }
                    const passes = snapshot?.passes ?? [];
                    if (passes.length && passes[0].frame > lastPass) {
                        const row: Record<string, number> = {};
                        lastPass = passes[0].frame;
                        for (const { name, gpuMs } of passes) row[name] = (row[name] ?? 0) + (gpuMs ?? 0);
                        pacing?.passes.push({ frame: lastPass, received: tick, ms: row });
                        times.push(row);
                        gpu.push(Object.values(row).reduce((a, b) => a + b, 0));
                    }
                }
                if (params.has('lab') && tick % 30 === 0) notifyLab({ type: 'labProgress', label: 'Settling scene', progress: 0.6 * (tick + warm) / (frames + warm) });
                tick++;
            } catch (e) {
                renderer.setAnimationLoop(null);
                reject(e);
            }
        });
    });
    await device.queue.onSubmittedWorkDone();
    if (pending.length) await Promise.all(pending);
    const stats = gi?.stats;
    const names = new Set(times.flatMap((row) => Object.keys(row)));
    const perPass = Object.fromEntries([...names].map((k) => [k, mean(times.map((row) => row[k] ?? 0))]));
    const summary = {
        fps: 1000 / mean(intervals),
        p95: percentile(intervals, 0.95),
        cpuMs: mean(cpu),
        giMs: gpu.length ? mean(gpu) : null,
        giP95: percentile(gpu, 0.95),
        samples: gpu.length,
        late: intervals.filter((x) => x > 20).length,
        MiB: stats ? Math.round(stats.memory.total / 1048576) : 0,
    };
    if (gi && !gpu.length) throw new Error('Missing GPU timestamps');
    if (params.has('profile') && stats?.counters['radiance-cache'] && !names.has('radiance-cache/gi1 reproject')) {
        throw new Error('Gi1 timings missing. Check the denoiser version and pass labels.');
    }
    const quality =
        (id === 'room' || params.has('quality')) && run.texture() ? await sampleQuality(run, params.has('settle'), params.has('swing') ? 0 : undefined) : undefined;
    const spikes = params.has('spikes');
    const moving = (params.has('moving') || spikes) && id !== 'room' && run.texture()
        ? await sampleQuality(run, false, frames, spikes, params.has('digest'))
        : undefined;
    return {
        moving,
        summary,
        quality,
        perPass,
        pacing,
        loadedWithWarmupMs: loaded,
        stats,
        intervals,
        cpu,
        gpu,
        query: params.toString(),
        width: renderer.domElement.width,
        height: renderer.domElement.height,
        browser: navigator.userAgent,
        adapter: [device.adapterInfo.vendor, device.adapterInfo.architecture, device.adapterInfo.description],
    };
}
