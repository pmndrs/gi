/**
 * Example 11's Sponza with the sun's light at a ray's hit taken two ways:
 * a traced shadow ray (exact, the rebuilt solver's default) and the
 * renderer's shadow map (the `sunShadowMap` opt-in, the Three.js port's
 * default). This page says how far the two pictures differ.
 *
 * The solver is stochastic, so two runs of one setting differ too. Each
 * comparison is therefore given beside that floor: the traced setting run
 * twice. A difference near the floor is noise; one well above it is the
 * shadow map.
 *
 * Pictures are compared as displayed (tone mapped, 8 bits a channel), in
 * levels of 0 to 255, on the picture with everything in it (`lit`) and on the
 * bounce light alone (`indirect`), where the sun at a hit is all there is.
 *
 * `PAGES_BASE=/gi/ pnpm examples:build`, then
 * `pnpm test:gpu --filter rc-split-sponza-sun`
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl } from '../rc-rail/frame.ts';

/** The display's size; the picture is rendered at half of it each way, as the demo does. */
const WIDTH = 1920;
const HEIGHT = 1080;
/** Frames a view is held before its picture is taken: the probes' history has settled well before. */
const SETTLE_FRAMES = 300;
/** Frames after switching what the picture shows, for the upscaler's history to follow. */
const SWITCH_FRAMES = 40;

/** Where the camera stands: the demo's opening view, and three places on the scripted walk, each held still. */
const VIEWS = [
    { name: 'opening view', camera: 'receiver', frame: 0 },
    { name: 'walk, frame 90', camera: 'rail', frame: 90 },
    { name: 'walk, frame 270', camera: 'rail', frame: 270 },
    { name: 'walk, frame 450', camera: 'rail', frame: 450 },
] as const;

const SHOWN = ['lit', 'indirect'] as const;
type Shown = (typeof SHOWN)[number];

const ARMS = [
    { name: 'rebuilt, traced', backend: 'split', sunAtHits: 'traced' },
    { name: 'rebuilt, traced again', backend: 'split', sunAtHits: 'traced' },
    { name: 'rebuilt, shadow map', backend: 'split', sunAtHits: 'shadowMap' },
    { name: 'port, traced', backend: 'three', sunAtHits: 'traced' },
    { name: 'port, traced again', backend: 'three', sunAtHits: 'traced' },
    { name: 'port, shadow map', backend: 'three', sunAtHits: 'shadowMap' },
] as const;
type ArmName = (typeof ARMS)[number]['name'];

interface Picture { width: number; height: number; pixels: Uint8ClampedArray }

/** How two pictures differ, in display levels (0 to 255) of brightness. */
interface Difference {
    /** Mean brightness of the first picture, for scale. */
    meanLevel: number;
    /** Mean of the second minus the first: above 0, the second is brighter overall. */
    meanShift: number;
    /** Mean size of the difference a pixel. */
    meanAbsolute: number;
    /** Share of pixels that differ by more than 8 levels, which an eye can see side by side. */
    shareOver8: number;
    /** The largest mean shift over any 32 x 32 pixel block: the worst patch. */
    worstBlockShift: number;
}

function luma(pixels: Uint8ClampedArray, index: number): number {
    return 0.2126 * pixels[index] + 0.7152 * pixels[index + 1] + 0.0722 * pixels[index + 2];
}

const BLOCK = 32;

function difference(first: Picture, second: Picture): Difference {
    assert(first.width === second.width && first.height === second.height, 'the two pictures are not the same size');
    const { width, height } = first;
    const blocksAcross = Math.ceil(width / BLOCK);
    const blockSums = new Float64Array(blocksAcross * Math.ceil(height / BLOCK));
    const blockCounts = new Uint32Array(blockSums.length);
    let level = 0, shift = 0, absolute = 0, over8 = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const index = (y * width + x) * 4;
            const a = luma(first.pixels, index);
            const delta = luma(second.pixels, index) - a;
            level += a;
            shift += delta;
            absolute += Math.abs(delta);
            if (Math.abs(delta) > 8) over8++;
            const block = Math.floor(y / BLOCK) * blocksAcross + Math.floor(x / BLOCK);
            blockSums[block] += delta;
            blockCounts[block]++;
        }
    }
    let worst = 0;
    for (let block = 0; block < blockSums.length; block++) {
        const mean = blockSums[block] / blockCounts[block];
        if (Math.abs(mean) > Math.abs(worst)) worst = mean;
    }
    const count = width * height;
    return { meanLevel: level / count, meanShift: shift / count, meanAbsolute: absolute / count, shareOver8: over8 / count, worstBlockShift: worst };
}

const progress = document.querySelector('output')!;

interface ArmPictures { pictures: Record<string, Picture>; sunShadowMapInUse: boolean | undefined }

function key(view: string, shown: Shown): string {
    return `${view} / ${shown}`;
}

async function runArm(arm: (typeof ARMS)[number]): Promise<ArmPictures> {
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${WIDTH}px;height:${HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({ verify: '1', scene: 'sponza', backend: arm.backend, resolve: 'upscale', camera: 'receiver', sunAtHits: arm.sunAtHits });
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    try {
        const control = await waitForRailControl(frame);
        const pictures: Record<string, Picture> = {};
        let sunShadowMapInUse: boolean | undefined;
        for (const view of VIEWS) {
            progress.textContent = `Sponza on the ${arm.name} solver, ${view.name}…`;
            const pose = { camera: view.camera, frame: view.frame, advance: false } as const;
            for (const [turn, shown] of SHOWN.entries()) {
                const run = await control.render({ ...pose, view: shown, frames: turn === 0 ? SETTLE_FRAMES : SWITCH_FRAMES, captureSize: 'display', backToBack: true, occupancy: true });
                assert(run.backend === arm.backend, `asked for ${arm.backend}, the example ran ${run.backend}`);
                pictures[key(view.name, shown)] = { width: run.width, height: run.height, pixels: run.pixels };
                sunShadowMapInUse = (run.occupancy as { sunShadowMapInUse?: boolean } | undefined)?.sunShadowMapInUse;
            }
        }
        return { pictures, sunShadowMapInUse };
    } finally {
        const unloaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }));
        frame.src = 'about:blank';
        await unloaded;
        frame.remove();
    }
}

/** Lays out, for each view, the bounce light traced, from the shadow map, and their difference times 8 about mid grey. */
function show(traced: ArmPictures, mapped: ArmPictures): void {
    const cellHeight = Math.floor(window.innerHeight / VIEWS.length);
    const cellWidth = Math.min(Math.floor(window.innerWidth / 3), Math.floor((cellHeight * WIDTH) / HEIGHT));
    const grid = document.createElement('div');
    grid.style.cssText = `display:grid;grid-template-columns:repeat(3, ${cellWidth}px);`;
    for (const view of VIEWS) {
        const first = traced.pictures[key(view.name, 'indirect')];
        const second = mapped.pictures[key(view.name, 'indirect')];
        const delta = new Uint8ClampedArray(first.pixels.length);
        for (let index = 0; index < delta.length; index += 4) {
            for (let channel = 0; channel < 3; channel++) delta[index + channel] = 128 + 8 * (second.pixels[index + channel] - first.pixels[index + channel]);
            delta[index + 3] = 255;
        }
        for (const pixels of [first.pixels, second.pixels, delta]) {
            const canvas = document.createElement('canvas');
            canvas.width = first.width;
            canvas.height = first.height;
            canvas.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(pixels), first.width, first.height), 0, 0);
            canvas.style.cssText = `width:${cellWidth}px;height:${Math.round((cellWidth * HEIGHT) / WIDTH)}px;display:block;`;
            grid.append(canvas);
        }
    }
    document.body.append(grid);
}

const startTime = performance.now();
const comparisons: Record<string, Record<string, Difference>> = {};
const data: Record<string, unknown> = { width: WIDTH, height: HEIGHT, settleFrames: SETTLE_FRAMES, comparisons };
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    const arms = {} as Record<ArmName, ArmPictures>;
    for (const arm of ARMS) arms[arm.name] = await runArm(arm);
    assert(arms['rebuilt, shadow map'].sunShadowMapInUse === true, 'the rebuilt solver was asked to read the shadow map and did not');
    assert(arms['rebuilt, traced'].sunShadowMapInUse === false, 'the rebuilt solver was asked to trace and read the shadow map');

    const pairs: [string, ArmName, ArmName][] = [
        ['rebuilt: two traced runs (the floor)', 'rebuilt, traced', 'rebuilt, traced again'],
        ['rebuilt: traced to shadow map', 'rebuilt, traced', 'rebuilt, shadow map'],
        ['port: two traced runs (the floor)', 'port, traced', 'port, traced again'],
        ['port: traced to shadow map', 'port, traced', 'port, shadow map'],
        ['shadow map: rebuilt to port', 'rebuilt, shadow map', 'port, shadow map'],
        ['traced: rebuilt to port', 'rebuilt, traced', 'port, traced'],
    ];
    for (const [name, first, second] of pairs) {
        comparisons[name] = {};
        for (const view of VIEWS) {
            for (const shown of SHOWN) comparisons[name][key(view.name, shown)] = difference(arms[first].pictures[key(view.name, shown)], arms[second].pictures[key(view.name, shown)]);
        }
    }
    progress.remove();
    show(arms['rebuilt, traced'], arms['rebuilt, shadow map']);
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    progress.remove();
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
