/**
 * SRC.4 steps 1.7 and 1.8: the gallery on the rebuilt Split RC solver, measured
 * against its Three.js arm.
 *
 * The page opens the built gallery (`examples/cascades/11-radiance-cascades`) eight
 * times: the lamp gallery and the door scene, each on the Three.js port and
 * on the new solver (`backend=split`), with the second bounce off and on
 * in both (`bounce=off`). Each run holds one still view of the receiver, indirect light only, and measures:
 *
 * - **Brightness**: the receiver's scene-linear luminance, before tone
 *   mapping, averaged over the measured frames.
 * - **Flicker**: how much the displayed image changes from one frame to the
 *   next with nothing moving, as the mean change of a pixel's 8-bit luma.
 *
 * - **Time**: the median GPU time of a whole frame, recorded only. The page
 *   runs headless at 640 x 360 with one ray per 2 x 2 pixels.
 *
 * The page fails if a scene does not run, shows no indirect light, the two
 * arms are far apart at the receiver (more than 2x in brightness), or any
 * part of their images differs (a tile's mean luma by more than 8 of 255). The plan's proposed
 * targets (brightness within 10%, flicker no more than 1.5x the port's) are
 * reported, not enforced: Dennis has not confirmed them.
 *
 * `PAGES_BASE=/gi/ pnpm examples:build`, then
 * `pnpm test:gpu --filter rc-split-gallery`
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl } from '../rc-rail/frame.ts';

type Arm = 'three' | 'split';
type Scene = 'gallery' | 'door';
type Bounce = 'off' | 'on';

interface Capture {
    backend: string;
    width: number;
    height: number;
    pixels: Uint8ClampedArray;
    linearReceiver: { luma: number }[];
    secondBounce: boolean;
    measurement?: { gpuFrameMs: number[]; renderWidth: number; renderHeight: number; probeBytes: number };
}

interface Control {
    render(options: Record<string, unknown>): Promise<Capture>;
}

/** Frames before measuring: the history averages over about 17 frames at the gallery's decay of 0.94. */
const WARM_FRAMES = 150;
const MEASURED_FRAMES = 90;
const TIMED_FRAMES = 60;

/** The arms may differ by this factor in brightness before the page calls it a failure, not a difference. */
const FAR_APART = 2;

/** The plan's proposed phase-1 targets, reported only. */
const PROPOSED = { brightnessWithin: 0.1, flickerAtMost: 1.5 };

/**
 * How far a tile's mean 8-bit luma may differ between the arms' images. The
 * arms trace different rays, so tiles differ by noise; a tile lit in one arm
 * and dark in the other differs by tens.
 */
const TILE_TOLERANCE = 8;

const progress = document.querySelector('output')!;

/** Compares two images of 640 x 360 lumas: the mean difference of a pixel, and the largest difference of an 80 x 45 tile's mean. */
function tileMeans(a: Float32Array, b: Float32Array) {
    const width = 640;
    const height = 360;
    assert(a.length === width * height && b.length === a.length, `the captures are not ${width} x ${height}`);
    const sums = new Float64Array(64);
    let difference = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const delta = a[y * width + x] - b[y * width + x];
            difference += Math.abs(delta);
            sums[Math.floor(y / 45) * 8 + Math.floor(x / 80)] += delta;
        }
    }
    return { meanDifference: difference / a.length, largestTileDifference: Math.max(...Array.from(sums, (sum) => Math.abs(sum) / (80 * 45))) };
}

/** The 8-bit luma of every pixel of a capture. */
function lumaOf(capture: Capture): Float32Array {
    const luma = new Float32Array(capture.width * capture.height);
    for (let pixel = 0; pixel < luma.length; pixel++) {
        luma[pixel] = 0.2126 * capture.pixels[pixel * 4] + 0.7152 * capture.pixels[pixel * 4 + 1] + 0.0722 * capture.pixels[pixel * 4 + 2];
    }
    return luma;
}

async function measure(arm: Arm, scene: Scene, bounce: Bounce) {
    progress.textContent = `Measuring the ${scene} on ${arm}, second bounce ${bounce}…`;
    const iframe = document.createElement('iframe');
    iframe.style.cssText = 'display:block;border:0;width:640px;height:360px';
    const url = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/`, location.origin);
    url.search = new URLSearchParams({ scene, camera: 'receiver', view: 'indirect', resolve: 'native', backend: arm, verify: '1', stride: '2', bounce }).toString();
    iframe.src = url.href;
    document.body.append(iframe);
    try {
        const control = (await waitForRailControl(iframe)) as unknown as Control;
        // One still view: the camera, the lamp and the shutter hold their place.
        const still = { camera: 'receiver', view: 'indirect', advance: false, linearReceiver: true, ...(scene === 'door' ? { door: 'open' } : { cue: 'amber' }) };
        const warm = await control.render({ ...still, frame: 0, frames: WARM_FRAMES });
        assert(warm.backend === arm, `asked for the ${arm} arm, the gallery ran ${warm.backend}`);
        assert(warm.secondBounce === (bounce === 'on'), `${arm}, ${scene}: asked for the second bounce ${bounce}, the gallery reports ${warm.secondBounce}`);
        const brightness: number[] = [];
        let previous: Float32Array | null = null;
        let change = 0;
        let displayLuma = 0;
        for (let frame = 0; frame < MEASURED_FRAMES; frame++) {
            // At the display's size: a smaller capture would average a pixel's flicker away.
            const capture = await control.render({ ...still, frames: 1, captureSize: 'display' });
            assert(capture.linearReceiver.length === 1 && Number.isFinite(capture.linearReceiver[0].luma), `${arm}, ${scene}: no linear sample of the receiver`);
            brightness.push(capture.linearReceiver[0].luma);
            const luma = lumaOf(capture);
            displayLuma += luma.reduce((sum, value) => sum + value, 0) / luma.length / MEASURED_FRAMES;
            if (previous) {
                let sum = 0;
                for (let pixel = 0; pixel < luma.length; pixel++) sum += Math.abs(luma[pixel] - previous[pixel]);
                change += sum / luma.length / (MEASURED_FRAMES - 1);
            }
            previous = luma;
        }
        const mean = brightness.reduce((sum, value) => sum + value, 0) / brightness.length;
        // Whole frames on the GPU, raster and presentation included, where the device can time them.
        const timed = await control.render({ ...still, frames: TIMED_FRAMES, measure: true });
        const times = (timed.measurement?.gpuFrameMs ?? []).filter((ms) => Number.isFinite(ms) && ms > 0).sort((a, b) => a - b);
        return {
            arm,
            scene,
            bounce,
            /** The receiver's scene-linear luminance, averaged over the measured frames. */
            receiverBrightness: mean,
            /** The largest and smallest single-frame brightness over the mean. */
            brightnessRange: [Math.min(...brightness) / mean, Math.max(...brightness) / mean],
            /** The displayed image's mean 8-bit luma. */
            displayLuma,
            /** The mean change of a pixel's 8-bit luma from one frame to the next. */
            frameToFrameChange: change,
            /** The last measured frame's 8-bit luma, pixel by pixel, to compare the arms' images. */
            image: previous!,
            imageSize: [640, 360],
            /** The median GPU time of a whole frame, in milliseconds, or null where the device has no timestamps. */
            gpuFrameMs: times.length ? times[Math.floor(times.length / 2)] : null,
            renderSize: timed.measurement ? [timed.measurement.renderWidth, timed.measurement.renderHeight] : null,
            solverMegabytes: timed.measurement ? timed.measurement.probeBytes / 2 ** 20 : null,
        };
    } finally {
        iframe.remove();
    }
}

const startTime = performance.now();
const runs: Omit<Awaited<ReturnType<typeof measure>>, 'image'>[] = [];
const comparisons: Record<string, unknown>[] = [];
const data = { warmFrames: WARM_FRAMES, measuredFrames: MEASURED_FRAMES, proposedTargets: PROPOSED, runs, comparisons };
let adapter: AdapterSummary | null = null;
try {
    const gpuAdapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    const cases = (['gallery', 'door'] as const).flatMap((scene) => (['off', 'on'] as const).map((bounce) => ({ scene, bounce })));
    for (const { scene, bounce } of cases) {
        const three = await measure('three', scene, bounce);
        const split = await measure('split', scene, bounce);
        for (const { image: _image, ...summary } of [three, split]) runs.push(summary);
        for (const run of [three, split]) {
            assert(run.receiverBrightness > 0.002, `${run.scene} on ${run.arm}, bounce ${run.bounce}: the receiver has no indirect light (${run.receiverBrightness})`);
        }
        // The two images, tile by tile: 8 x 8 tiles of the display. A tile's mean luma must agree
        // between the arms, so an arm that is right at the receiver and wrong elsewhere shows.
        const tiles = tileMeans(three.image, split.image);
        const brightnessRatio = split.receiverBrightness / three.receiverBrightness;
        const flickerRatio = split.frameToFrameChange / three.frameToFrameChange;
        comparisons.push({
            scene,
            bounce,
            /** The new solver's receiver brightness over the port's. */
            brightnessRatio,
            /** The new solver's frame-to-frame change over the port's. */
            flickerRatio,
            /** Mean difference of a pixel's 8-bit luma between the two arms' images. */
            imageDifference: tiles.meanDifference,
            /** The largest difference of a tile's mean luma between the arms, in 8-bit luma. */
            largestTileDifference: tiles.largestTileDifference,
            withinProposedBrightness: Math.abs(brightnessRatio - 1) <= PROPOSED.brightnessWithin,
            withinProposedFlicker: flickerRatio <= PROPOSED.flickerAtMost,
        });
        assert(tiles.largestTileDifference < TILE_TOLERANCE, `${scene}, bounce ${bounce}: a part of the image differs by ${tiles.largestTileDifference.toFixed(1)} of 255 between the arms`);
        assert(brightnessRatio > 1 / FAR_APART && brightnessRatio < FAR_APART, `${scene}, bounce ${bounce}: the new solver's receiver is ${brightnessRatio.toFixed(2)} times the port's brightness`);
    }
    progress.remove();
    reportGpuTest({ status: 'pass', startTime, adapter, data });
} catch (error) {
    progress.remove();
    reportGpuTest({ status: 'fail', startTime, adapter, data, message: error instanceof Error ? error.message : String(error) });
}
