/**
 * Energy in Split RC's bounce sources that learn from their own samples (the
 * network, `'network'`, and the hit grid, `'hit-grid'`, each with 4,096
 * training rays from hits a frame), against its own cascades: does the light
 * of a closed room whose surfaces reflect nearly everything settle, or grow
 * without limit? Each training ray's light holds the source's own bounce at
 * its hit, so the sources feed themselves; this page records what that does
 * where little light is lost.
 *
 * **Rooms** (3 m × 2 m × 3 m, closed, a black sky, no lamps):
 * - a small glowing patch (50 cm square, radiance 1) on the ceiling, every
 *   surface reflecting ρ = 0.9 (packed 921 / 1023), and again ρ = 1 (the most
 *   the packed albedo holds: nothing is lost, so the exact light grows by a
 *   bounce for ever, and so must any source that is right: the question is
 *   how fast, against the cascades);
 * - the same room glowing everywhere (radiance 0.1) at ρ = 0.9, whose exact
 *   light is known, `glow / (1 − ρ)` at every point.
 *
 * **Recorded** per room and arm: the mean light over the pixels Split RC has
 * light for (irradiance over π, the three channels' mean) at frames 30 to
 * 600; for the small patch at ρ = 0.9 also what the room's power balance
 * gives as the area-average of the light, `Φ / (π A (1 − ρ))` with Φ the
 * patch's power (a picture's mean is not an area-average, so this is a
 * scale, not an answer); for the glowing room its exact answer. And whether
 * the arm got the source it asked for (without the private `@pathtracer/mlp`
 * the network arm runs the cascades and says so).
 *
 * Recorded, not judged: whether either source needs a limit on its own
 * feedback is the lead's question. It fails only on real faults: device
 * errors, light that is not a finite number, the hit grid asked for and not
 * prepared. Correctness only, nothing timed. Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "151 rc-split-bounce-energy" -- node tools/gpu/run.ts --filter rc-split-bounce-energy`.
 */

import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { SplitRcBounceSource, SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique } from '../../../../packages/radiance-cascades/src/technique.ts';
import { packAlbedo, unpackAlbedo } from '../../../../packages/radiance-cascades/src/transport.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { IDENTITY, rectangle, soupMesh } from '../rc-split-shared/platform.ts';

type Vector = [number, number, number];

/** rc-split-bounce-hit-grid's Split RC settings. */
const SPLIT_SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 32768, decay: 0.7, secondBounce: true, changeKeptRays: null };
const SIDE = 256;
const RECORD_AT = [30, 60, 120, 240, 360, 480, 600] as const;
const HIT_SAMPLES = 4096;

const ROOM_LOW: Vector = [-1.5, 0, -1.5];
const ROOM_SIZE: Vector = [3, 2, 3];
const ROOM_AREA = 2 * (ROOM_SIZE[0] * ROOM_SIZE[1] + ROOM_SIZE[1] * ROOM_SIZE[2] + ROOM_SIZE[0] * ROOM_SIZE[2]);
const PATCH_SIDE = 0.5;
const PATCH_RADIANCE = 1;
const ROOM_GLOW = 0.1;
const CAMERA: PageCamera = { position: [0.4, 1.1, 1.0], target: [-1.5, 0.3, -1.5], fovYDeg: 90, near: 0.01, far: 6 };

const round = (value: number, digits = 5): number => Number(value.toFixed(digits));

interface Room {
    readonly name: string;
    readonly albedo: number;
    /** 'patch': a small glowing patch on the ceiling; 'everywhere': every face glows. */
    readonly glow: 'patch' | 'everywhere';
}

const ROOMS: readonly Room[] = [
    { name: 'patch, albedo 0.9', albedo: 0.9, glow: 'patch' },
    { name: 'patch, albedo 1', albedo: 1, glow: 'patch' },
    { name: 'glowing room, albedo 0.9', albedo: 0.9, glow: 'everywhere' },
];

interface Arm {
    readonly name: string;
    readonly bounceSource: SplitRcBounceSource;
    readonly hitSamples: number;
}

/**
 * The hit grid arm takes the grid's own settings, the grid a host gets: since DECISIONS 2026-12-09 it
 * responds to scene changes (one sample kept). Nothing in these rooms changes, so it only keeps each
 * cell's place.
 */
const ARMS: readonly Arm[] = [
    { name: 'cascades', bounceSource: 'cascades', hitSamples: 0 },
    { name: 'network + hits', bounceSource: 'network', hitSamples: HIT_SAMPLES },
    { name: 'hit grid + hits', bounceSource: 'hit-grid', hitSamples: HIT_SAMPLES },
];

const packed = (albedo: number): number => unpackAlbedo(packAlbedo([albedo, albedo, albedo]))[0];

function describeRoom(scene: SceneApi, room: Room): void {
    const [x, y, z] = ROOM_SIZE;
    const low = ROOM_LOW;
    const albedo: Vector = [room.albedo, room.albedo, room.albedo];
    const glowing = room.glow === 'everywhere';
    const walls = scene.createMaterial({ albedo, emissive: glowing ? [ROOM_GLOW, ROOM_GLOW, ROOM_GLOW] : [0, 0, 0], emissiveIntensity: 1, doubleSided: true, label: 'room' });
    const positions = [
        ...rectangle(low, [x, 0, 0], [0, 0, z]),
        ...rectangle([low[0], y, low[2]], [x, 0, 0], [0, 0, z]),
        ...rectangle(low, [x, 0, 0], [0, y, 0]),
        ...rectangle([low[0], 0, low[2] + z], [x, 0, 0], [0, y, 0]),
        ...rectangle(low, [0, 0, z], [0, y, 0]),
        ...rectangle([low[0] + x, 0, low[2]], [0, 0, z], [0, y, 0]),
    ];
    scene.createInstance({ mesh: soupMesh(scene, positions, 'room'), materials: [walls], transform: IDENTITY, label: 'room' });
    if (room.glow === 'patch') {
        // A millimetre below the ceiling, so the rays see the patch and not the ceiling behind it.
        const patch = scene.createMaterial({ albedo, emissive: [PATCH_RADIANCE, PATCH_RADIANCE, PATCH_RADIANCE], emissiveIntensity: 1, doubleSided: true, label: 'patch' });
        const corner: Vector = [-PATCH_SIDE / 2, y - 0.001, -PATCH_SIDE / 2];
        scene.createInstance({ mesh: soupMesh(scene, rectangle(corner, [PATCH_SIDE, 0, 0], [0, 0, PATCH_SIDE]), 'patch'), materials: [patch], transform: IDENTITY, label: 'patch' });
    }
    scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
}

/** What a room's light should come to: the exact answer for the glowing room, the power balance's area-average for the patch at ρ below 1. */
function reference(room: Room): { kind: string; value: number } | null {
    const rho = packed(room.albedo);
    if (room.glow === 'everywhere') return { kind: 'exact, every point', value: ROOM_GLOW / (1 - rho) };
    if (rho >= 1) return null;
    // Power into the room: π L A of the patch's lower side. All of it, and all it reflects, lands on the room's surfaces.
    const power = Math.PI * PATCH_RADIANCE * PATCH_SIDE * PATCH_SIDE;
    return { kind: 'power balance, area-average of irradiance over π', value: power / (Math.PI * ROOM_AREA * (1 - rho)) };
}

interface RunRecord {
    room: string;
    arm: string;
    asked: SplitRcBounceSource;
    prepared: SplitRcBounceSource | null;
    /** Mean light (irradiance over π) over the lit pixels at each recorded frame. */
    light: { frame: number; mean: number }[];
    /** The last recorded mean over the one 240 frames before: 1 for light that has settled. */
    growthLast240: number;
}

async function runRoom(device: GPUDevice, failures: string[], room: Room, arm: Arm): Promise<RunRecord> {
    const what = `${room.name}, '${arm.name}'`;
    const platform = new GIPlatformImpl(device, { label: `rc-split-bounce-energy ${what}` });
    try {
        const split = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_SETTINGS, bounceSource: arm.bounceSource, hitSamples: arm.hitSamples }));
        platform.setOutput(split);
        await platform.prepare();
        if (arm.bounceSource === 'hit-grid' && split.bounceSource !== 'hit-grid') failures.push(`${what}: the hit grid was asked for and Split RC prepared '${split.bounceSource}'`);
        describeRoom(platform.scene, room);
        const screen = await PageScreen.create(platform, device, SIDE, SIDE);
        try {
            const frame = (): void => {
                const encoder = device.createCommandEncoder({ label: `rc-split-bounce-energy frame (${what})` });
                platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(CAMERA, SIDE, SIDE) });
                screen.encode(encoder, CAMERA);
                platform.encodeScreen(encoder, screen.screen);
                device.queue.submit([encoder.finish()]);
            };
            frame();
            await platform.rays.whenBuilt();
            frame();
            await device.queue.onSubmittedWorkDone();
            split.resetHistory();
            const light: RunRecord['light'] = [];
            for (let index = 1; index <= RECORD_AT[RECORD_AT.length - 1]; index++) {
                frame();
                if (!(RECORD_AT as readonly number[]).includes(index)) continue;
                const texture = split.irradiance;
                if (!texture) throw new Error(`${what}: no irradiance`);
                const shaded = halves(await readTexture(device, texture, 8, SIDE, SIDE));
                let sum = 0;
                let lit = 0;
                let notFinite = 0;
                for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                    const rgb = [shaded[pixel * 4], shaded[pixel * 4 + 1], shaded[pixel * 4 + 2]];
                    if (!rgb.every(Number.isFinite)) notFinite += 1;
                    if (shaded[pixel * 4 + 3] !== 1) continue;
                    sum += (rgb[0] + rgb[1] + rgb[2]) / 3 / Math.PI;
                    lit += 1;
                }
                // Half floats top out at 65,504: light past that is infinite in the texture, recorded as it is.
                if (notFinite > 0) failures.push(`${what}: frame ${index}: ${notFinite} pixels' light is not a finite number`);
                light.push({ frame: index, mean: round(lit > 0 ? sum / lit : 0) });
            }
            const at = (frame: number) => light.find((sample) => sample.frame === frame)!.mean;
            return { room: room.name, arm: arm.name, asked: arm.bounceSource, prepared: split.bounceSource, light, growthLast240: round(at(600) / at(360), 4) };
        } finally {
            screen.dispose();
        }
    } finally {
        platform.dispose();
    }
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const failures: string[] = [];
    const runs: RunRecord[] = [];
    for (const room of ROOMS) {
        for (const arm of ARMS) runs.push(await runRoom(device, failures, room, arm));
    }
    const data = {
        side: SIDE,
        settings: SPLIT_SETTINGS,
        hitSamples: HIT_SAMPLES,
        packedAlbedo: { '0.9': packed(0.9), '1': packed(1) },
        references: Object.fromEntries(ROOMS.map((room) => [room.name, reference(room)])),
        runs,
    };
    console.log(JSON.stringify(data));
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 && deviceErrors.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data,
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
