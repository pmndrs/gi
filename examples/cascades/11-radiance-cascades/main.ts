import * as THREE from 'three/webgpu';
import { RealtimeRadianceCascades } from './RealtimeRadianceCascades.js';
import { makePassage, REPLAY_FRAMES, type CameraPose, type LampCue } from './scene.ts';

import { makeDoorChamber, type DoorMode } from './door-scene.ts';
import { makeSponza, SPONZA_EXPOSURE, SPONZA_FOV_DEGREES, SPONZA_LEVEL_DISTANCE } from './sponza-scene.ts';
import { createReconstruction, type ReconstructionMode } from './reconstruction.ts';
import { createSplitAdapter, type RawBackend } from './split-adapter.ts';
import { frameTimestamps, receiverMeter } from './measurement.ts';
import { createFreeCamera } from './free-camera.ts';

type View = 'lit' | 'indirect' | 'direct';
interface VerifyOptions {
    frames: number;
    frame?: number;
    advance?: boolean;
    camera?: CameraPose;
    cue?: LampCue;
    view?: View;
    measure?: boolean;
    occupancy?: boolean;
    captureSize?: 'display';
    linearReceiver?: boolean;
    door?: DoorMode;
    /**
     * Draws each frame as soon as the GPU has finished the one before, without
     * waiting for the display. At the display's rate a light frame leaves the
     * GPU idle most of the time and it lowers its clock, so GPU times then
     * depend on how hard the frame works it (NOTES, "at 60 Hz with a light load").
     */
    backToBack?: boolean;
}

const params = new URLSearchParams(location.search);
const verify = params.get('verify') === '1';
const status = document.querySelector<HTMLOutputElement>('#status')!;
const metrics = document.querySelector<HTMLOutputElement>('#metrics')!;
if (matchMedia('(max-width: 720px), (max-height: 420px)').matches) {
    document.querySelector<HTMLDetailsElement>('#panel')!.open = false;
}
const play = document.querySelector<HTMLButtonElement>('#play')!;
const step = document.querySelector<HTMLButtonElement>('#step')!;
const replay = document.querySelector<HTMLButtonElement>('#replay')!;
function select(id: string) {
    const element = document.querySelector<HTMLSelectElement>(`#${id}`)!;
    const requested = params.get(id);
    if (Array.from(element.options).some(option => option.value === requested)) element.value = requested!;
    return element;
}
const view = select('view');
const pose = select('camera');
const cue = select('cue');
const backend = select('backend'), scene = select('scene'), door = select('door');
const resolve = select('resolve'), ratio = select('ratio'), outputSize = select('outputSize');
// The solver's settings. A solver is created with them, so changing one starts a fresh one.
const spacing = select('spacing'), probeBudget = select('probes'), levelDistance = select('levelDistance');
const pixelsPerRay = select('stride'), bounce = select('bounce'), probeSize = select('probeSize');
// Where a ray's hit gets the sun's light from: a traced shadow ray, or the renderer's shadow map.
const sunAtHits = select('sunAtHits');
// Each solver starts on its own default: the rebuilt solver traces, the Three.js port reads the map.
if (!params.has('sunAtHits')) sunAtHits.value = backend.value === 'three' ? 'shadowMap' : 'traced';
// What a ray's hit reflects where it has no second-bounce probe (pmndrs/gi#157): nothing, as the
// paper has it, or the screen's probes there. The rebuilt solver's alone.
const screenBounce = select('screenBounce');
const solverSettings = [spacing, probeBudget, levelDistance, pixelsPerRay, bounce, probeSize, sunAtHits, screenBounce];
/** On Sponza the probes are sized on the picture, as the Three.js demo sizes them, not in metres. */
const onSponza = scene.value === 'sponza';

/**
 * The rebuilt solver's passes, in the groups the panel shows. A pass in none of them counts as "other".
 * On the platform the rays are traced either by one kernel that also deposits them (`trace-deposit`,
 * where the device allows it) or by a trace kernel before the separate deposit pass (`trace`).
 */
const PASS_GROUPS: [label: string, has: (pass: string) => boolean][] = [
    ['trace', pass => pass.endsWith('/trace') || pass.endsWith('/trace-deposit')],
    ['deposit', pass => pass.endsWith('/deposit')],
    ['probes and rays', pass => pass.endsWith('/probes') || pass.endsWith('/rays')],
    ['history and merge', pass => pass.endsWith('/history') || pass.endsWith('/merge')],
    ['shading', pass => pass.endsWith('/shading')],
];
/** Frames of pass times the panel's medians are taken over. */
const PASS_TIME_FRAMES = 90;
/** Rendered frames between two readings of the probe counts and pass times. */
const READOUT_INTERVAL = 30;

function median(values: number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length ? (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2 : 0;
}
const sharpness = document.querySelector<HTMLInputElement>('#sharpness')!;
if (params.has('sharpness')) sharpness.value = params.get('sharpness')!;
if (!verify && !params.has('resolve')) resolve.value = 'upscale';
if (!verify && !params.has('ratio')) ratio.value = '1.5';
// On Sponza the page opens as the demo does: the whole window, display / render 2, sharpness 0.8.
if (scene.value === 'sponza') {
    if (!params.has('ratio')) ratio.value = '2';
    if (!params.has('sharpness')) sharpness.value = '0.8';
    if (!params.has('outputSize')) outputSize.value = 'full';
}
door.closest('label')!.hidden = scene.value !== 'door';
cue.closest('label')!.hidden = scene.value !== 'gallery';
probeSize.closest('label')!.hidden = !onSponza;
sunAtHits.closest('label')!.hidden = !onSponza;
screenBounce.closest('label')!.hidden = backend.value === 'three';
for (const control of [spacing, probeBudget, levelDistance]) control.closest('label')!.hidden = onSponza;
if (onSponza) {
    pose.options[0].text = 'Walk the atrium';
    pose.options[1].text = "The demo's view";
    document.querySelector('#description')!.textContent = "The Sponza of the Three.js demo, with the demo's settings on both solvers. Switch the solver and watch the same walk.";
}
if (scene.value === 'door') {
    pose.options[1].text = 'Inspect receiver';
    document.querySelector('#description')!.textContent = 'The shutter closes over a constant amber lamp. Inspect the opposite wall to watch its indirect light fade and return.';
}
const nextFrame = () => new Promise<number>(resolve => requestAnimationFrame(resolve));

/** The display size the page draws at: the window's, or at most 960 × 540 of it. */
function displaySize(): [width: number, height: number] {
    const scale = outputSize.value === 'full' ? 1 : Math.min(1, 960 / innerWidth, 540 / innerHeight);
    return [Math.max(1, Math.floor(innerWidth * scale)), Math.max(1, Math.floor(innerHeight * scale))];
}

/**
 * The Three.js demo's settings for Sponza (`probeLayout()` and
 * `cascadeOptions()` in `pmndrs/upscaler`'s `examples/s5-radiance-cascades`):
 * a probe is `probeSize` rendered pixels wide at the far edge of each level
 * of detail, the pool holds 4.5 probes for each such tile of the picture,
 * the levels blend across their whole width and the history keeps 0.97 a
 * frame. The demo also splits a cell's probes by the way the surface faces
 * (`orientations`) and coarsens the levels while the pool is nearly full
 * (`adaptiveLOD`). The rebuilt solver has the second (`adaptiveLevels`) and
 * not the first: the Three.js arm keeps both, as the demo runs it, unless
 * the link says `orientations=off` or `adaptiveLOD=off`, and the last turns
 * it off on both arms.
 */
function demoSponzaOptions(camera: THREE.PerspectiveCamera) {
    const [displayWidth, displayHeight] = displaySize();
    const renderScale = resolve.value === 'upscale' ? Number(ratio.value) : 1;
    const width = displayWidth / renderScale, height = displayHeight / renderScale;
    const focal = height / 2 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const size = Number(probeSize.value);
    const levelDistance = SPONZA_LEVEL_DISTANCE / 8;
    return {
        levelDistance, levels: 11, spacing: (levelDistance * size) / focal,
        maxProbes: Math.max(4096, Math.ceil(((width * height) / size ** 2) * 4.5)),
        blendingRadius: 2, qualityDecay: 0.97, orientations: params.get('orientations') !== 'off',
        // The demo leaves this at the port's default, on: while a cascade is nearly full the levels of detail
        // coarsen, so no surface is left without a probe. The rebuilt solver has no such step.
        adaptiveLOD: params.get('adaptiveLOD') !== 'off',
    };
}

async function start() {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('This example requires a WebGPU adapter.');
    const bindings = backend.value === 'three' ? 9 : 8;
    if (adapter.limits.maxStorageBuffersPerShaderStage < bindings) {
        throw new Error(`The cascade tracer needs ${bindings} storage buffers per stage. This adapter supports ${adapter.limits.maxStorageBuffersPerShaderStage}.`);
    }
    const timing = adapter.features.has('timestamp-query');
    // Measuring only: `passes=0` with a verification request leaves the port's passes untimed too (three
    // writes no timestamps), so its whole frame can be set against the rebuilt solver's untimed one.
    const referenceTiming = backend.value === 'three' && timing && !(verify && params.get('passes') === '0');
    const renderer = new THREE.WebGPURenderer({
        antialias: false,
        powerPreference: 'high-performance',
        trackTimestamp: referenceTiming,
        requiredLimits: {
            maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: adapter.limits.maxBufferSize,
        },
    });
    document.body.append(renderer.domElement);
    await renderer.init();
    if (!(renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend) throw new Error('A WebGPU renderer is required.');
    // The canvas texture is the last thing a frame writes, so frame timing waits on it.
    const canvasContext = renderer.domElement.getContext('webgpu') as GPUCanvasContext;
    const presentedTexture = () => canvasContext.getCurrentTexture();
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = onSponza ? SPONZA_EXPOSURE : 1.1;
    // The demo lights Sponza's picture with a sun and its shadow map.
    renderer.shadowMap.enabled = onSponza;
    const camera = onSponza ? new THREE.PerspectiveCamera(SPONZA_FOV_DEGREES, 1, 0.05, 100) : new THREE.PerspectiveCamera(62, 1, 0.05, 40);
    const chamber = scene.value === 'door' ? makeDoorChamber() : null;
    if (onSponza) status.textContent = 'Loading Sponza…';
    const world = chamber ?? (onSponza ? await makeSponza() : makePassage());
    const stride = Number(pixelsPerRay.value);
    const options = {
        spacing: Number(spacing.value), levelDistance: Number(levelDistance.value), levels: 10, maxProbes: Number(probeBudget.value),
        // `bounce=off` turns the second bounce off, in the port and in the rebuilt solver.
        blendingRadius: 2, orientations: false, rayStride: stride, secondary: bounce.value !== 'off',
        qualityDecay: 0.94, quality: 1, adaptiveLOD: false, adaptiveQuality: false, velocity: false,
        ...(onSponza ? demoSponzaOptions(camera) : {}),
        // The port's own switch for the same choice (it reads the map by default).
        useShadowMap: sunAtHits.value !== 'traced',
    };
    const moving = chamber ? [chamber.door.mesh] : [];
    if (verify && params.get('lights') === 'off') {
        // Measuring only: without point lights neither solver traces a shadow ray, so the
        // difference against a run with them is what the shadow rays and the light sampling cost.
        const pointLights: THREE.PointLight[] = [];
        world.scene.traverse(object => { if (object instanceof THREE.PointLight) pointLights.push(object); });
        for (const light of pointLights) light.removeFromParent();
    }
    if (verify && params.get('sun') === 'off') {
        // Measuring only: without the sun neither solver traces its shadow ray from a hit.
        const suns: THREE.DirectionalLight[] = [];
        world.scene.traverse(object => { if (object instanceof THREE.DirectionalLight) suns.push(object); });
        for (const sun of suns) sun.removeFromParent();
    }
    if (verify && params.get('textures') === 'off') {
        // Measuring only: every material loses its textures and its cut-outs, so a hit reads no
        // texture and no triangle is see-through, in either solver.
        world.scene.traverse(object => {
            const mesh = object as THREE.Mesh;
            if (!mesh.isMesh) return;
            for (const material of [mesh.material].flat() as THREE.MeshStandardMaterial[]) {
                material.map = material.alphaMap = material.emissiveMap = material.normalMap = material.roughnessMap = material.metalnessMap = null;
                material.alphaTest = 0;
                material.transparent = false;
                material.needsUpdate = true;
            }
        });
    }
    // On Sponza the Three.js arm is the demo's own file, untouched; the other scenes keep this gallery's patched copy.
    const Port = onSponza ? (await import('./RealtimeRadianceCascades.demo.js')).RealtimeRadianceCascades : RealtimeRadianceCascades;
    const reference = backend.value === 'three' ? new Port(options) : null;
    // Measuring only (`portKernels=1` with a verification request): the port's frame is one
    // `renderer.compute(array)` call, which three times as one group. Handing three its kernels
    // one call at a time gives each a timestamp of its own. The kernels, their order and their
    // inputs are the port's; only the grouping into passes and submits changes.
    const timePortKernels = verify && reference !== null && timing && params.get('portKernels') === '1';
    let portKernelUids: [name: string, uid: string][] = [];
    if (timePortKernels) {
        type Compute = (nodes: unknown, dispatchSize?: unknown) => unknown;
        const computeTogether = (renderer.compute as Compute).bind(renderer);
        const timestampUid = (node: unknown) => (renderer.backend as unknown as { getTimestampUID(node: unknown): string }).getTimestampUID(node);
        (renderer as unknown as { compute: Compute }).compute = (nodes, dispatchSize) => {
            const passes = (reference as unknown as { _passes: unknown })._passes;
            if (nodes !== passes || !Array.isArray(nodes)) return computeTogether(nodes, dispatchSize);
            for (const kernel of nodes as { name: string }[]) {
                computeTogether(kernel);
                portKernelUids.push([kernel.name, timestampUid(kernel)]);
            }
            return undefined;
        };
    }
    status.textContent = 'Preparing scene and cascade passes…';
    await nextFrame();
    reference?.setScene(renderer,world.scene,moving);
    // The rebuilt solver runs the port's settings, from the same object, so the two arms can be compared.
    const native = reference ? null : await createSplitAdapter(renderer,world.scene,moving,{
        spacing: options.spacing, levelDistance: options.levelDistance, levels: options.levels, maxProbes: options.maxProbes,
        blendingRadius: options.blendingRadius, decay: options.qualityDecay, rayStride: options.rayStride, secondBounce: options.secondary,
        // The port's adaptive level of detail, as the rebuilt solver has it: on where the port's is.
        adaptiveLevels: options.adaptiveLOD,
        bounceFromScreenProbes: screenBounce.value === 'on',
        // Measuring only (`trace=separate` or `trace=fused` with a verification request): forces the
        // technique's trace path, so the fused kernel's work can be timed pass by pass on the separate
        // passes. Left out, the technique takes the path the device allows, as everywhere else.
        ...(verify && params.get('trace') === 'separate' ? { fusedTrace: false } : verify && params.get('trace') === 'fused' ? { fusedTrace: true } : {}) },
        // Every pass of the rebuilt solver is timed for the panel's readout, and for a measured
        // verification request that asks with `passes=1`.
        !verify || params.get('passes') === '1',
        // Measuring only (`trees=tinybvh` with a verification request): every mesh's tree from tinybvh,
        // the platform's fallback, against the default (the GPU's H-PLOC builder).
        // (`statics=merged`, also outside verification so it can be looked at): the fixed meshes share one tree,
        // as the port's scene does.
        { meshTrees: verify && params.get('trees') === 'tinybvh' ? 'tinybvh' : undefined, mergeStatics: params.get('statics') === 'merged',
            quantizedNodes: verify && params.get('nodes') === 'quantized',
            // Only Sponza has a sun with a shadow map.
            sunShadowMap: onSponza && sunAtHits.value !== 'traced',
            traceShadowMapEdges: sunAtHits.value === 'shadowMapTracedEdges' });
    const rc = reference ?? native!;
    const reconstruction = createReconstruction(renderer,world.scene,camera,rc);
    const device = (renderer.backend as unknown as RawBackend).device;
    const meter = verify ? receiverMeter(renderer) : null;
    let width = 0, height = 0;
    function resize() {
        [width, height] = displaySize();
        reconstruction.configure({ mode:resolve.value as ReconstructionMode, ratio:Number(ratio.value),
            width,height,sharpness:Number(sharpness.value) });
        sharpness.disabled = ratio.disabled = resolve.value !== 'upscale';
    }
    resize();
    let frame = 0;
    let renderedFrames = 0;
    let playing = !verify;
    let lamp = '';
    let pendingTiming: Promise<void> | null = null;
    let computeMs: number | null = null;
    let queueMs: number | null = null;
    let samplingQueue = false;
    let failed = false;
    let intervals: number[] = [];
    let lastTime = 0;
    let lastHud = 0;
    // The panel's readouts: probes alive in each cascade, what each cascade holds, and the last
    // frames' pass times by group. Read every so often, off the frame.
    let probeCounts: number[] = [];
    let probeCapacities: number[] = reference?.capacities ?? [];
    // Cells of each cascade that asked for a probe last frame and got none, its pool being full (the rebuilt solver only).
    let cellsWithoutProbe: number[] = [];
    // Octaves the levels of detail are coarser than the settings', with the adaptive level of detail on.
    let levelBias = 0;
    let passFrames: Record<string, number>[] = [];
    let readingOut = false;

    async function readOut() {
        if (reference) {
            probeCounts = await reference.readStats(renderer);
            levelBias = reference.lodBias;
            return;
        }
        const stats = await native!.readStats();
        levelBias = stats.levelBias;
        probeCounts = stats.cascades.map(cascade => cascade.probes);
        probeCapacities = stats.cascades.map(cascade => cascade.capacity);
        cellsWithoutProbe = stats.cascades.map(cascade => cascade.unassigned);
        passFrames = [...passFrames, ...await native!.takePassTimings()].slice(-PASS_TIME_FRAMES);
    }

    function timings() {
        if (!referenceTiming || !reference || pendingTiming) return;
        // Neither query pool may fill. Read the tagged compute group independently of presentation.
        pendingTiming = Promise.all([reference.readGPUTime(renderer), renderer.resolveTimestampsAsync('render')])
            .then(([ms]) => { if (ms !== null && Number.isFinite(ms)) computeMs = ms; })
            .catch(() => { computeMs = null; })
            .finally(() => { pendingTiming = null; });
    }
    function draw(readTiming = true) {
        // The free camera is moved by hand; the scene's own routes pose it from the frame number.
        if (pose.value !== 'free') world.pose(camera, frame, pose.value as CameraPose);
        lamp = world.light(frame, cue.value as LampCue);
        chamber?.door.update(frame,door.value as DoorMode);
        rc.mode.value = view.value === 'indirect' ? 1 : 0;
        rc.intensity.value = view.value === 'direct' ? 0 : 1;
        // The whole frame is timed the same way on both arms, so the panel's two times can be set side by side.
        const sample = !verify && !samplingQueue && device.features.has('timestamp-query') && renderedFrames % 30 === 0
            ? frameTimestamps(device,1,presentedTexture) : null;
        sample?.begin(0);
        reconstruction.render();
        if (sample) {
            sample.end(0);
            samplingQueue = true;
            void sample.finish().then(([value]) => { queueMs = value; }).catch(() => { queueMs = null; })
                .finally(() => { samplingQueue = false; });
        }
        renderedFrames++;
        if (readTiming) timings();
        if (!verify && !readingOut && renderedFrames % READOUT_INTERVAL === 0) {
            readingOut = true;
            void readOut().catch(() => { probeCounts = []; }).finally(() => { readingOut = false; });
        }
    }
    /** The panel's lines about probes and pass times. */
    function readouts(): string {
        const lanes = Math.ceil(reconstruction.renderWidth / stride) * Math.ceil(reconstruction.renderHeight / stride);
        const lines = [`Rays ${(lanes * (options.secondary ? 2 : 1)).toLocaleString('en')} a frame${options.secondary ? ', half from the bounce' : ''}`];
        if (probeCounts.length) {
            lines.push(`Probes ${probeCounts.map(count => count.toLocaleString('en')).join(' / ')}`,
                `   of ${probeCapacities.map(count => count.toLocaleString('en')).join(' / ')}${probeCounts.some((count, n) => count >= probeCapacities[n]) ? ' · a cascade is full' : ''}`);
            if (levelBias > 0) lines.push(`   probes ${(2 ** levelBias).toFixed(2)} × larger, the pool being nearly full`);
            if (cellsWithoutProbe.some(count => count > 0)) lines.push(`   cells left without a probe ${cellsWithoutProbe.map(count => count.toLocaleString('en')).join(' / ')}`);
        }
        if (passFrames.length) {
            const groups = [...PASS_GROUPS, ['other', (pass: string) => !PASS_GROUPS.some(([, has]) => has(pass))] as const];
            const sumOf = (frame: Record<string, number>, has: (pass: string) => boolean) =>
                Object.entries(frame).reduce((sum, [pass, ms]) => sum + (has(pass) ? ms : 0), 0);
            // At the display's rate a light frame lets the GPU lower its clock, so these read higher than
            // the timing page's back-to-back numbers (NOTES).
            lines.push('Solver passes, ms of GPU at this frame rate',
                ...groups.map(([label, has]) => `   ${label} ${median(passFrames.map(frame => sumOf(frame, has))).toFixed(2)}`));
        }
        return lines.join('\n');
    }
    function hud() {
        play.textContent = playing ? 'Pause' : 'Play';
        const mean = intervals.length ? intervals.reduce((a, b) => a + b, 0) / intervals.length : 0;
        // The same two times on both arms: the whole frame (G-buffer, shadow map, solver, upscaler), and the
        // solver alone (the port's kernels as three times them; the rebuilt solver's passes added up).
        const show = (value: number | null) => (value === null ? '—' : `${value.toFixed(2)} ms`);
        const solverMs = reference ? computeMs : passFrames.length ? median(passFrames.map(frame => Object.values(frame).reduce((sum, ms) => sum + ms, 0))) : null;
        status.textContent = `Frame ${frame} / ${REPLAY_FRAMES - 1} · ${lamp} · ${playing ? 'playing' : 'paused'}`;
        metrics.textContent = `${reconstruction.renderWidth}×${reconstruction.renderHeight} → ${width}×${height} · 1 ray / ${stride * stride} px\nSolver storage ${(rc.memory / 2 ** 20).toFixed(1)} MiB\nWhole frame on the GPU ${show(queueMs)}\nSolver alone ${show(solverMs)}\nFrame interval ${mean ? mean.toFixed(2) + ' ms' : '—'}\n${readouts()}`;
    }
    function advance() { frame = (frame + 1) % REPLAY_FRAMES; }
    /**
     * Starts a new frame of three's by hand, for frames drawn back to back.
     * three starts one only from its animation loop, once a display refresh,
     * and its node graph redraws a texture once per frame of its own: without
     * this, the image the upscaler reads (and the solver's update inside it)
     * ran once or twice in 120 back-to-back draws (SRC.5c). This is what the
     * loop itself does at a refresh (`Animation.js` in three r187).
     */
    function tickThreeFrame() {
        const three = renderer as unknown as { _nodes: { nodeFrame: { update(): void; frameId: number } }; info: { frame: number } };
        three._nodes.nodeFrame.update();
        three.info.frame = three._nodes.nodeFrame.frameId;
    }
    function stopClock() { playing = false; lastTime = 0; intervals = []; }
    play.onclick = () => {
        if (playing) stopClock();
        else playing = true;
        hud();
    };
    step.onclick = () => { stopClock(); advance(); draw(); hud(); };
    replay.onclick = () => {
        const url = new URL(location.href);
        for (const control of [view, pose, cue,backend,scene,door,resolve,ratio,sharpness,outputSize, ...solverSettings]) url.searchParams.set(control.id, control.value);
        history.replaceState(null, '', url);
        // A new addon starts with empty probes, ray sequence and history. Keep inspection settings.
        location.reload();
    };
    scene.onchange = backend.onchange = () => replay.click();
    for (const control of solverSettings) control.onchange = () => replay.click();
    const inspect = () => { reconstruction.resetHistory(); draw(); hud(); };
    for (const control of [cue,view,door]) control.onchange = inspect;
    const freeCamera = createFreeCamera(camera, renderer.domElement);
    const freeHelp = document.querySelector<HTMLElement>('#freeHelp')!;
    function useCamera() {
        const free = pose.value === 'free';
        // The free camera starts from the scene's fixed view (on Sponza, the demo's opening view).
        if (free && !freeCamera.enabled) world.pose(camera, frame, 'receiver');
        freeCamera.setEnabled(free);
        freeHelp.hidden = !free;
    }
    pose.onchange = () => { useCamera(); inspect(); };
    useCamera();
    function reconfigure() { resize(); draw(); hud(); }
    // On Sponza the probes are sized from the render size, so a change of it starts a fresh solver.
    for (const control of [resolve,ratio,outputSize]) control.onchange = onSponza ? () => replay.click() : reconfigure;
    sharpness.oninput = reconfigure;
    addEventListener('resize',reconfigure);
    play.disabled = step.disabled = replay.disabled = false;
    status.textContent = 'Preparing cascade passes…';
    await nextFrame();
    draw();
    hud();

    if (verify) {
        // Only verification requests read pixels. Capture in the same task as the final present.
        const capture = document.createElement('canvas');
        capture.width = 64;
        capture.height = 36;
        const ctx = capture.getContext('2d', { willReadFrequently: true })!;
        let measuredFrameTimer: ReturnType<typeof frameTimestamps> | null = null;
        async function drainTimers() {
            if (referenceTiming) await Promise.all([renderer.resolveTimestampsAsync('compute'), renderer.resolveTimestampsAsync('render')]);
        }
        Object.assign(window, { __rcRailVerify: {
            prepare: reconstruction.prepare,
            async render(request: VerifyOptions) {
                stopClock();
                if (!Number.isInteger(request.frames) || request.frames < 1) throw new RangeError('frames must be a positive integer');
                if (request.frame !== undefined) frame = ((Math.trunc(request.frame) % REPLAY_FRAMES) + REPLAY_FRAMES) % REPLAY_FRAMES;
                if ((request.camera && request.camera !== pose.value) || (request.view && request.view !== view.value)
                    || (request.cue && request.cue !== cue.value)) reconstruction.resetHistory();
                if (request.door) door.value = request.door;
                if (request.view) view.value = request.view;
                if (request.camera) pose.value = request.camera;
                if (request.cue) cue.value = request.cue;
                const measured = request.measure === true;
                if (measured && request.frames > 120) throw new RangeError('timestamp windows are limited to 120 frames');
                const frameIntervalsMs: number[] = [];
                const queryIds: string[] = [];
                // Probes alive in each cascade at their fullest, and what each cascade can hold.
                const peakProbes: number[] = [];
                let capacities: number[] = reference?.capacities ?? [];
                const linearReceiver = [];
                // One whole-frame timer for every measured run, kept between runs (see `frameTimestamps`).
                if (measured && device.features.has('timestamp-query')) measuredFrameTimer ??= frameTimestamps(device,120,presentedTexture,{ reuse: true });
                const gpu = measured ? measuredFrameTimer : null;
                let previousTick: number | null = null;
                let firstTick: number | null = null;
                if (measured) {
                    // Start with empty pools, including queries queued during asynchronous warm-up reads.
                    await pendingTiming;
                    await drainTimers();
                    // Drop the pass times of the frames before the measured ones.
                    await native?.takePassTimings();
                }
                const untimedBefore = native?.untimedFrames ?? 0;
                // With `portKernels=1`: each measured frame's kernel timestamps, then their times by kernel name.
                const kernelFrames: [name: string, uid: string][][] = [];
                const portKernelMs: Record<string, number>[] = [];
                let untimedPortKernels = 0;
                portKernelUids = [];
                // three's compute pool holds 1,024 passes and forgets every time when it is read, so the
                // kernels' times are read every few frames (the port runs up to 35 kernels a frame).
                async function readPortKernels() {
                    if (!kernelFrames.length) return;
                    await renderer.resolveTimestampsAsync('compute');
                    const pool = (renderer.backend as unknown as { timestampQueryPool: { compute?: { timestamps: Map<string, number> } } }).timestampQueryPool.compute;
                    for (const kernels of kernelFrames.splice(0)) {
                        const byName: Record<string, number> = {};
                        for (const [name, uid] of kernels) {
                            const ms = pool?.timestamps.get(uid);
                            if (ms === undefined || !Number.isFinite(ms)) untimedPortKernels++;
                            else byName[name] = (byName[name] ?? 0) + ms;
                        }
                        portKernelMs.push(byName);
                    }
                }
                for (let i = 0; i < request.frames; i++) {
                    let tick: number;
                    if (request.backToBack) {
                        await device.queue.onSubmittedWorkDone();
                        tickThreeFrame();
                        tick = performance.now();
                    } else {
                        tick = await nextFrame();
                    }
                    firstTick ??= tick;
                    if (measured && previousTick !== null) frameIntervalsMs.push(tick - previousTick);
                    previousTick = tick;
                    if (request.advance !== false && (request.frame === undefined || i > 0)) advance();
                    if (measured) await native?.waitForPassTimer();
                    gpu?.begin(i);
                    draw(!measured);
                    gpu?.end(i);
                    if (measured && timePortKernels) {
                        kernelFrames.push(portKernelUids.splice(0));
                        if (kernelFrames.length === 16) await readPortKernels();
                    } else if (measured && referenceTiming) {
                        // Same identifier used by the pinned addon's readGPUTime(). Resolve all frames in one batch.
                        const uid = (rc as unknown as { _timestampUID: string | null })._timestampUID;
                        if (uid !== null) queryIds.push(uid);
                    }
                    if (i === request.frames - 1) {
                        const w = request.captureSize === 'display' ? width : 64;
                        const h = request.captureSize === 'display' ? height : 36;
                        if (capture.width !== w) capture.width = w;
                        if (capture.height !== h) capture.height = h;
                        ctx.drawImage(renderer.domElement, 0, 0, w, h);
                    }
                    if (request.linearReceiver && meter) {
                        // The gallery has no shutter: its receiver is always open.
                        linearReceiver.push({ luma: await meter.sample(rc.getCompositeNode()), elapsedMs: tick - firstTick, doorOpenness: chamber?.door.openness ?? 1 });
                    }
                    if (request.occupancy) {
                        let counts: number[];
                        if (reference) {
                            counts = await reference.readStats(renderer);
                        } else {
                            const stats = await native!.readStats();
                            counts = stats.cascades.map(cascade => cascade.probes);
                            capacities = stats.cascades.map(cascade => cascade.capacity);
                        }
                        for (let n = 0; n < counts.length; n++) peakProbes[n] = Math.max(peakProbes[n] ?? 0, counts[n]);
                    }
                }
                const gpuFrameMs = gpu ? await gpu.finish(request.frames) : [];
                await readPortKernels();
                const passMs = measured && native ? await native.takePassTimings() : [];
                const gpuComputeMs: number[] = [];
                if (measured && referenceTiming) {
                    await drainTimers();
                    const pool = (renderer.backend as unknown as {
                        timestampQueryPool: { compute?: { timestamps: Map<string, number> } };
                    }).timestampQueryPool.compute;
                    for (const uid of new Set(queryIds)) {
                        const value = pool?.timestamps.get(uid);
                        if (value !== undefined && Number.isFinite(value)) gpuComputeMs.push(value);
                    }
                }
                hud();
                return {
                    backend: reference ? 'three' : backend.value, linearReceiver,
                    secondBounce: options.secondary,
                    reconstruction: { mode:resolve.value,ready:reconstruction.ready,displayWidth:width,displayHeight:height,
                        renderWidth:reconstruction.renderWidth,renderHeight:reconstruction.renderHeight,updates:reconstruction.updates,
                        historyResets:reconstruction.historyResets,jitterX:reconstruction.jitterX,jitterY:reconstruction.jitterY },
                    pixels: ctx.getImageData(0, 0, capture.width, capture.height).data, width:capture.width, height:capture.height, frame, renderedFrames, computeMs,
                    // `treesBuiltBy`: the rebuilt solver's ray tracing trees by builder, and `tracePath` which of the
                    // technique's paths traces its rays; the port builds and traces its own.
                    occupancy: request.occupancy ? { peakProbes, capacities, probeBytes: rc.memory, treesBuiltBy: native?.treesBuiltBy, tracePath: native?.tracePath, mergedStatics: native?.mergedStatics, sunShadowMapInUse: native?.sunShadowMapInUse } : undefined,
                    measurement: measured ? {
                        // Query-pool objects exist only after Three has instrumented a pass.
                        threeTimestampPools: Object.values((renderer.backend as unknown as { timestampQueryPool: Record<string, unknown> }).timestampQueryPool).filter(Boolean).length,
                        frameIntervalsMs, gpuFrameMs, gpuComputeMs, passMs, untimedFrames: (native?.untimedFrames ?? 0) - untimedBefore,
                        portKernelMs, untimedPortKernels, timestampSupported: timing, renderWidth: reconstruction.renderWidth, renderHeight: reconstruction.renderHeight,
                        // The port's tracer keeps a hit record a ray; the platform's keeps none, and the rebuilt
                        // solver's rays live in its own lanes (`rayBytes`, null for the port).
                        stride, probeBytes: rc.memory, hitScratchBytes: rc.hitScratchBytes, rayBytes: native?.rayBytes ?? null,
                    } : undefined,
                };
            },
        } });
    }
    renderer.setAnimationLoop((now: number) => {
        // The free camera keeps drawing while paused, so the picture can be walked with the lights held still.
        if ((!playing && !freeCamera.enabled) || failed) return;
        try {
            freeCamera.update(lastTime > 0 ? (now - lastTime) / 1000 : 0);
            if (playing) advance();
            draw();
            if (lastTime > 0) {
                intervals.push(now - lastTime);
                if (intervals.length > 60) intervals.shift();
            }
            lastTime = now;
            if (now - lastHud > 250) { lastHud = now; hud(); }
        } catch (error) {
            failed = true;
            fail(error);
        }
    });
    addEventListener('pagehide', (event: PageTransitionEvent) => {
        if (event.persisted) return;
        renderer.setAnimationLoop(null);
        rc.dispose();
        reconstruction.dispose();
        meter?.dispose();
        renderer.dispose();
    });
}

function fail(error: unknown) {
    status.textContent = error instanceof Error ? error.message : String(error);
    play.disabled = step.disabled = replay.disabled = true;
    console.error(error);
}
void start().catch(fail);
