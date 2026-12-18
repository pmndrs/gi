import * as T from 'three/webgpu';
import { texture, vec2, mrt, normalView, output, packNormalToRGB, pass } from 'three/tsl';
import { createGI, type GIPlatform } from '@pmndrs/gi/core';
import { DDGITechnique } from '@pmndrs/gi/ddgi';
import { RADIANCE_CACHE_REALTIME, RadianceCacheTechnique, applyCompareValues, DEFAULT_RADIANCE_CACHE_SETTINGS, variantPreset } from '@pmndrs/gi/radiance-cache';
import { splitRcProbeBudget, SplitRcTechnique, SPLIT_RC_REALTIME, SPLIT_RC_LOW_MEMORY } from '@pmndrs/gi/radiance-cascades';
import { ThreeGI, ddgi, screenInputs, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, giAlbedo } from '@pmndrs/gi/three';
import { createRendererAndDevice } from '../shared/renderer.ts';
import { SphereWorld } from '../together/x3-courtyard-balls/physics.ts';
import { stage } from './scenes.ts';
import { TimedCache } from './timed-cache.ts';
import { capture, classroomPatches, curtains, notifyLab } from './capture.ts';
import { measure } from './measure.ts';
import { emitterReader } from './emitters.ts';
import { stressLights } from './stress-lights.ts';
import { multiFixture } from './multi-fixture.ts';
import { SWING_PERIOD } from './quality.ts';

const params = new URLSearchParams(location.search);
const id = params.get('scene') ?? 'sponza';
const method = params.get('method') ?? 'cache';
const height = Number(params.get('h') ?? 720);
if (![360, 540, 720, 1080].includes(height)) throw new Error('Choose 360, 540, 720, or 1080 pixels.');
const width = Math.round((height * 16) / 9);
const batch = params.has('batch');
const event = params.get('lab');
const classroomLab = batch && !!event && id === 'classroom';
if (event && !params.has('frames')) params.set('frames', '360');
const pairedResolve = batch && ['control', 'compare'].includes(params.get('depthTiles') ?? '');
const form = document.querySelector('form')!;
form.hidden = batch;
if (batch) form.style.display = 'none';
document.querySelector('.example-nav')?.remove();
for (const key of ['transmission', 'arrivalShadows', 'motionScale', 'fine', 'depthTiles', 'drawLast', 'softSun', 'denseSun', 'corners', 'edges', 'sunFilter', 'movers', 'textured', 'fraction', 'bounce', 'film', 'map', 'local', 'directional', 'adaptive', 'guide', 'rays', 'capacity', 'shadows', 'refine', 'indirectMotion', 'reach', 'duration', 'probeFrames', 'uniformWeight', 'weight', 'fast', 'votes', 'voteRatio', 'selective', 'priority', 'tails', 'shadingNormals', 'visibility']) {
    if (!params.has(key)) continue;
    const input = document.createElement('input');
    input.type = 'hidden';
    input.name = key;
    input.value = params.get(key)!;
    form.appendChild(input);
}
for (const field of document.querySelectorAll('select')) field.value = params.get(field.name) ?? field.value;
for (const field of document.querySelectorAll<HTMLInputElement>('input[type=checkbox]')) field.checked = params.has(field.name);
const workload = form.querySelector<HTMLSelectElement>('[name=lights]')!;
const syncControls = () => {
    const sponza = form.querySelector<HTMLSelectElement>('[name=scene]')!.value === 'sponza';
    workload.disabled = !sponza;
    const stable = form.querySelector<HTMLInputElement>('[name=stable]')!;
    stable.disabled = form.querySelector<HTMLSelectElement>('[name=period]')!.value === '0';
    for (const field of form.querySelectorAll<HTMLInputElement>('[name=shapes], [name=orbitLights]')) {
        field.disabled = !sponza || !!workload.value;
    }
};
form.onchange = syncControls;
syncControls();
form.addEventListener('formdata', event => {
    const data = event.formData;
    if (!data.get('lights')) {
        data.delete('lights');
        data.delete('movers');
    } else {
        data.delete('capacity');
        if (Number(data.get('movers')) > Number(data.get('lights'))) data.delete('movers');
    }
    if (data.get('period') !== '0') data.delete('refine');
    if (data.get('scene') !== 'sponza') data.delete('textured');
});
const start = performance.now();
function showError(reason: unknown) {
    document.querySelector('output')!.value = String(reason);
    if (event) notifyLab({ type: 'labError', message: String(reason) });
}
window.addEventListener('error', (event) => showError(event.message));
window.addEventListener('unhandledrejection', (event) => showError(event.reason));
const { renderer, device } = await createRendererAndDevice({ antialias: false });
const { scene, camera, controls, boxes, probes } = await stage(renderer, id);
// Keep the canvas aspect independent of both the browser window and its DPR.
const resize = () => {
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    renderer.domElement.style.removeProperty('width');
    renderer.domElement.style.removeProperty('height');
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
};
resize();
window.addEventListener('resize', resize);
if (params.has('film') && id === 'sponza') {
    renderer.toneMapping = T.AgXToneMapping;
    renderer.toneMappingExposure = 10;
}
const stepLab = batch && id === 'room' && params.has('stepLab');
if (stepLab) {
    const divider = new T.Mesh(new T.BoxGeometry(0.06, 3, 1.95), new T.MeshStandardMaterial({ color: 0xbcbcbc }));
    divider.position.set(0, 1.5, 0.975);
    scene.add(divider);
}
// Keep the same throw and occluders. Suppress other light so the reflected signal
// can be measured without subtracting two noisy daylight estimates.
const solo = batch && id === 'sponza' && params.has('solo');
if (solo) {
    scene.background = new T.Color(0);
    scene.environment = null;
    const remove: T.Object3D[] = [];
    scene.traverse(object => {
        if ('isSkyMesh' in object || object instanceof T.Light) remove.push(object);
    });
    for (const object of remove) object.removeFromParent();
}
// Diagnostic controls for the rasterized scene and GI composite.
if (batch && params.has('noSun')) scene.traverse(object => {
    if (object instanceof T.DirectionalLight) object.intensity = 0;
});
const merged = params.has('merged');
const sunShadowMap = params.has('map');
if (id === 'sponza' && params.has('sunFilter')) {
    const radius = Number(params.get('sunFilter'));
    if (!(radius > 0 && radius <= 8)) throw new Error('Choose a sun filter radius above 0 and at most 8 texels');
    scene.traverse(object => {
        if (!(object instanceof T.DirectionalLight)) return;
        object.shadow.radius = radius;
        if (params.has('denseSun')) {
            const shadow = object.shadow;
            // Hold the sun's world footprint fixed as shadow resolution increases.
            const grid = Number(params.get('denseSun') || 4);
            if (![4, 6, 8].includes(grid)) throw new Error('Choose a 4, 6 or 8 tap grid');
            shadow.mapSize.multiplyScalar(grid / 4);
            const filterNode = ({ depthTexture, shadowCoord }: { depthTexture: T.DepthTexture; shadowCoord: T.Node<'vec3'> }) => {
                const tap = (x: number, y: number): T.Node<'vec4'> => {
                    const uv = shadowCoord.xy.add(vec2(x / shadow.mapSize.x, y / shadow.mapSize.y));
                    return texture(depthTexture, uv).compare(shadowCoord.z);
                };
                if (params.has('softSun')) {
                    if (radius !== 3) throw Error('Use softSun with sunFilter=3');
                    const size = vec2(shadow.mapSize.x, shadow.mapSize.y);
                    const texel = shadowCoord.xy.mul(size).sub(0.5);
                    const phase = texel.fract();
                    const center = texel.floor().add(0.5);
                    // Keep the sun's spread fixed in world units. A uniform 2*grid box
                    // has standard deviation grid / sqrt(3) before truncation.
                    const half = 2 * grid;
                    const sigma = grid * Number(params.get('softSun') || 0.57735);
                    if (!(sigma >= 0.4 * grid && sigma <= grid)) throw Error('Use softSun between 0.4 and 1');
                    const gaussian = (x: number) => Math.abs(x) >= half ? 0 : Math.exp(-0.5 * (x / sigma) ** 2);
                    // Interpolate the translated discrete kernel at the texel phase.
                    // Pair adjacent weights into a single bilinear comparison. The
                    // two translated sums match, so normalization is phase invariant.
                    const weight = (x: number) => phase.mul(gaussian(x - 1) - gaussian(x)).add(gaussian(x));
                    const coords = Array.from({ length: half }, (_, i) => {
                        const offset = 2 * i - half + 1;
                        const w = weight(offset + 1);
                        const total = weight(offset).add(w);
                        return { uv: center.add(offset).add(w.div(total)).div(size), total };
                    });
                    const sum = Array.from({ length: 2 * half }, (_, i) => gaussian(i - half)).reduce((a, b) => a + b);
                    return coords.map(y => coords.map(x =>
                        texture(depthTexture, vec2(x.uv.x, y.uv.y)).compare(shadowCoord.z).mul(x.total.x),
                    ).reduce((a, b) => a.add(b)).mul(y.total.y)).reduce((a, b) => a.add(b)).mul(1 / (sum * sum));
                }
                const offsets = Array.from({ length: grid }, (_, i) => (2 * i + 1 - grid) * radius / 3);
                const row = (y: number) => offsets.map(x => tap(x, y)).reduce((a, b) => a.add(b));
                return offsets.map(row).reduce((a, b) => a.add(b)).mul(1 / (grid * grid));
            };
            Object.assign(shadow, { filterNode });
        }
    });
}
// The original CPU throw reference excludes blended decals. Match its ray scene
// without changing the camera, rasterized dirt or any opaque materials.
let skippedDecals = 0;
if (params.has('matchDecals')) {
    if (id !== 'sponza') throw new Error('Decal control requires Sponza');
    scene.traverse((mesh) => {
        if (!(mesh instanceof T.Mesh) || mesh.material.name !== 'dirt_decal' || !mesh.material.transparent) return;
        mesh.userData.giContributes = false;
        skippedDecals++;
    });
    if (!skippedDecals) throw new Error('No blended dirt decals in this fixture');
}
if (merged)
    scene.traverse((o) => {
        if (o instanceof T.Mesh) o.userData.giStatic = true;
    });

// Keep moving opaque geometry after the architecture in the raster
// pass. Depth testing and writing stay enabled. The ray scene is unchanged.
const drawLast = id === 'sponza' && params.has('drawLast');
const world = new SphereWorld(boxes);
const sphere = new T.SphereGeometry(1, 32, 16);
const stress = stressLights(params, scene, sphere);
function ball(x: number, y: number, z: number, r: number, color: number, power: number) {
    const mesh = new T.Mesh(sphere, new T.MeshStandardMaterial({ color: 0x222222, emissive: color, emissiveIntensity: power }));
    mesh.position.set(x, y, z);
    mesh.scale.setScalar(r);
    mesh.castShadow = mesh.receiveShadow = true;
    if (drawLast) mesh.renderOrder = 10;
    scene.add(mesh);
    return mesh;
}
let stationary: ReturnType<typeof ball> | null = null;
const balls: ReturnType<typeof ball>[] = [];
const scripted = !stress && id === 'sponza' && params.has('orbitLights') && !params.has('static') ? 6 : 0;
function launch(aim?: T.Vector3) {
    if (balls.length >= 30) return;
    const i = balls.length;
    const mesh = ball(-2 + (i % 3) * 2.2, 2 + (i % 3) * 0.63, i % 2 ? 1.3 : -1.3, 0.48, [0xff5022, 0x1ddcff, 0xffb222, 0xe039ff, 0x42ff95, 0xff326c][i % 6], solo && i !== 6 ? Number(params.get('background') ?? 0) : 2);
    const velocity = aim ? aim.sub(mesh.position).add(new T.Vector3(0, 4.905, 0)) : new T.Vector3(1.2 + (i % 3), 0.75, i % 2 ? -1 : 1);
    if (i >= scripted) world.add(mesh.position, velocity, 0.48);
    balls.push(mesh);
}
if (!stress && id === 'sponza' && !params.has('static')) for (let i = 0; i < 6; i++) launch();
const fixture = params.has('fixture') && id === 'room';
const fixtureAt = (frame: number) => multiFixture(frame).filter(l => !params.has('only') || params.get('only') === l.kind);
const extras: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = [];
function areaSource(geometry: T.BufferGeometry, color: number, intensity: number) {
    const mesh = new T.Mesh(geometry, new T.MeshStandardMaterial({ color: 0x111111, emissive: color, emissiveIntensity: intensity }));
    mesh.castShadow = mesh.receiveShadow = true;
    if (drawLast) mesh.renderOrder = 10;
    scene.add(mesh);
    return mesh;
}
if (stress) {
    extras.push(...stress.meshes);
    if (drawLast) for (const mesh of stress.meshes) mesh.renderOrder = 10;
    // Diagnostic only. Keep the emitters in the BVH and in the direct
    // light table, but remove them from the rasterized sun shadow map.
    if (batch && params.has('noCaster')) for (const mesh of stress.meshes) mesh.castShadow = false;
} else if (fixture) {
    for (const item of fixtureAt(0)) {
        if (item.radius) extras.push(ball(...item.position, item.radius, 0xffffff, item.radiance));
        else {
            const geometry = new T.BufferGeometry();
            geometry.setAttribute('position', new T.Float32BufferAttribute(item.triangles.flat(2), 3));
            geometry.computeVertexNormals();
            const mesh = areaSource(geometry, 0xffffff, item.radiance);
            mesh.position.set(...item.position);
            extras.push(mesh);
        }
    }
} else if (params.has('shapes') && id === 'sponza') {
    extras.push(areaSource(new T.TorusGeometry(0.43, 0.10, 8, 32), 0xffab50, 5));
    extras.push(areaSource(new T.IcosahedronGeometry(0.44, 0), 0x45caff, 4));
    positionShapes(0);
}
function positionShapes(frame: number) {
    const t = frame / 60;
    extras.forEach((mesh, i) => {
        mesh.position.set(1 + 2.5 * Math.sin(t * 0.85 + i * Math.PI), 2.1 + 0.52 * Math.cos(1.9 * t + i), (i ? 1 : -1) * (1.8 + 0.55 * Math.cos(t)));
        mesh.rotation.set(t * 0.6, t * 0.9 + Math.PI / 2, t);
    });
}
const lamp = id === 'room' && !fixture
    ? ball(1.15, 1.5, 1, 0.36, 0xffffff, 0)
    : id === 'classroom' && !params.has('static')
      ? ball(1.65, 1.45, 0.6, 0.22, 0xff8c33, classroomLab && event === 'switch' ? 0 : 10)
      : null;

if (stepLab && lamp) {
    lamp.position.z = -1;
    lamp.material.emissiveIntensity = 12;
}

// Inspect the signals actually received by the cache. Ablations affect its history
// only. Geometry, emission and ray intersections still update on every render.
let changes: object = {};
class LabCache extends RadianceCacheTechnique {
    override encode(encoder: GPUCommandEncoder, frame: Parameters<RadianceCacheTechnique['encode']>[1]) {
        // The dark control normally has no emitter flag. During the fixed
        // throw the seventh sphere is the only moving object. Keep its motion
        // regions identical to the lit case without changing its radiance.
        if (params.has('matchMotion') && event === 'dark' && balls.length === 7) {
            const regions = frame.changes.regions.map(r => r.reason === 'geometry' ? { ...r, emits: true as const } : r);
            frame = { ...frame, changes: { ...frame.changes, regions } };
        }
        const { regions, global } = frame.changes;
        changes = { regions, global };
        if (!params.has('isolate')) return super.encode(encoder, frame);
        const mode = params.get('isolate');
        const retained = regions.filter((r) => {
            const motion = r.reason === 'geometry' && r.moved !== undefined && r.emits;
            return mode === 'spawn' ? motion : mode === 'all' ? false : !motion;
        });
        return super.encode(encoder, { ...frame, changes: { ...frame.changes, regions: retained } });
    }
}

let gi: GIPlatform | undefined;
let adapter: ThreeGI | undefined;
let split: SplitRcTechnique | undefined;
let cache: RadianceCacheTechnique | undefined;
let render = () => renderer.render(scene, camera);
if (method !== 'direct') {
    const options = { gpuTiming: batch, sunShadowMap };
    gi = createGI(device, { ...options, mergeStaticInstances: merged });
    let under: DDGITechnique | undefined;
    if (['split', 'stride', 'low', 'motion', 'cascades'].includes(method)) {
        split = gi.addTechnique(
            new SplitRcTechnique({
                ...(method === 'cascades' ? SPLIT_RC_REALTIME : {}),
                ...(params.has('lanes') ? { maxRayLanes: Number(params.get('lanes')) } : {}),
                ...(method === 'low' ? SPLIT_RC_LOW_MEMORY : method === 'stride' ? { rayStride: 4 } : {}),
                // Preserve the low preset's coarse spacing, but leave space for new
                // cells as the camera moves. Give each direction more samples at 720p.
                ...(method === 'motion' ? { ...SPLIT_RC_LOW_MEMORY, maxProbes: 16384, rayStride: height <= 720 ? 3 : 4, changeKeptRays: 0.25 } : {}),
                ...(params.has('stride') ? { rayStride: Number(params.get('stride')) } : {}),
                ...(params.has('decay') ? { decay: Number(params.get('decay')) } : {}),
                ...(params.has('motionKeep') ? { motionKeptRays: Number(params.get('motionKeep')) } : {}),
                ...(params.has('keep') ? { changeKeptRays: Number(params.get('keep')) } : {}),
            }),
        );
        gi.setOutput(split);
    } else if (method === 'ddgi') {
        under = gi.addTechnique(new DDGITechnique({ volume: probes }));
        gi.setOutput(under);
    } else {
        const settings = { ...DEFAULT_RADIANCE_CACHE_SETTINGS };
        const preset = variantPreset(method === 'grid' ? 'gi12-ddgi' : method);
        if (preset) applyCompareValues(settings, preset.values);
        else if (method === 'realtime') Object.assign(settings, RADIANCE_CACHE_REALTIME);
        else if (method === 'responsive') {
            settings.sharc = { historyFrames: 6 };
            settings.historySampleCap = 3;
            settings.denoiserHistoryClip = 1;
        } else if (method !== 'cache') throw new Error('Unknown method ' + method);
        if (params.has('radius')) {
            settings.receiverRadius = Number(params.get('radius'));
            settings.sharc = { ...settings.sharc, changeKeepSamples: Number(params.get('retain') ?? 0) };
        }
        if (params.has('cosine')) settings.hemisphereCosine = true;
        if (params.has('unfiltered')) settings.probeFilter = false;
        if (params.has('share')) settings.rayGuidingUniformShare = Number(params.get('share'));
        if (params.has('priority')) settings.sharc = { ...settings.sharc, motionRetraceStride: Number(params.get('priority') || 8) };
        if (params.has('samples')) settings.sharc = { ...settings.sharc, minSamples: Number(params.get('samples')) };
        const lookupGuard = params.get('lookupGuard');
        if (lookupGuard === 'bin' || lookupGuard === 'expiry') settings.sharc = { ...settings.sharc, lookupGuard };
        if (params.has('shortLevels')) settings.sharc = { ...settings.sharc, shortLevels: Number(params.get('shortLevels')) };
        if (params.has('cells')) settings.sharc = { ...settings.sharc, cellPixels: Number(params.get('cells')) };
        if (params.has('rays')) settings.maxProbeRays = Number(params.get('rays'));
        if (params.has('fraction'))
            settings.sharc = { ...settings.sharc, updateFraction: Number(params.get('fraction')), bounceRays: Number(params.get('bounce') ?? 2) };
        if (params.has('freshLookup')) settings.sharc = { ...settings.sharc, freshLookup: true };
        if (params.has('tails')) {
            const tailBypass = params.get('tails');
            if (tailBypass !== 'local' && tailBypass !== 'all') throw new Error('Choose tails=local or tails=all');
            settings.sharc = { ...settings.sharc, tailBypass };
        }
        if (params.has('history')) settings.sharc = { ...settings.sharc, historyFrames: Number(params.get('history')) };
        if (params.has('motionScale')) settings.denoiserMotionScale = Number(params.get('motionScale'));
        if (params.has('fine')) settings.fineProbeSums = params.get('fine') === 'wide' ? 'wide' : true;
        if (params.has('cap')) settings.historySampleCap = Number(params.get('cap'));
        if (params.has('clip')) settings.denoiserHistoryClip = Number(params.get('clip'));
        if (params.has('noJitter')) settings.interpolationJitter = false;
        if (params.has('local')) {
            settings.compactDenoiserResets = true;
            settings.geometryReceiverRadius = Number(params.get('local') || 1.5);
        }
        if (params.has('raw')) settings.denoiser = false;
        if (params.has('adaptive')) settings.adaptiveHistory = Number(params.get('adaptive') || 1);
        if (params.has('diagnostics') && event) settings.historyInAlpha = true;
        if (params.has('indirectMotion')) settings.separateEmitterMotion = true;
        if (params.has('probeFrames') && !params.has('fast') && !params.has('uniformWeight'))
            throw Error('Use fast or uniformWeight with probeFrames');
        if (params.has('fast') || params.has('uniformWeight')) {
            if (!params.has('reach')) throw new Error('Use reach with fast or uniformWeight');
            settings.emitterDirectionGate = {
                uniformWeight: Number(params.get('uniformWeight') ?? 0),
                frames: params.has('probeFrames') ? Number(params.get('probeFrames')) : undefined,
                ratio: Number(params.get('fast') || 4),
                minVotes: Number(params.get('votes') || 8),
                voteRatio: Number(params.get('voteRatio') ?? 3),
                selective: params.has('selective'),
            };
        }
        if (params.has('reach')) {
            if (!settings.separateEmitterMotion) throw new Error('Use indirectMotion with reach');
            settings.emitterMotionWindow = {
                reach: Number(params.get('reach')),
                frames: Number(params.get('duration') ?? 32),
                minNewWeight: Number(params.get('weight') ?? 0.25),
            };
        }
        if (params.has('multi')) {
            const read = emitterReader();
            settings.emitterLighting = {
                capacity: Number(params.get('capacity') ?? stress?.meshes.length ?? (fixture ? 3 : 8)),
                maxShadowRays: Number(params.get('shadows') ?? 96000),
                geometricNormals: !params.has('shadingNormals'),
                tileLists: params.has('lists'),
                depthTiles: params.has('depthTiles') && params.get('depthTiles') !== 'control',
                compareResolve: pairedResolve,
                parallelTaps: ['parallel', 'both'].includes(params.get('proposal') ?? ''),
                visibilityPeriod: Number(params.get('period') ?? 0),
                surfaceWeights: params.has('surface'),
                stableVisibility: params.has('stable'),
                shadowTransmission: params.has('transmission'),
                arrivalShadows: params.has('arrivalShadows'),
                cornerWeights: params.has('corners') || params.has('edges'),
                edgeWeights: params.get('edges') === 'grazing' ? 'grazing' : params.has('edges'),
                adaptiveVisibility: params.has('refine'),
                diagnostics: stepLab || !!event || params.has('directSeries'),
                ...(params.has('visibility') ? { visibilityHistory: Number(params.get('visibility')) } : {}),
                sources() {
                    if (!adapter || !gi) return [];
                    const lights = params.has('seventh') ? balls.slice(6, 7) : [...extras, ...balls, ...(lamp ? [lamp] : []), ...(stationary ? [stationary] : [])];
                    const sources = read(adapter, gi, lights, sphere);
                    // Isolate the explicit term without repartitioning hits or changing the scene.
                    if (batch && params.has('component')) {
                        const channel = params.get('component');
                        sources.forEach((source, lane) => {
                            if (!(channel === 'spheres' ? 'center' in source : lane === Number(channel))) source.radiance = [0, 0, 0];
                        });
                    }
                    return sources;
                },
            };
        } else if (params.has('sphere')) {
            let version = -1;
            let slot: number | undefined;
            let tracked: ReturnType<typeof ball> | undefined;
            settings.sphereLighting = {
                pitch: Number(params.get('sphere') || 6),
                diagnostics: !!event,
                ...(params.has('visibility') ? { visibilityHistory: Number(params.get('visibility')) } : {}),
                source() {
                    // Keep the other sources on hit paths for both sides of the A/B.
                    const mesh = lamp ?? stationary ?? balls[Number(params.get('source') ?? 6)];
                    if (!adapter || !gi || !mesh || !mesh.visible) return null;
                    if (version !== adapter.sync.instanceVersion || tracked !== mesh) {
                        version = adapter.sync.instanceVersion;
                        tracked = mesh;
                        slot = undefined;
                        for (const [object, instances] of adapter.sync.mirroredInstances()) {
                            if (object === mesh && instances.length) {
                                slot = gi.scene.instanceIndex(instances[0]);
                                break;
                            }
                        }
                    }
                    if (slot === undefined) return null;
                    const e = mesh.material.emissive.clone().multiplyScalar(mesh.material.emissiveIntensity);
                    return { instance: slot, center: mesh.position.toArray(), radius: mesh.scale.x, radiance: [e.r, e.g, e.b] };
                },
            };
        }
        if (params.has('guide')) settings.motionGuiding = true;
        if (params.has('directional')) settings.directionalMotion = true;
        if (params.has('compact')) settings.compactDenoiserResets = true;
        if (event && params.has('noDenoiserReset')) settings.denoiserChangeReset = false;
        if (event && params.has('noProbeReset')) settings.probeChangeReset = false;
        if (event && params.has('noWorldReset')) settings.sharc = { ...settings.sharc, changeReset: false };
        const Cache = event && batch ? LabCache : batch && params.has('profile') ? TimedCache : RadianceCacheTechnique;
        cache = gi.addTechnique(new Cache(settings));
        gi.setOutput(cache);
        if (preset?.needs.ddgiVolume) {
            under = gi.addTechnique(new DDGITechnique({ volume: probes }));
            gi.setFallback(cache, under);
        }
    }
    const preparing = gi.prepare();
    const threeGI = (adapter = new ThreeGI(gi, scene, { preparing, renderer, sunShadowMap, budget: { units: 256 }, updateMatrixWorld: true }));
    await preparing;
    threeGI.update(camera, 0);
    await gi.whenTreesBuilt();
    while (under?.warmingUp) {
        threeGI.update(camera, 0);
        await device.queue.onSubmittedWorkDone();
    }
    if (method === 'ddgi') {
        render = () => {
            threeGI.update(camera, 1 / 60);
            renderer.render(scene, camera);
        };
    } else {
        const pipeline = new T.RenderPipeline(renderer);
        const scenePass = pass(scene, camera);
        const screen = screenInputs(scenePass, threeGI);
        scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView), ...screen.outputs }));
        pipeline.outputNode = screen.encodeBefore(ddgi(scenePass, threeGI));
        render = () => {
            if (params.has('retrace')) cache?.invalidateEmitterVisibility();
            threeGI.update(camera, 1 / 60);
            if (batch && params.has('noComposite')) threeGI.light.intensity = 0;
            pipeline.render();
        };
    }
}
function power(value: number) {
    if (!lamp) return;
    if (stepLab) lamp.position.z = value > 0 ? 1 : -1;
    else lamp.material.emissiveIntensity = value;
    adapter?.markChanged(lamp);
}
function swingLamp(frame: number) {
    if (!lamp) return;
    lamp.position.x = 1.65 + Math.sin(frame / 35) * 1.2;
    adapter?.markChanged(lamp);
}
function move(frame: number, delta: number) {
    if (params.has('static')) return;
    if (stress) stress.move(frame);
    else if (fixture) fixtureAt(frame).forEach((item, i) => extras[i].position.set(...item.position));
    else if (extras.length) positionShapes(frame);
    for (let i = 0; i < (stress?.movers ?? extras.length); i++) adapter?.markChanged(extras[i]);
    world.step(delta);
    balls.forEach((mesh, i) => {
        if (i < scripted) {
            // Keep all six lights in motion without injecting energy into the physics simulation.
            if (params.has('movers') && i >= Number(params.get('movers')) && frame > 0) return;
            const t = frame / 60 + i * Math.PI / 3;
            mesh.position.set(-2 + (i % 3) * 2.45 + 0.55 * Math.sin(t), 1.28 + 0.7 * Math.sin(2 * t + i), (i % 2 ? 1 : -1) * (0.78 + 0.2 * Math.cos(t)));
            adapter?.markChanged(mesh);
            return;
        }
        const body = world.balls[i - scripted];
        if (!body || body.asleep) return;
        mesh.position.copy(body.position);
        mesh.quaternion.copy(body.quaternion);
        adapter?.markChanged(mesh);
    });
    if (lamp && id === 'room' && params.has('swing')) {
        lamp.position.x = 1.25 - 0.55 * Math.cos((frame * 2 * Math.PI) / SWING_PERIOD);
        adapter?.markChanged(lamp);
    }
    // During a lab replay only the capture timeline drives the lamp.
    if (id === 'classroom' && !classroomLab) swingLamp(frame);
    if (id === 'sponza' && params.has('rail')) {
        camera.position.z = 1.5 * Math.sin(frame / 45);
        controls.update();
    }
}
if (batch) {
    if ((event || params.has('profileThrow')) && (scripted || params.has('shapes'))) {
        throw new Error('The controlled throw requires the standard starting lights');
    }
    if (event && (params.has('rail') || params.has('static') || (id !== 'sponza' && !classroomLab))) {
        throw new Error('Choose a fixed Sponza or Classroom view without rail or static');
    }
    if (event && !['lit', 'none', 'switch'].includes(event) && !(id === 'sponza' && event === 'dark')) {
        throw new Error('Choose lit, none, switch or, for Sponza only, dark');
    }
    if (event) controls.enabled = false;
    stationary = id === 'sponza' && event === 'switch' ? ball(-2, 2, -1.3, 0.48, 0xff5022, 0) : null;
    const texture = () => stepLab ? undefined : params.has('directSeries') ? cache?.emitterOutputs?.direct : split?.irradiance ?? cache?.sphereOutputs?.filtered ?? cache?.probes?.denoisedIrradiance ?? cache?.probes?.irradiance;
    // Time the seventh throw without any diagnostic readbacks. Reproduce
    // the physics pre-roll before measure() starts its renderer warmup.
    const profileThrow = params.has('profileThrow');
    if (profileThrow) {
        if (event || id !== 'sponza' || params.has('static') || params.has('rail') || !params.has('profile')) {
            throw new Error('profileThrow needs profiled, fixed-view Sponza without a capture');
        }
        for (let frame = 0; frame < 360; frame++) move(frame, 1 / 60);
        if (world.balls.some(body => !body.asleep)) throw new Error('Starter balls must settle before timing the throw');
    }
    const advance = profileThrow ? (frame: number, delta: number) => {
        if (frame === 0) launch();
        move(frame, delta);
    } : move;
    // These two centered meshes and the balls have analytic enclosing spheres.
    const occluders = (scripted || stress) && !params.has('rail') ? {
        camera,
        spheres: () => [...balls, ...extras],
        worldRadius: (mesh: T.Object3D) => {
            const geometry = (mesh as T.Mesh).geometry;
            if (!geometry.boundingSphere) geometry.computeBoundingSphere();
            return geometry.boundingSphere!.radius * mesh.scale.x;
        },
    } : undefined;
    if (pairedResolve && (params.has('directSeries') || stepLab || !cache || !params.has('multi')))
        throw new Error('Compare requires multi-emitter filtered output');
    const comparison = pairedResolve ? () => cache?.emitterOutputs?.comparison : undefined;
    const result = await measure({ comparison, occluders, gi, device, renderer, render, move: advance, power, texture, params, start, id });
    if (stepLab) {
        if (!cache || !lamp || event || width !== 1920 || height !== 1080 || !cache.emitterOutputs?.direct) throw new Error('stepLab requires 1080p room with explicit lighting');
        const { stepResponse } = await import('./step.ts');
        Object.assign(result, { bounce: await stepResponse(device, cache, render, power) });
    }
    if (event) {
        if (world.balls.some((ball) => !ball.asleep)) throw new Error('Starter balls are still moving. Increase frames to 360.');
        const park = params.has('park');
        if (params.has('soak') && (!park || params.has('lookupAges'))) throw new Error('Use soak with park and without lookupAges');
        const allSeven = params.has('allSeven');
        if (allSeven && (!park || params.has('seventh') || !params.has('multi') || params.has('soak') || params.has('component') || Number(params.get('capacity')) !== 7))
            throw Error('Use allSeven with multi, park and capacity=7 instead of seventh');
        const darkPark = event === 'dark' && params.has('matchMotion') && (params.has('seventh') || allSeven) && !params.has('soak');
        if (park && (!solo || !cache || (event !== 'lit' && !darkPark) || balls.length !== 6 || !params.has('secondary'))) {
            throw new Error('park requires the isolated Sponza throw with secondary capture');
        }
        // Hold the first reference pose for the requested interval, then move the still-lit
        // source below the floor. Both steps change geometry only.
        const hold = Number(params.get('hold') ?? 120);
        if (params.has('hold') && (!park || params.has('soak') || !Number.isInteger(hold) || hold < 120 || hold > 720))
            throw Error('Use hold=120..720 with a parked removal test');
        const parkedPose = park ? (await import('../../tools/audit/throw-fixture.json')).default.frames.find(f => f.frame === 0)!.transforms[6] : null;
        const canvas = renderer.domElement;
        const subject = classroomLab ? lamp : null;
        const tracked = subject ? [subject] : balls;
        const initial = tracked.map((mesh) => mesh.position.toArray());
        const patches = classroomLab
            ? classroomPatches
            : params.has('diagnostics')
              ? [...curtains, { name: 'Ball path', x: 0.34, y: 0.56, w: 0.12, h: 0.19 }]
              : curtains;
        // Match every reference pixel on both curtains, including partial occlusion.
        const points = id === 'sponza' && width === 1920 && params.has('points')
            ? (await import('../../tools/audit/throw-bounces.json')).default.patches.slice(0, 2)
                .flatMap(p => p.points.map(({ x, y }) => [x, y] as const))
            : undefined;
        const ages = park && params.has('lookupAges') ? await (await import('./lookup-ages.ts')).lookupAges(device, cache!, patches) : undefined;
        let transport;
        if (params.has('transport')) {
            if (!park || ages || width !== 1920 || height !== 1080 || !params.has('soak') || params.get('fraction') !== '1' || params.get('share') !== '1' ||
                params.get('tails') !== 'all' || params.has('unfiltered') || params.has('background') || params.has('diagnostics'))
                throw new Error('Use transport on an isolated 1080p filtered soak with fraction=1&share=1&tails=all');
            transport = await (await import('./transport.ts')).traceTransport(device, cache!, patches);
        }
        if (params.has('traceHistory') && !cache?.denoiserShortHistory)
            throw Error('traceHistory needs a running GI-1 denoiser with short history readback');
        const { frames, shots, preview, grid, rawGrid } = await capture({
            materialGrid: params.has('soak'),
            lookup: transport ?? ages,
            canvas,
            device,
            patches,
            diagnostics: params.has('diagnostics') ? { camera, spheres: () => [...tracked, ...(stationary ? [stationary] : [])] } : undefined,
            record: params.has('crops') ? patches.slice(0, 2).map((patch) => patch.name) : [],
            before: 60,
            after: park ? hold + 120 : 120,
            points,
            stages: () => ({
                'Short indirect': params.has('traceHistory') ? cache?.denoiserShortHistory : undefined,
                'Raw indirect': params.has('secondary') ? cache?.probes?.irradiance : undefined,
                'Filtered indirect': params.has('secondary') ? cache?.probes?.denoisedIrradiance : undefined,
                'Raw GI': cache?.sphereOutputs?.raw ?? cache?.probes?.irradiance,
                'Filtered GI': cache?.sphereOutputs?.filtered ?? cache?.probes?.denoisedIrradiance,
                [params.has('multi') && !params.has('seventh') ? 'Emitter direct' : 'Sphere direct']: cache?.emitterOutputs?.direct,
                'Split GI': split?.irradiance,
            }),
            draw(frame) {
                if (parkedPose) {
                    if (frame === -60) {
                        launch();
                        if (darkPark) balls[6].material.emissiveIntensity = 0;
                    }
                    // Hold the lamp for 720 GI frames, sampling every fifth frame
                    // after the first 120. Use encoded, not capture index, as time.
                    if (frame >= 120 && params.has('soak')) {
                        for (let sample = 0; sample < 4; sample++) render();
                    }
                    if (frame === -60 || frame === 0 || (frame === hold && !params.has('soak'))) {
                        const mesh = balls[6];
                        mesh.position.set(parkedPose[0], frame === 0 ? parkedPose[1] : -30, parkedPose[2]);
                        adapter?.markChanged(mesh);
                    }
                } else if (subject) {
                    if (frame === 0 && event === 'switch') power(10);
                    if (frame >= 0 && event === 'lit') swingLamp(frame + 1);
                } else if (frame === 0) {
                    if (stationary) {
                        stationary.material.emissiveIntensity = 2;
                        adapter?.markChanged(stationary);
                    } else if (event !== 'none') {
                        launch();
                        if (event === 'dark') balls[6].material.emissiveIntensity = 0;
                    }
                }
                if (!park && !subject && frame >= 0) move(frame, 1 / 60);
                render();
                const counters = gi?.stats.counters['radiance-cache'];
                return {
                    ...(park ? { encoded: cache!.probes!.frameIndex, indirect: counters?.['indirect receiver regions'] ?? 0, probeRegions: counters?.['probe receiver regions'] ?? 0 } : {}),
                    ...(allSeven ? { explicit: counters?.['explicit emitters'], overflow: counters?.['hit-only overflow'] } : {}),
                    moving: counters?.['moving receiver regions'] ?? 0,
                    recent: counters?.['GI1 recent regions'],
                    reset: counters ? (counters['GI1 global reset'] ? 'global' : counters['GI1 recent regions'] ? 'local' : 'none') : undefined,
                    transforms: tracked.map((mesh) => [...mesh.position.toArray(), ...mesh.quaternion.toArray()]),
                    changes,
                    ball: (subject ?? stationary ?? balls[6])?.position.toArray(),
                };
            },
        });
        const report = {
            ...(ages ? { lookupAges: ages.windows } : {}),
            transport: transport?.windows,
            skippedDecals,
            version: 1,
            scene: id,
            method,
            event,
            initial,
            patches,
            frames,
            query: result.query,
            width,
            height,
            summary: result.summary,
            browser: result.browser,
            adapter: result.adapter,
            camera: camera.matrixWorld.toArray(),
            projection: camera.projectionMatrix.toArray(),
            preview,
            grid,
            rawGrid,
            shots,
        };
        Object.assign(result, { lab: report });
        notifyLab({ type: 'labResult', report });
    }
    if (params.has('work')) Object.assign(result, { emitterWork: await cache?.readEmitterWork() });
    const probes = await split?.readStats();
    Object.assign(window, {
        auditResult: { ...result, sunShadowMapInUse: adapter?.sunShadowMapInUse, probes, suggestedProbes: probes ? splitRcProbeBudget([probes]) : undefined },
    });
} else {
    const action = document.querySelector<HTMLButtonElement>('button#action')!;
    if ((id === 'classroom' && !lamp) || fixture || stress) action.hidden = true;
    if (lamp) action.textContent = 'Toggle lamp';
    action.onclick = () => (lamp ? power(lamp.material.emissiveIntensity ? 0 : 10) : launch());
    if (!lamp && !fixture && !stress)
        renderer.domElement.oncontextmenu = (event) => {
            event.preventDefault();
            const rect = renderer.domElement.getBoundingClientRect();
            const ray = new T.Raycaster();
            ray.setFromCamera(new T.Vector2((2 * (event.clientX - rect.left)) / rect.width - 1, 1 - (2 * (event.clientY - rect.top)) / rect.height), camera);
            const hit = ray.ray.intersectPlane(new T.Plane(new T.Vector3(0, 1, 0), -0.48), new T.Vector3());
            if (hit) launch(hit);
        };
    if (id === 'room') power(10);
    let last = performance.now(),
        tick = last,
        count = 0,
        time = 0;
    renderer.setAnimationLoop(() => {
        const now = performance.now(),
            delta = (now - last) / 1000;
        last = now;
        time += delta;
        move(time * 60, delta);
        render();
        count++;
        if (now - tick > 500) {
            const counters = gi?.stats.counters['radiance-cache'];
            const emitters = counters?.['explicit emitters'];
            const overflow = counters?.['hit-only overflow'];
            let status = ((1000 * count) / (now - tick)).toFixed(1) + ' fps';
            if (params.has('multi') && emitters !== undefined) {
                status += ' · ' + emitters + ' sampled';
                if (overflow) status += ' · ' + overflow + ' hit-only';
            }
            document.querySelector('output')!.value = status;
            tick = now;
            count = 0;
        }
    });
}
