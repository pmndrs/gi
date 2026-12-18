// Run in the GI root. The replay paths are evaluated on the CPU with
// Three's front-side triangle raycaster at each measured pixel center.
import { readFileSync } from 'node:fs';
import * as T from 'three/webgpu';
import { lightGrid } from '../../packages/cache/src/emitter-table.ts';
import { stressLights } from '../../examples/audit/stress-lights.ts';

const manifest = JSON.parse(readFileSync('scenes/manifests/sponza.json', 'utf8'));
const gallery = manifest.cameras.find(c => c.name === 'upper-gallery');
// examples/together/x3-courtyard-balls/place.ts chooses the FOV and clip
// planes. examples/audit/scenes.ts overrides the eye and target.
const width = 1920, height = 1080;
const camera = new T.PerspectiveCamera(gallery.fovYDeg, width / height, 0.05, 2000);
camera.coordinateSystem = T.WebGPUCoordinateSystem;
camera.position.set(-7, 2.3, 0.25);
camera.lookAt(4, 2.1, 0);
camera.updateProjectionMatrix();
camera.updateMatrixWorld();
const caster = new T.Raycaster();
const sphere = new T.SphereGeometry(1, 32, 16);
const balls = Array.from({ length: 6 }, (_, i) => {
    const mesh = new T.Mesh(sphere);
    mesh.name = 'ball-' + i;
    mesh.scale.setScalar(0.48);
    return mesh;
});
const shapes = [new T.Mesh(new T.TorusGeometry(0.43, 0.10, 8, 32)), new T.Mesh(new T.IcosahedronGeometry(0.44, 0))];
shapes[0].name = 'torus';
shapes[1].name = 'icosahedron';
const lights = [...balls, ...shapes];

// Mirror main.ts move() and positionShapes(). Ball numbers are zero-based.
function pose(frame) {
    balls.forEach((mesh, i) => {
        const t = frame / 60 + i * Math.PI / 3;
        mesh.position.set(-2 + (i % 3) * 2.45 + 0.55 * Math.sin(t), 1.28 + 0.7 * Math.sin(2 * t + i), (i % 2 ? 1 : -1) * (0.78 + 0.2 * Math.cos(t)));
    });
    const t = frame / 60;
    shapes.forEach((mesh, i) => {
        mesh.position.set(1 + 2.5 * Math.sin(t * 0.85 + i * Math.PI), 2.1 + 0.52 * Math.cos(1.9 * t + i), (i ? 1 : -1) * (1.8 + 0.55 * Math.cos(t)));
        mesh.rotation.set(t * 0.6, t * 0.9 + Math.PI / 2, t);
    });
}

function ray(x, y, u = 0.5, v = 0.5) {
    caster.setFromCamera(new T.Vector2((x + u) * 2 / width - 1, 1 - (y + v) * 2 / height), camera);
    return caster;
}

// Optional static center hits from the same quantized assets, once per
// distinct pixel. Ignore blended decals, as in throw-reference.mjs.
async function architecture() {
    const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
    const { MeshoptDecoder } = await import('three/addons/libs/meshopt_decoder.module.js');
    globalThis.ProgressEvent ??= class { constructor(type, init) { this.type = type; Object.assign(this, init); } };
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
    const meshes = [];
    for (const name of ['ultra-light/sponza', 'curtains/curtains']) {
        const base = 'examples/audit/local/' + name;
        const model = JSON.parse(readFileSync(base + '.gltf', 'utf8'));
        model.buffers[0].uri = 'data:application/octet-stream;base64,' + readFileSync(base + '.bin').toString('base64');
        model.materials = model.materials.map(({ name, doubleSided, alphaMode }) => ({ name, doubleSided, alphaMode }));
        delete model.images;
        delete model.textures;
        const { scene } = await loader.parseAsync(JSON.stringify(model), '');
        scene.updateMatrixWorld(true);
        scene.traverse(obj => {
            if (obj.isMesh && !obj.material.transparent) meshes.push(obj);
        });
    }
    return meshes;
}

const args = process.argv.slice(2);
// Optional --tap=lane,x,y,frame. Inspect all four samples that feed a
// single receiver, even when it never generates a qualifying reversal.
const tap = args.find(arg => arg.startsWith('--tap='));
const sunArg = args.find(arg => arg.startsWith('--sun='));
const files = args.filter(arg => arg !== sunArg && arg !== '--static' && arg !== tap);
if (sunArg && (!files.length || !/^--sun=\d+,\d+,\d+$/.test(sunArg))) throw Error('Supply --sun=x,y,frame and a replay');
const background = args.includes('--static') ? await architecture() : [];
const staticHits = new Map();
// Geometric attribution only. This ray does not model raster depth bias,
// normal-map derivatives, stochastic alpha, or the shadow filter footprint.
const sun = manifest.lights.find(light => light.type === 'directional');
const toSun = new T.Vector3(...sun.direction).normalize().negate();
function sunOccluders(receiver, meshes) {
    const ray = new T.Raycaster(receiver.point, toSun, 0.001);
    const architecture = ray.intersectObjects(background, false)[0];
    const moving = ray.intersectObjects(meshes, false)[0];
    return {
        architecture: architecture?.object.name ?? null,
        emitter: moving?.object.name ?? null,
        emitterDistance: moving?.distance ?? null,
    };
}
function inspect({ x, y, frame }, { meshes, move } = { meshes: lights, move: pose }) {
    const key = x + ',' + y;
    if (!staticHits.has(key)) staticHits.set(key, ray(x, y).intersectObjects(background, false)[0] ?? null);
    const behind = staticHits.get(key);
    const samples = [];
    for (let f = frame - 1; f <= frame + 1; f++) {
        move(f);
        meshes.forEach(mesh => mesh.updateMatrixWorld());
        const light = ray(x, y).intersectObjects(meshes, false)[0];
        const hit = behind && (!light || behind.distance < light.distance) ? behind : light;
        // The depth-derived normal reads these four neighbors even when
        // the pixel center still sees the same triangle.
        const neighbors = {};
        for (const [side, dx, dy] of [['left', -1, 0], ['right', 1, 0], ['up', 0, -1], ['down', 0, 1]]) {
            const adjacent = ray(x + dx, y + dy);
            const front = adjacent.intersectObjects(meshes, false)[0];
            if (front && (!background.length || front.distance < (adjacent.intersectObjects(background, false)[0]?.distance ?? Infinity))) {
                neighbors[side] = front.object.name;
            }
        }
        const coverage = {};
        // This measures geometric emitter coverage only, with no static depth
        // or antialiasing. The center hit above can include actual static depth.
        for (let i = 0; i < 8; i++) {
            for (let j = 0; j < 8; j++) {
                const subpixel = ray(x, y, (i + 0.5) / 8, (j + 0.5) / 8);
                const id = subpixel.intersectObjects(meshes, false)[0]?.object.name ?? 'gap';
                coverage[id] = (coverage[id] ?? 0) + 1;
            }
        }
        samples.push({
            frame: f, center: hit?.object.name || hit?.object.material.name || 'gap',
            material: hit === behind ? hit?.object.material.name : undefined,
            face: hit?.faceIndex, distance: hit?.distance,
            worldPosition: hit?.point.toArray(), coverage, neighbors,
            ...(behind && hit === behind ? { toSun: sunOccluders(behind, meshes) } : {}),
        });
    }
    return { x, y, frame, samples };
}

// Sun-only diagnostic at a fixed static receiver. Approximate the directional
// shadow camera and normal offset in lightToThree. Test moving blockers alone,
// ignoring alpha, architecture along the secondary rays and raster edge rules.
// Compare phase-dependent PCF against a densely sampled square of equal area.
function sunProbe([x, y, frame], fixture, p) {
    if (!fixture || !background.length || !p.has('denseSun') || Number(p.get('denseSun') || 4) !== 4 ||
        Number(p.get('sunFilter')) !== 3 || p.has('noCaster') || p.has('noSun') ||
        ![x, y, frame].every(v => Number.isInteger(v) && v >= 0) || frame < 1 || x >= width || y >= height)
        throw Error('Use --static --sun=x,y,frame with lights, denseSun=4 and sunFilter=3');
    const hit = ray(x, y).intersectObjects(background, false)[0];
    if (!hit?.normal) throw Error('Missing static receiver');
    const center = hit.point.clone().addScaledVector(hit.normal.clone().transformDirection(hit.object.matrixWorld), 0.03);
    const light = new T.DirectionalLight();
    light.target.position.set(1.88, 8.81, 2.48);
    light.target.updateMatrixWorld();
    light.position.copy(light.target.position).addScaledVector(toSun, 36);
    light.updateMatrixWorld();
    const cam = light.shadow.camera;
    Object.assign(cam, { left: -24, right: 24, bottom: -24, top: 24, near: 2.4, far: 84, coordinateSystem: T.WebGPUCoordinateSystem });
    cam.up.applyAxisAngle(toSun, T.MathUtils.degToRad(Number(p.get('sunRoll') || 0)));
    cam.updateProjectionMatrix();
    light.shadow.updateMatrices(light);
    const right = new T.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
    const up = new T.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
    const uv = center.clone().applyMatrix4(light.shadow.matrix).multiplyScalar(4096).addScalar(-0.5);
    const fx = uv.x - Math.floor(uv.x), fy = uv.y - Math.floor(uv.y);
    const taps = (i, phase) => (i % 2 ? phase : 1 - phase) / 4;
    const box = (i, phase) => (i === 0 ? 1 - phase : i === 7 ? phase : 1) / 7;
    const samples = [];
    for (let n = frame - 1; n <= frame + 1; n++) {
        fixture.move(n);
        fixture.meshes.forEach(m => m.updateMatrixWorld());
        if (ray(x, y).intersectObjects(fixture.meshes, false)[0]?.distance < hit.distance)
            throw Error('Moving geometry covers the receiver');
        const clear = (u, v) => {
            const origin = center.clone().addScaledVector(right, u * 48 / 4096).addScaledVector(up, v * 48 / 4096);
            return new T.Raycaster(origin, toSun, 0.0408).intersectObjects(fixture.meshes, false).length === 0;
        };
        let dense = 0, box7 = 0, reference8 = 0, reference7 = 0;
        for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
            if (!clear(i - 3 - fx, j - 3 - fy)) continue;
            dense += taps(i, fx) * taps(j, fy);
            box7 += box(i, fx) * box(j, fy);
        }
        for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++) {
            const u = (i + 0.5) / 64 - 0.5, v = (j + 0.5) / 64 - 0.5;
            if (clear(8 * u, 8 * v)) reference8 += 1 / 4096;
            if (clear(7 * u, 7 * v)) reference7 += 1 / 4096;
        }
        const exact = (grid) => {
            const scale = grid / 4;
            const axis = v => {
                const p = (v + 0.5) * scale;
                const f = p - Math.floor(p);
                return Array.from({ length: 2 * grid + 1 }, (_, i) => ({
                    offset: (i - grid + 0.5 - f) / scale,
                    weight: (i === 0 ? 1 - f : i === 2 * grid ? f : 1) / (2 * grid),
                }));
            };
            let sum = 0;
            const xx = axis(uv.x), yy = axis(uv.y);
            for (const u of xx) for (const v of yy) if (clear(u.offset, v.offset)) sum += u.weight * v.weight;
            return sum;
        };
        const gaussian = (x, s) => Math.abs(x) >= 8 ? 0 : Math.exp(-0.5 * (x / s) ** 2);
        // The 4k soft filter shifts the discrete Gaussian by interpolating
        // the two neighboring kernels. The reference evaluates a continuous
        // Gaussian on a denser grid covering the same support.
        const sigma = 4 * Number(p.get('softSun') || 0.57735);
        if (!(sigma >= 1.6 && sigma <= 4)) throw Error('Use softSun between 0.4 and 1');
        const mask = Array.from({ length: 16 }, (_, i) => Array.from({ length: 16 }, (_, j) => clear(i - 7 - fx, j - 7 - fy)));
        const ref = Array.from({ length: 96 }, (_, i) => Array.from({ length: 96 }, (_, j) => clear((i - 47.5) / 6, (j - 47.5) / 6)));
        const measure = s => {
            const tap = (x, f) => gaussian(x, s) * (1 - f) + gaussian(x - 1, s) * f;
            const weighted = (cells, w) => {
                let sum = 0, total = 0;
                for (let i = 0; i < cells.length; ++i) for (let j = 0; j < cells.length; ++j) {
                    const v = w(i, fx) * w(j, fy);
                    if (cells[i][j]) sum += v;
                    total += v;
                }
                return sum / total;
            };
            return { sigma: s, sampled: weighted(mask, (i, f) => tap(i - 7, f)),
                reference: weighted(ref, i => gaussian((i - 47.5) / 6, s)) };
        };
        samples.push({ frame: n, dense, reference8, box7, reference7, box8: exact(4), box12: exact(6), box16: exact(8), soft: measure(sigma) });
    }
    return { x, y, frame, phase: [fx, fy], movingBlockersOnly: samples };
}

const points = new Map();
const cases = [];
for (const file of files) {
    const run = JSON.parse(readFileSync(file, 'utf8'));
    const p = new URLSearchParams(run.query);
    if (run.width !== width || run.height !== height || (p.get('scene') ?? 'sponza') !== 'sponza' ||
        (!p.has('lights') && !(p.has('orbitLights') && p.has('shapes'))) ||
        ['rail', 'static', 'profileThrow', 'lab', 'seventh'].some(k => p.has(k)) || !run.moving?.spikes) {
        throw new Error('Expected a fixed 1080p Sponza replay with spikes and either lights=16/32 or orbitLights + shapes');
    }
    const fixture = stressLights(p, new T.Scene(), sphere);
    if (fixture) for (const mesh of fixture.meshes) mesh.name += ' ' + mesh.geometry.type;
    const prefix = fixture ? fixture.meshes.length + '/' + fixture.movers + '/' : '';
    const records = {};
    if (sunArg) records.sun = sunProbe(sunArg.slice(6).split(',').map(Number), fixture, p);
    if (tap) {
        const [lane, x, y, frame] = tap.slice(6).split(',').map(Number);
        const count = fixture?.meshes.length;
        if (!count || Number(p.get('capacity') ?? count) !== count || !p.has('surface') || p.has('textured') || !p.has('shadows') ||
            ![lane, x, y, frame].every(n => Number.isInteger(n) && n >= 0) || lane >= count || x >= width || y >= height)
            throw Error('Expected --tap=lane,x,y,frame with untextured stress lights, surface weights and an explicit shadow budget');
        const { pitch, w, h } = lightGrid(width, height, count, Number(p.get('shadows')), p.has('refine'));
        // Mirror rcTapOffset and the clamped bilinear footprint in rcDirectEmitters.
        const axis = (v, k, n, size) => {
            const phase = Math.fround(0.5 + Math.fround(lane * Math.fround(k)));
            const offset = Math.floor(Math.fround((phase % 1) * pitch));
            const first = Math.floor((v - offset) / pitch);
            return [first, first + 1].map(t => Math.min(size - 1, Math.max(0, Math.min(n - 1, t)) * pitch + offset));
        };
        records.receiver = inspect({ x, y, frame }, fixture);
        records.taps = axis(y, 0.569840296, h, height).flatMap(ty =>
            axis(x, 0.754877666, w, width).map(tx => inspect({ x: tx, y: ty, frame }, fixture)));
    }
    for (const signal of ['display', 'irradiance']) {
        for (const group of ['all', 'receiver', 'clear']) {
            const scores = run.moving.spikes[signal][group];
            if (!scores) continue;
            for (const [kind, pixel] of [['tile', scores.worstTile?.pixel], ['single', scores.worstPixel]]) {
                if (!pixel) continue;
                const id = prefix + [pixel.x, pixel.y, pixel.frame].join(',');
                if (!points.has(id)) points.set(id, inspect(pixel, fixture ?? undefined));
                records[[signal, group, kind].join('.')] = { id, display: pixel.display, irradiance: pixel.irradiance };
            }
        }
    }
    for (const pixel of run.moving.spikes.sentinels ?? []) {
        const id = prefix + [pixel.x, pixel.y, pixel.frame].join(',');
        if (!points.has(id)) points.set(id, inspect(pixel, fixture ?? undefined));
    }
    for (const pixel of run.moving.spikes.display.clear?.flashes ?? []) {
        const id = prefix + [pixel.x, pixel.y, pixel.frame].join(',');
        if (!points.has(id)) points.set(id, inspect(pixel, fixture ?? undefined));
        records['flash.' + id] = { id, display: pixel.display, irradiance: pixel.irradiance };
    }
    cases.push({ query: run.query, records });
}
if (!files.length) {
    for (const [x, y, frame] of [[696, 640, 308], [704, 608, 308], [712, 624, 304]])
        points.set([x, y, frame].join(','), inspect({ x, y, frame }));
}
console.log(JSON.stringify({
    fovYDeg: gallery.fovYDeg, width, height, staticCenterTest: !!background.length,
    subpixelsPerPixel: 64, cases, points: Object.fromEntries(points),
}, (_key, value) => typeof value === 'number' ? +value.toFixed(6) : value, 2));
