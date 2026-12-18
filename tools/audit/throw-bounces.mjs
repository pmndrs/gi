// CPU path trace of the incremental diffuse irradiance from the seventh
// sphere. Run from the GI root after tools/audit/setup.mjs and a lit replay.
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { MeshBVH } from 'three-mesh-bvh';
import { TemporalProbe } from '../../examples/audit/temporal.ts';

// Audit the parked emitter against a denser 48 x 32 grid without
// changing the checked-in full-throw benchmark or its receiver grid.
// For daylight direct irradiance at frames -1 through 5, use
// node tools/audit/throw-bounces.mjs seven-light-lit.json 64 --flash --decals
// The positional count controls direct rays per emitter in this mode.
const flash = process.argv.includes('--flash');
const park = process.argv[4] === '--park';
const withDecals = process.argv.includes('--decals');
const background = process.argv.includes('--background');
if (background && (!park || !withDecals)) throw Error('Use --park --decals --background for the six-light control');
if (flash && (park || !withDecals)) throw Error('Use --flash --decals with a daylight replay');
if (withDecals && !park && !flash) throw Error('Use --park --decals');
const columns = park ? 48 : 12;
const rowsPerPatch = park ? 32 : 8;
const earlyFrames = park ? 1 : 5;
const file = process.argv[2] ?? 'tools/audit/throw-fixture.json';
if (!file) throw new Error('Pass a lit Sponza replay JSON path');
const input = JSON.parse(readFileSync(file, 'utf8'));
const run = input.lab ?? input;
const frames = run.frames.filter((f) => f.frame >= 0);
if (run.event !== 'lit' || frames.length !== 120 || frames.some((f, i) => f.frame !== i || f.transforms?.length !== 7 || !f.ball || f.transforms.some((m) => !m.slice(0, 3).every(Number.isFinite)))) {
    throw new Error('Expected a lit throw with seven transforms per frame');
}

// Decode the same quantized geometry without browser image resources.
// The historical control ignores blended decals. --park --decals estimates their
// expected transmission for GI rays. Camera rays still hit opaque receivers.
globalThis.ProgressEvent ??= class { constructor(type, init) { this.type = type; Object.assign(this, init); } };
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const decalPositions = [], decalIndices = [], decalUvs = [];
let decalAlpha, decalOpacity;
const positions = [], indices = [], uvs = [], surfaceIds = [], surfaces = [];
const textureSize = 128;
const textures = new Map();
function loadTexture(gltf, root, info) {
    if (!info) return null;
    const tex = gltf.textures[info.index];
    const path = join(root, gltf.images[tex.extensions.EXT_texture_avif.source].uri);
    if (!textures.has(path)) {
        const data = execFileSync('ffmpeg', ['-v', 'error', '-i', path, '-vf', 'scale=' + textureSize + ':' + textureSize, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']);
        assert.equal(data.length, textureSize ** 2 * 3);
        textures.set(path, data);
    }
    return textures.get(path);
}
const linear = Array.from({length: 256}, (_, i) => new T.Color(i * 0x010101).r);
function reflectance(wall) {
    const surface = surfaces[surfaceIds[wall.face.a]];
    const { base, metal, factor, metallic } = surface;
    const coord = (u) => Math.min(textureSize - 1, Math.floor((u - Math.floor(u)) * textureSize));
    const offset = wall.uv ? 3 * (coord(wall.uv.x) + textureSize * coord(wall.uv.y)) : 0;
    const diffuse = 1 - metallic * (metal ? metal[offset + 2] / 255 : 1);
    return new T.Color(...[0, 1, 2].map((k) => diffuse * factor[k] * (base ? linear[base[offset + k]] : 1)));
}
for (const asset of ['ultra-light/sponza', 'curtains/curtains']) {
    const name = 'examples/audit/local/' + asset;
    const gltf = JSON.parse(readFileSync(name + '.gltf', 'utf8'));
    gltf.buffers[0].uri = 'data:application/octet-stream;base64,' + readFileSync(name + '.bin').toString('base64');
    if (withDecals) for (const m of gltf.materials.filter(m => m.alphaMode === 'BLEND')) {
        // Only Sponza's zero-diffuse dirt decal can be treated as an absorber.
        const pbr = m.pbrMetallicRoughness;
        assert.ok(!decalAlpha && m.name === 'dirt_decal' && !pbr.metallicRoughnessTexture && (pbr.metallicFactor ?? 1) === 1);
        const tex = gltf.textures[pbr.baseColorTexture.index];
        const path = join(dirname(name), gltf.images[tex.extensions.EXT_texture_avif.source].uri);
        // Alpha is the second AVIF plane. Match mip 1 of the 256 px texture store approximately.
        decalAlpha = execFileSync('ffmpeg', ['-v', 'error', '-i', path, '-map', '0:1', '-vf', 'scale=128:128',
            '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1']);
        assert.equal(decalAlpha.length, 128 ** 2);
        decalOpacity = pbr.baseColorFactor?.[3] ?? 1;
    }
    const materials = gltf.materials.map(({ name: material, pbrMetallicRoughness: pbr }) => ({
        material, factor: pbr.baseColorFactor ?? [1, 1, 1], metallic: pbr.metallicFactor ?? 1,
        base: flash ? null : loadTexture(gltf, dirname(name), pbr.baseColorTexture),
        metal: flash ? null : loadTexture(gltf, dirname(name), pbr.metallicRoughnessTexture),
    }));
    gltf.materials = gltf.materials.map(({ alphaMode }, i) => ({ name: 'm' + i, alphaMode }));
    delete gltf.textures;
    delete gltf.images;
    const { scene } = await loader.parseAsync(JSON.stringify(gltf), '');
    scene.updateMatrixWorld(true);
    scene.traverse((mesh) => {
        if (!mesh.isMesh) return;
        if (mesh.material.transparent) {
            if (!withDecals) return;
            const position = mesh.geometry.getAttribute('position'), uv = mesh.geometry.getAttribute('uv');
            const index = mesh.geometry.index, start = decalPositions.length / 3;
            const vertex = new T.Vector3();
            for (let i = 0; i < position.count; i++) {
                vertex.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld);
                decalPositions.push(vertex.x, vertex.y, vertex.z);
                decalUvs.push(uv.getX(i), uv.getY(i));
            }
            for (let i = 0; i < (index ? index.count : position.count); i++) decalIndices.push(start + (index ? index.getX(i) : i));
            return;
        }
        const surface = surfaces.length;
        const material = materials[Number(mesh.material.name.slice(1))];
        assert.ok(material);
        surfaces.push({ ...material, asset, mesh: mesh.name });
        const uv = mesh.geometry.getAttribute('uv');
        assert.ok(uv || !material.base);
        const p = new T.Vector3();
        const start = positions.length / 3;
        const attr = mesh.geometry.getAttribute('position');
        for (let i = 0; i < attr.count; i++) {
            p.fromBufferAttribute(attr, i).applyMatrix4(mesh.matrixWorld);
            positions.push(p.x, p.y, p.z);
            surfaceIds.push(surface);
            uvs.push(uv?.getX(i) ?? 0, uv?.getY(i) ?? 0);
        }
        const index = mesh.geometry.index;
        for (let i = 0; i < (index ? index.count : attr.count); i++) indices.push(start + (index ? index.getX(i) : i));
    });
}
let decalTree;
if (withDecals) {
    assert.ok(decalAlpha && decalIndices.length);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(decalPositions, 3));
    geometry.setAttribute('uv', new T.Float32BufferAttribute(decalUvs, 2));
    geometry.setIndex(decalIndices);
    decalTree = new MeshBVH(geometry);
}
function decalTransmission(segment, distance) {
    if (!decalTree) return 1;
    let pass = 1;
    // Integrate independent stochastic alpha decisions. UVs repeat on both axes.
    const alpha = (x, y) => decalAlpha[(x & 127) + 128 * (y & 127)] / 255;
    for (const { uv } of decalTree.raycast(segment, T.DoubleSide, 0.0001, distance)) {
        const x = uv.x * 128 - 0.5, y = uv.y * 128 - 0.5;
        const i = Math.floor(x), j = Math.floor(y);
        const row = k => alpha(i, k) * (1 - (x - i)) + alpha(i + 1, k) * (x - i);
        pass *= 1 - decalOpacity * (row(j) * (1 - (y - j)) + row(j + 1) * (y - j));
    }
    return pass;
}
const geo = new T.BufferGeometry();
geo.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
geo.setAttribute('uv', new T.Float32BufferAttribute(uvs, 2));
geo.setIndex(indices);
const bvh = new MeshBVH(geo);
const camera = new T.Matrix4().fromArray(run.camera);
const unproject = new T.Matrix4().fromArray(run.projection).invert();
const origin = new T.Vector3().setFromMatrixPosition(camera);
const radius = 0.48;
const rgb = new T.Color(background ? 0xffffff : 0xff5022);
const intensity = (c) => (background ? 0.1 : 2) * (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b);
const poses = frames.map(({ transforms }) => transforms.map((p) => new T.Sphere(new T.Vector3().fromArray(p), radius)));
const hit = new T.Vector3();
if (background) {
    assert.deepEqual([run.width, run.height], [1920, 1080]);
    const fixture = JSON.parse(readFileSync('tools/audit/throw-fixture.json', 'utf8'));
    for (const key of ['camera', 'projection', 'patches']) assert.deepEqual(run[key], fixture[key]);
    assert.deepEqual(frames[0].transforms.map(p => p.slice(0, 3)), fixture.frames[0].transforms.map(p => p.slice(0, 3)));
}
// A parked source occupies only the first pose. Keep the historical full
// throw exclusion for ordinary measurements so the saved grid is stable.
const visiblePoses = flash ? poses.slice(0, 6) : background ? poses.slice(0, 1) : poses;

function receivers(patch) {
    const samples = [];
    const w = Math.round(patch.w * run.width), h = Math.round(patch.h * run.height);
    for (let j = 0; j < (flash ? Math.ceil(h / 3) : rowsPerPatch); j++) {
        for (let i = 0; i < (flash ? Math.ceil(w / 3) : columns); i++) {
            const x = Math.round(run.width * patch.x) + (flash ? i * 3 : Math.floor((i + 0.5) * w / columns)) + 0.5;
            const y = Math.round(run.height * patch.y) + (flash ? j * 3 : Math.floor((j + 0.5) * h / rowsPerPatch)) + 0.5;
            const dir = new T.Vector3(x * 2 / run.width - 1, 1 - y * 2 / run.height, 0.5)
                .applyMatrix4(unproject).transformDirection(camera);
            const ray = new T.Ray(origin, dir);
            const wall = bvh.raycastFirst(ray, T.DoubleSide);
            if (!wall) continue;
            // Use only static surfaces that remain visible for the full throw.
            if (visiblePoses.some((pose) => pose.some((s) => ray.intersectSphere(s, hit) && origin.distanceTo(hit) < wall.distance))) continue;
            const n = wall.face.normal.clone();
            if (n.dot(dir) > 0) n.negate();
            samples.push({ x: x - 0.5, y: y - 0.5, id: surfaceIds[wall.face.a], point: wall.point.clone().addScaledVector(n, 0.0005), normal: n });
        }
    }
    if (!samples.length) throw new Error('No stationary receivers in ' + patch.name);
    return samples;
}

const ray = new T.Ray(), up = new T.Vector3(), tangent = new T.Vector3(), bitangent = new T.Vector3(), axis = new T.Vector3();
const count = Number(process.argv[3] ?? 64);
if (!Number.isInteger(count) || count < 8 || count % 8 !== 0) throw new Error('Paths per point must be a positive multiple of eight');
const directSamples = 64;
function orient(direction, z, theta) {
    up.set(0, 1, 0);
    if (Math.abs(direction.y) > 0.99) up.set(1, 0, 0);
    tangent.crossVectors(up, direction).normalize();
    bitangent.crossVectors(direction, tangent);
    const r = Math.sqrt(1 - z * z);
    return ray.direction.copy(direction).multiplyScalar(z).addScaledVector(tangent, r * Math.cos(theta)).addScaledVector(bitangent, r * Math.sin(theta));
}
function intersects(ball, distance) {
    return ray.intersectSphere(ball, hit) && ray.origin.distanceToSquared(hit) < distance * distance;
}
function shadow(tree, spheres, distance) {
    if (tree.raycastFirst(ray, T.DoubleSide, 0.0001, distance)) return 'architecture';
    for (let k = 0; k < spheres.length - 1; k++) if (intersects(spheres[k], distance)) return 'sphere';
    return 'clear';
}
// A synthetic wall in front of a source must suppress it. A wall beyond
// the source cannot attenuate it. Verify the sphere occluder independently.
const panel = new MeshBVH(new T.PlaneGeometry(2, 2));
ray.origin.set(0, 0, 1);
ray.direction.set(0, 0, -1);
assert.equal(shadow(panel, [], 2), 'architecture');
assert.equal(shadow(panel, [], 0.9), 'clear');
assert.equal(shadow(panel, [new T.Sphere(new T.Vector3(0, 0, 0.5), 0.1), null], 0.9), 'sphere');

// Reproduce the cell-mean cosine for the realtime aligned-probe case.
// The equal-area square maps radius=max(abs(2u-1),abs(2v-1)) to z=1-radius².
// The 4 x 4 quadrature matches rcProbeCellSH (screen-irradiance.ts).
const cellCosines = Array.from({ length: 64 }, (_, k) => {
    let sum = 0;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        const u = ((k % 8) + (i + 0.5) / 4) / 8;
        const v = ((k >> 3) + (j + 0.5) / 4) / 8;
        sum += 1 - Math.max(Math.abs(2 * u - 1), Math.abs(2 * v - 1)) ** 2;
    }
    return sum / 16;
});
const b1 = new T.Vector3(), b2 = new T.Vector3();
function binnedCosine(n, d, cosine) {
    // rcGetOrthoVectors, rcToProbeFrame and rcMapToHemiOctahedronInverse.
    if (n.z !== 0) b1.set(0, -n.z, n.y).normalize();
    else b1.set(n.y, -n.x, 0).normalize();
    b2.crossVectors(n, b1);
    const x = d.dot(b1), y = d.dot(b2);
    const r = Math.sqrt(Math.max(0, 1 - cosine));
    const t = Math.atan2(Math.abs(y), Math.abs(x)) * 2 / Math.PI * r;
    const u = (r - t) * Math.sign(x), v = t * Math.sign(y);
    const index = a => Math.min(7, Math.max(0, Math.floor(4 * (1 + a))));
    return cellCosines[index(u + v) + 8 * index(u - v)];
}

function connect(vertex, pose, samples, stats, random, binned, blocked) {
    const { point, normal } = vertex;
    axis.subVectors(pose[6].center, point);
    const distance = axis.length();
    if (distance <= radius) return 0;
    axis.normalize();
    const extent = 1 - Math.sqrt(1 - (radius / distance) ** 2);
    if (normal.dot(axis) < -radius / distance) return 0;
    ray.origin.copy(point);
    let sum = 0;
    for (let i = 0; i < samples; i++) {
        const z = 1 - (random ? random() : (i + 0.5) / samples) * extent;
        const dir = orient(axis, z, random ? random() * 2 * Math.PI : i * Math.PI * (3 - Math.sqrt(5)));
        const cosine = normal.dot(dir);
        if (cosine <= 0) continue;
        const t = distance * z - Math.sqrt(Math.max(0, radius ** 2 - distance ** 2 * (1 - z * z)));
        const state = shadow(bvh, pose, t);
        if (stats) {
            stats[state]++;
            stats.unoccluded += 2 * Math.PI * extent * cosine * intensity(rgb) / samples;
        }
        if (state === 'clear') {
            const pass = decalTransmission(ray, t);
            sum += cosine * pass;
            if (blocked) {
                for (let j = 1; j < blocked.length; j++) {
                    if (intersects(poses[j - 1][6], t)) blocked[j] += cosine * pass * 2 * Math.PI * extent / samples;
                }
            }
            if (binned) binned.sum += binnedCosine(normal, dir, cosine) * pass * 2 * Math.PI * extent / samples;
        }
    }
    return 2 * Math.PI * extent * sum / samples;
}

let seed = 1245291;
function random() {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return ((seed >>> 0) + 0.5) / 4294967296;
}

// Cache static geometry intersections for an identical set of cosine paths
// at every pose. Moving blockers terminate each segment at evaluation time.
function staticPath(receiver) {
    const out = [];
    let vertex = receiver;
    const throughput = rgb.clone();
    for (let depth = 1; depth <= 2; depth++) {
        ray.origin.copy(vertex.point);
        orient(vertex.normal, Math.sqrt(random()), 2 * Math.PI * random());
        const wall = bvh.raycastFirst(ray, T.DoubleSide, 0.0001);
        if (!wall) break;
        throughput.multiply(reflectance(wall));
        if (intensity(throughput) < 1e-8) break;
        const normal = wall.face.normal.clone();
        if (normal.dot(ray.direction) > 0) normal.negate();
        vertex = {
            point: wall.point.clone().addScaledVector(normal, 0.0005), normal,
            segment: ray.clone(), distance: wall.distance, weight: background ? throughput.clone() : intensity(throughput),
            lightSeed: (Math.floor(random() * 4294967296) ^ 0x41ac3523) || 1,
        };
        out.push(vertex);
    }
    return out;
}
function reflected(path, pose, result, color) {
    let transmission = 1;
    for (let depth = 0; depth < path.length; depth++) {
        const vertex = path[depth];
        ray.copy(vertex.segment);
        if (pose.some((s) => intersects(s, vertex.distance))) return;
        transmission *= decalTransmission(vertex.segment, vertex.distance);
        seed = vertex.lightSeed;
        result[depth] += transmission * (color ? intensity(vertex.weight.clone().multiply(color)) : vertex.weight) * connect(vertex, pose, 1, null, random);
    }
}
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
function summarize(framesInWindow, denominator) {
    const average = (name) => mean(framesInWindow.map((r) => r[name]));
    const batches = Array.from({ length: 8 }, (_, i) => mean(framesInWindow.map((v) => v.groups[i])));
    const indirect = mean(batches);
    const se = Math.sqrt(mean(batches.map((v) => (v - indirect) ** 2)) / 7);
    const direct = average('direct');
    const open = average('unoccluded') / denominator;
    return {
        direct, oneBounce: average('one'), twoBounces: average('two'), total: direct + indirect, indirectSE: se,
        unoccludedDirect: open, blockedFraction: open > 0 ? Math.max(0, 1 - direct / open) : null,
        architectureRays: average('architecture'), sphereRays: average('sphere'), visibleRays: average('clear'),
    };
}

// Keep all six starter lights at 0.1 intensity. Move a dark seventh
// sphere between y=-30 and its parked position, keeping identical rays.
// The seventh sphere blocks light. This reference omits its reflection.
function backgroundControl(patch) {
    const colors = [0xff5022, 0x1ddcff, 0xffb222, 0xe039ff, 0x42ff95, 0xff326c].map(c => new T.Color(c));
    const parked = poses[0], hidden = parked.map(s => s.clone());
    hidden[6].center.y = -30;
    const samples = receivers(patch);
    const paths = samples.map(point => Array.from({ length: count }, () => staticPath(point)));
    const states = [hidden, parked].map(original => {
        const groups = Array(8).fill(0);
        let direct = 0, binnedDirect = 0, one = 0, two = 0;
        for (const [k, color] of colors.entries()) {
            const pose = original.slice();
            // connect() expects the light in slot 6 and tests all other spheres.
            [pose[k], pose[6]] = [pose[6], pose[k]];
            for (const [i, point] of samples.entries()) {
                const bins = { sum: 0 };
                direct += intensity(color) * connect(point, pose, directSamples, null, null, bins) / samples.length;
                binnedDirect += intensity(color) * bins.sum / samples.length;
                for (const [j, path] of paths[i].entries()) {
                    const terms = [0, 0];
                    reflected(path, pose, terms, color);
                    const weight = 1 / (count * samples.length);
                    one += terms[0] * weight;
                    two += terms[1] * weight;
                    groups[j % 8] += (terms[0] + terms[1]) * 8 * weight;
                }
            }
        }
        return { direct, binnedDirect, one, two, total: direct + one + two, groups };
    });
    const [{ groups: a, ...hiddenState }, { groups: b, ...parkedState }] = states;
    const delta = b.map((x, i) => x - a[i]);
    const indirectDeltaSE = Math.sqrt(mean(delta.map(v => (v - mean(delta)) ** 2)) / 7);
    return { name: patch.name, receivers: samples.length, hidden: hiddenState, parked: parkedState,
        relativeChange: parkedState.total / hiddenState.total - 1, indirectDeltaSE };
}

// Daylight arrival. Reuse the six stationary lights' connections at every
// pose and only test them for additional occlusion by the thrown sphere.
function flashControl(patch) {
    const points = receivers(patch);
    const width = Math.ceil(Math.round(patch.w * run.width) / 3);
    assert.equal(points.length, width * Math.ceil(Math.round(patch.h * run.height) / 3));
    const colors = [0xff5022, 0x1ddcff, 0xffb222, 0xe039ff, 0x42ff95, 0xff326c].map(c => new T.Color(c));
    const total = Array.from({ length: 7 }, () => new Float64Array(points.length));
    const pose = poses[0].slice();
    pose[6] = new T.Sphere(new T.Vector3(0, -30, 0), radius);
    for (const [k, color] of colors.entries()) {
        const light = pose.slice();
        [light[k], light[6]] = [light[6], light[k]];
        for (const [i, p] of points.entries()) {
            const blocked = new Float64Array(total.length);
            const base = connect(p, light, count, null, null, null, blocked);
            for (let j = 0; j < total.length; j++) total[j][i] += intensity(color) * (base - blocked[j]);
        }
    }
    const probe = new TemporalProbe();
    const records = total.map((values, j) => {
        const frame = j - 1;
        const gpu = run.frames.find(f => f.frame === frame).stages['Emitter direct'][patch.name];
        const starters = mean(values);
        if (j) {
            for (const [i, p] of points.entries()) values[i] += intensity(rgb) * connect(p, poses[frame], count);
        }
        const cpu = probe.push(Float32Array.from(values));
        return { frame, cpu: cpu.mean, seventh: mean(values) - starters, reversal: j < 2 ? null : cpu.reversal,
            gpu: gpu.mean, gpuReversal: gpu.reversal };
    });
    return { name: patch.name, receivers: points.length, frames: records };
}
if (flash) {
    const fixture = JSON.parse(readFileSync('tools/audit/throw-fixture.json', 'utf8'));
    const params = new URLSearchParams(run.query);
    assert.ok(params.has('multi') && !params.has('seventh') && !params.has('solo') && params.get('capacity') === '7');
    assert.deepEqual([run.width, run.height], [1920, 1080]);
    for (const key of ['camera', 'projection', 'patches']) assert.deepEqual(run[key], fixture[key]);
    for (let j = 0; j < 6; j++) assert.deepEqual(frames[j].transforms.map(p => p.slice(0, 3)), fixture.frames[j].transforms);
    assert.deepEqual(run.frames.find(f => f.frame === -1).transforms, frames[0].transforms.slice(0, 6));
    console.log(JSON.stringify({ source: file, samples: count, patches: run.patches.slice(0, 2).map(flashControl) }, null, 2));
}
const windows = park ? [[0, 0]] : [[0, 4], [5, 10], [11, 20], [26, 54], [80, 89], [110, 119]];
const patches = [];
for (const patch of flash ? [] : run.patches) {
    if (background) {
        if (['Left curtain', 'Right curtain', 'Floor'].includes(patch.name)) patches.push(backgroundControl(patch));
        continue;
    }
    const samples = receivers(patch);
    const paths = samples.map((sample) => Array.from({ length: count }, () => staticPath(sample)));
    const nextSeed = seed;
    const early = samples.map(() => ({ direct: 0, indirect: 0, unoccluded: 0 }));
    const rows = (park ? poses.slice(0, 1) : poses).map((pose, frame) => {
        const row = { direct: 0, one: 0, two: 0, groups: Array(8).fill(0), unoccluded: 0, clear: 0, architecture: 0, sphere: 0 };
        for (let i = 0; i < samples.length; i++) {
            const prev = row.unoccluded;
            const contribution = intensity(rgb) * connect(samples[i], pose, directSamples, row);
            row.direct += contribution / samples.length;
            if (frame < earlyFrames) {
                early[i].direct += contribution / earlyFrames;
                early[i].unoccluded += (row.unoccluded - prev) / earlyFrames;
            }
            for (let j = 0; j < count; j++) {
                const terms = [0, 0];
                reflected(paths[i][j], pose, terms);
                const scale = 1 / (count * samples.length);
                if (frame < earlyFrames) early[i].indirect += (terms[0] + terms[1]) / (earlyFrames * count);
                row.one += terms[0] * scale;
                row.two += terms[1] * scale;
                row.groups[j % 8] += 8 * (terms[0] + terms[1]) * scale;
            }
        }
        assert.ok(row.direct <= row.unoccluded / samples.length + 1e-9);
        return row;
    });
    seed = nextSeed;
    const summary = windows.map(([start, end]) => ({ start, end, ...summarize(rows.slice(start, end + 1), samples.length) }));
    const ids = [...new Set(samples.map((p) => p.id))];
    const surfacesHit = ids.map((id) => {
        const { material, asset, mesh } = surfaces[id];
        return { id, asset, mesh, material, points: samples.filter((p) => p.id === id).length };
    });
    const points = samples.map(({ x, y, id }, i) => ({
        x, y, id, ...early[i],
        visibility: early[i].unoccluded <= 1e-7 ? 'back' : early[i].direct === 0 ? 'blocked' :
            early[i].direct < 0.9999 * early[i].unoccluded ? 'partial' : 'visible',
    }));
    patches.push({ name: patch.name, surfaces: surfacesHit, points, summary,
        direct: rows.map((r) => r.direct), total: rows.map((r) => r.direct + r.one + r.two) });
    console.error(patch.name, summary[0], ...(park ? [] : [summary[3]]));
}
if (background) {
    assert.equal(patches.length, 3);
    console.log(JSON.stringify({ source: file, background: 0.1, decals: true, columns, rowsPerPatch,
        pathsPerPoint: count, directSamples, patches }, null, 2));
} else if (!flash) {
    console.log(JSON.stringify({ source: file, ...(withDecals ? { decals: true } : {}), ...(park ? { park: true } : {}), triangles: indices.length / 3, textureSize, pathsPerPoint: count, directSamples, patches },
        (k, v) => typeof v === 'number' ? +v.toFixed(8) : v));
}
