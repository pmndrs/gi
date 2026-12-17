// CPU visibility test for the incremental direct irradiance from the seventh
// sphere. Run from the GI root after tools/audit/setup.mjs and a lit replay.
import { readFileSync } from 'node:fs';
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { MeshBVH } from 'three-mesh-bvh';

const file = process.argv[2];
if (!file) throw new Error('Pass a lit Sponza replay JSON path');
const input = JSON.parse(readFileSync(file, 'utf8'));
const run = input.lab ?? input;
const frames = run.frames.filter((f) => f.frame >= 0);
if (run.event !== 'lit' || frames.length !== 120 || frames.some((f, i) => f.frame !== i || f.transforms?.length !== 7 || !f.ball || f.transforms.some((m) => !m.slice(0, 3).every(Number.isFinite)))) {
    throw new Error('Expected a lit throw with seven transforms per frame');
}

// Decode the same quantized geometry without browser image resources.
// Ignore translucent decals. Opaque triangles here block light on either side.
globalThis.ProgressEvent ??= class { constructor(type, init) { this.type = type; Object.assign(this, init); } };
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const positions = [], indices = [];
for (const asset of ['ultra-light/sponza', 'curtains/curtains']) {
    const name = 'examples/audit/local/' + asset;
    const gltf = JSON.parse(readFileSync(name + '.gltf', 'utf8'));
    gltf.buffers[0].uri = 'data:application/octet-stream;base64,' + readFileSync(name + '.bin').toString('base64');
    gltf.materials = gltf.materials.map(({ alphaMode }) => ({ alphaMode }));
    delete gltf.textures;
    delete gltf.images;
    const { scene } = await loader.parseAsync(JSON.stringify(gltf), '');
    scene.updateMatrixWorld(true);
    scene.traverse((mesh) => {
        if (!mesh.isMesh || mesh.material.transparent) return;
        const p = new T.Vector3();
        const start = positions.length / 3;
        const attr = mesh.geometry.getAttribute('position');
        for (let i = 0; i < attr.count; i++) {
            p.fromBufferAttribute(attr, i).applyMatrix4(mesh.matrixWorld);
            positions.push(p.x, p.y, p.z);
        }
        const index = mesh.geometry.index;
        for (let i = 0; i < (index ? index.count : attr.count); i++) indices.push(start + (index ? index.getX(i) : i));
    });
}
const geo = new T.BufferGeometry();
geo.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
geo.setIndex(indices);
const bvh = new MeshBVH(geo);
const camera = new T.Matrix4().fromArray(run.camera);
const unproject = new T.Matrix4().fromArray(run.projection).invert();
const origin = new T.Vector3().setFromMatrixPosition(camera);
const radius = 0.48;
const rgb = new T.Color(0xff5022);
const emission = 2 * (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b);
const poses = frames.map(({ transforms }) => transforms.map((p) => new T.Sphere(new T.Vector3().fromArray(p), radius)));
const hit = new T.Vector3();

function receivers(patch) {
    const samples = [];
    const w = Math.round(patch.w * run.width), h = Math.round(patch.h * run.height);
    for (let j = 0; j < 8; j++) {
        for (let i = 0; i < 12; i++) {
            const x = Math.round(run.width * patch.x) + Math.floor((i + 0.5) * w / 12) + 0.5;
            const y = Math.round(run.height * patch.y) + Math.floor((j + 0.5) * h / 8) + 0.5;
            const dir = new T.Vector3(x * 2 / run.width - 1, 1 - y * 2 / run.height, 0.5)
                .applyMatrix4(unproject).transformDirection(camera);
            const ray = new T.Ray(origin, dir);
            const wall = bvh.raycastFirst(ray, T.DoubleSide);
            if (!wall) continue;
            // Use only static surfaces that remain visible for the full throw.
            if (poses.some((pose) => pose.some((s) => ray.intersectSphere(s, hit) && origin.distanceTo(hit) < wall.distance))) continue;
            const n = wall.face.normal.clone();
            if (n.dot(dir) > 0) n.negate();
            samples.push({ point: wall.point.clone().addScaledVector(n, 0.0005), normal: n });
        }
    }
    if (!samples.length) throw new Error('No stationary receivers in ' + patch.name);
    return samples;
}

const ray = new T.Ray(), up = new T.Vector3(), tangent = new T.Vector3(), bitangent = new T.Vector3(), axis = new T.Vector3();
// Integrate cosine and visibility over the sphere's cone with a deterministic
// equal-solid-angle spiral. No point-light proxy and no cache samples.
function direct({ point, normal }, spheres, count) {
    const sphere = spheres[6];
    axis.subVectors(sphere.center, point);
    const distance = axis.length();
    if (distance <= radius) throw new Error('Receiver inside the sphere');
    axis.normalize();
    const extent = 1 - Math.sqrt(1 - (radius / distance) ** 2);
    if (normal.dot(axis) < -radius / distance) return 0;
    up.set(0, 1, 0);
    if (Math.abs(axis.y) > 0.99) up.set(1, 0, 0);
    tangent.crossVectors(up, axis).normalize();
    bitangent.crossVectors(axis, tangent);
    ray.origin.copy(point);
    let sum = 0;
    for (let i = 0; i < count; i++) {
        const z = 1 - (i + 0.5) * extent / count, r = Math.sqrt(1 - z * z);
        const theta = i * Math.PI * (3 - Math.sqrt(5));
        ray.direction.copy(axis).multiplyScalar(z).addScaledVector(tangent, r * Math.cos(theta)).addScaledVector(bitangent, r * Math.sin(theta));
        const cosine = normal.dot(ray.direction);
        if (cosine <= 0) continue;
        const t = distance * z - Math.sqrt(Math.max(0, radius ** 2 - distance ** 2 * (1 - z * z)));
        if (bvh.raycastFirst(ray, T.DoubleSide, 0.0001, t)) continue;
        let blocked = false;
        for (let k = 0; k < 6; k++) {
            if (ray.intersectSphere(spheres[k], hit) && point.distanceToSquared(hit) < t * t) {
                blocked = true;
                break;
            }
        }
        if (!blocked) sum += cosine;
    }
    return emission * 2 * Math.PI * extent * sum / count;
}

const rays = Number(process.argv[3] ?? 64);
if (!Number.isInteger(rays) || rays < 1) throw new Error('Expected a positive whole number of rays');
const patches = run.patches.map((patch) => {
    const samples = receivers(patch);
    const perPoint = poses.map((spheres) => samples.map((sample) => direct(sample, spheres, rays)));
    const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
    const series = perPoint.map(mean);
    // Average absolute one-frame reversals on the same surface points.
    // Unlike temporal.ts the units here remain linear irradiance.
    const reversals = perPoint.slice(2).map((row, f) => mean(row.map((v, i) => {
        const a = perPoint[f + 1][i] - perPoint[f][i], b = v - perPoint[f + 1][i];
        return a * b < 0 ? Math.min(Math.abs(a), Math.abs(b)) : 0;
    })));
    const peak = Math.max(...series);
    return { patch: patch.name, receivers: samples.length, first: series[0], peak, peakFrame: frames[series.indexOf(peak)].frame, meanReversal: mean(reversals), peakReversal: Math.max(...reversals), series };
});
console.log(JSON.stringify({ source: file, triangles: indices.length / 3, rays, patches }, (k, v) => typeof v === 'number' ? +v.toFixed(8) : v, 2));
