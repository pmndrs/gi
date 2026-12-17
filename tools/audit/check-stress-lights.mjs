import assert from 'node:assert/strict';
import * as T from 'three/webgpu';
import { stressLights, STRESS_PERIOD } from '../../examples/audit/stress-lights.ts';
import { emitterReader } from '../../examples/audit/emitters.ts';
import { EmitterTable } from '../../packages/cache/src/emitter-table.ts';

const sphere = new T.SphereGeometry(1, 32, 16);
const make = query => stressLights(new URLSearchParams(query), new T.Scene(), sphere);
assert.equal(make('orbitLights&shapes'), null);
for (const query of ['lights=15', 'lights=16&scene=classroom', 'lights=16&lab=lit', 'lights=32&profileThrow', 'lights=16&static', 'lights=32&seventh']) {
    assert.throws(() => make(query));
}

const partial = make('lights=32&movers=2');
const positions = partial.meshes.map(mesh => mesh.position.clone());
partial.move(123);
for (const [i, mesh] of partial.meshes.entries()) assert.equal(mesh.position.equals(positions[i]), i >= 2);
assert.throws(() => make('lights=16&movers=17'));
const small = make('lights=16'), large = make('lights=32');
assert.equal(small.meshes.length, 16);
assert.equal(large.meshes.length, 32);
const radii = large.meshes.map(mesh => {
    mesh.geometry.computeBoundingSphere();
    const bound = mesh.geometry.boundingSphere;
    assert.equal(bound.center.length(), 0);
    return bound.radius * mesh.scale.x;
});
const poses = () => large.meshes.map(m => [...m.position.toArray(), ...m.quaternion.toArray()]);
const initial = poses();
const previous = large.meshes.map(mesh => mesh.position.clone());
const rotations = large.meshes.map(mesh => mesh.quaternion.clone());
for (let frame = 1; frame <= STRESS_PERIOD; frame++) {
    small.move(frame);
    large.move(frame);
    large.meshes.forEach((mesh, i) => {
        if (i < 16) {
            const other = small.meshes[i];
            assert.equal(mesh.geometry.type, other.geometry.type);
            assert.ok(mesh.position.equals(other.position) && mesh.quaternion.equals(other.quaternion));
            assert.ok(mesh.material.emissive.equals(other.material.emissive));
            assert.equal(mesh.material.emissiveIntensity, other.material.emissiveIntensity);
        }
        const { position: p, quaternion: q } = mesh;
        const step = p.distanceTo(previous[i]);
        assert.ok(step > 0 && step < 0.025);
        if (mesh.geometry !== sphere) assert.ok(q.angleTo(rotations[i]) > 0);
        previous[i].copy(p);
        rotations[i].copy(q);
        const r = radii[i];
        assert.ok(p.y > r && p.y + r < 4 && p.z - r > -2.6 && p.z + r < 2.5 && p.x - r > -7.5 && p.x + r < 7.75);
        for (let k = 0; k < i; k++) assert.ok(p.distanceTo(large.meshes[k].position) > r + radii[k]);
    });
}
assert.deepEqual(poses(), initial);
large.move(117);
const replay = poses();
large.move(29);
large.move(117 + STRESS_PERIOD);
assert.deepEqual(poses(), replay);

// Use the real reader and table with deterministic instance IDs.
function pack({ meshes }, textured = false) {
    const slots = meshes.map((mesh, index) => [mesh, [index]]);
    const adapter = { sync: { instanceVersion: 0, mirroredInstances: () => slots } };
    const gi = { scene: { instanceIndex: id => id } };
    meshes.forEach(mesh => mesh.updateMatrixWorld(true));
    const sources = emitterReader()(adapter, gi, meshes, sphere);
    const table = new EmitterTable();
    table.pack(sources, meshes.length, 4096);
    assert.equal(table.slots.size, meshes.length - Number(textured));
    assert.equal(table.skipped, 0);
    assert.equal(table.slots.has(0), !textured);
    assert.equal(sources.filter(s => 'radius' in s).length, meshes.length / 2);
    assert.equal(table.triangleCount, 1152 * meshes.length / 16 - (textured ? 512 : 0));
}
pack(small);
pack(large);
const textured = make('lights=32&textured');
assert.ok(textured.meshes[0].material.emissiveMap?.isDataTexture);
assert.ok(textured.meshes[0].visible && textured.meshes[0].material.emissiveIntensity > 0);
pack(textured, true);
console.log('Sponza 16/32 lights passed motion, clearance, replay, table and texture exclusion checks.');
