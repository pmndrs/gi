import * as T from 'three/webgpu';

export const STRESS_PERIOD = 600;
const colors = [0xff8c42, 0x65dfff, 0xff4264, 0xffcf73, 0x68ffbc, 0xad81ff];

/** Optional unsupported source. The ordinary GI hit path samples the map.
 * emitterReader skips it when building the uniform-radiance light table. */
function stripes() {
    const texture = new T.DataTexture(new Uint8Array([
        255, 255, 255, 255, 28, 28, 28, 255, 255, 255, 255, 255, 28, 28, 28, 255,
    ]), 4, 1);
    texture.needsUpdate = true;
    return texture;
}

/** The first sixteen motions and intensities stay fixed as the second tier
 * is added. Total emitted power grows with count. Frame time is in 60 Hz ticks. */
export function stressLights(params: URLSearchParams, scene: T.Scene, sphere: T.SphereGeometry) {
    const count = params.get('lights');
    if (count === null) return null;
    if (count !== '16' && count !== '32') throw new Error('Choose lights=16 or lights=32');
    if ((params.get('scene') ?? 'sponza') !== 'sponza' || ['static', 'lab', 'profileThrow', 'seventh'].some(key => params.has(key))) {
        throw new Error('Moving lights require Sponza without static, lab, profileThrow or seventh');
    }
    const movers = Number(params.get('movers') ?? count);
    if (!Number.isInteger(movers) || movers < 0 || movers > Number(count)) throw new Error('Invalid moving light count');
    // Include indexed, nonindexed and concave meshes on both sides of the
    // 128-face sampling limit. Each geometry fits a centered 0.29 m sphere.
    const shapes = [
        new T.TorusGeometry(0.22, 0.07, 8, 32),
        new T.IcosahedronGeometry(0.26, 0),
        new T.OctahedronGeometry(0.28),
        new T.DodecahedronGeometry(0.26),
    ];
    const meshes = Array.from({ length: Number(count) }, (_, i) => {
        const station = (i >> 1) % 8;
        const isMesh = (i + (station >> 2) + (i >> 4)) % 2 === 0;
        const geometry = isMesh ? shapes[station % shapes.length] : sphere;
        const material = new T.MeshStandardMaterial({
            color: 0x161616, emissive: colors[i % colors.length], emissiveIntensity: isMesh ? 4 : 2,
        });
        if (i === 0 && params.has('textured')) material.emissiveMap = stripes();
        const mesh = new T.Mesh(geometry, material);
        mesh.name = 'Sponza moving light ' + i;
        if (!isMesh) mesh.scale.setScalar(0.25);
        mesh.castShadow = mesh.receiveShadow = true;
        scene.add(mesh);
        return mesh;
    });
    function move(frame: number) {
        const t = (frame % STRESS_PERIOD) * (2 * Math.PI / STRESS_PERIOD);
        for (let i = 0; i < meshes.length; i++) {
            const mesh = meshes[i];
            // Keep stationary geometry at its initial pose. The same split
            // lets the CPU raycast verifier reproduce a sparse workload.
            if (i >= movers && frame !== 0) continue;
            const station = (i >> 1) % 8;
            const side = i % 2 ? 1 : -1;
            const upper = (station + (i % 2) + (i >> 4)) % 2;
            const phase = i * 2.39996323;
            const angle = (2 + (i % 3)) * t + phase;
            // The ground-floor colonnades begin at z = -2.6 and +2.5 m.
            // The closest neighboring stations stay 0.75 m apart along x.
            mesh.position.set(
                -3.45 + 1.35 * station + 0.3 * Math.sin(angle),
                1.1 + 1.85 * upper + 0.41 * Math.sin(3 * t + 2 * phase),
                side * (1.47 + 0.36 * Math.cos(angle)),
            );
            if (mesh.geometry !== sphere) mesh.rotation.set(2 * t + phase, side * 3 * t + phase, t);
        }
    }
    move(0);
    return { meshes, move, movers };
}
