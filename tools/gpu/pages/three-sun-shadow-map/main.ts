/**
 * The sun from three's shadow map (`ThreeGI`'s `sunShadowMap`) where the map
 * should do worst (issue #264): thin walls, a coarse map, a scene larger
 * than the map, a moving sun, a soft sun and a reversed depth buffer.
 *
 * The scene is a 6 x 3 x 6 m room with one window, or none, in an open
 * sunlit space. three draws the shadow map and `ThreeGI` hands it over, as
 * in an app. The page then traces the same rays again and again, from random points in
 * the room in random directions, as probes do, and reads the sun's light at
 * every hit three times: with a traced shadow ray, which is exact, from the
 * map with its edges blended, and from the map with its edges traced
 * (`sunShadowMapEdges`). Nothing here is noisy except the soft sun, so any difference is
 * the map's.
 *
 * How the numbers read: 100% is the sunlight the rays meet in the room with
 * its window open, traced. That light is what the first bounce is made of,
 * in any technique. `wronglyLit` is sunlight the map lets in that should not
 * be there, `wronglyDark` is sunlight it loses. In the closed room every bit
 * of light is a leak.
 *
 * `pnpm test:gpu --filter three-sun-shadow-map`
 */

import { BoxGeometry, DirectionalLight, Group, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene, Vector3, WebGPURenderer } from 'three/webgpu';
import { assert } from '../../client.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { SunShadowMap } from '../../../../packages/core/src/platform/contract/shade.ts';
import type { LightHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { ThreeGI } from '../../../../packages/three/src/three-gi.ts';
import { ShadeKernel } from '../hit-shading-shared/harness.ts';
import { runThreePage } from '../three-shared/harness.ts';

const ROOM = { width: 6, height: 3, depth: 6 };
const CENTRE = new Vector3(0, ROOM.height / 2, 0);
/** Towards the sun: in through the window, 35 degrees up and a little to one side. */
const TOWARDS_SUN = new Vector3(1, 0.72, 0.2).normalize();
const SUN_DISTANCE = 60;
const MAP_SIZE = 2048;
const RAYS = 1 << 18;

/** Wall thickness in metres. */
const THICKNESSES = [0.3, 0.1, 0.02];
/** One texel of the map on the ground, in metres: the map's width over 2048. */
const TEXELS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5];

/** Degrees the sun is swung round for each of the runs a wall and texel are averaged over. */
const SUN_TURNS = [0, -7, -14, -21];

/** Per ray: the sun's irradiance at its hit (luminance), or -1 for a ray that left through the window. */
const KERNEL = /* wgsl */ `
@group(1) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> outputs: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x + id.y * 65535u;
    if (index >= arrayLength(&outputs)) {
        return;
    }
    let ray = GiRay(inputs[2u * index].xyz, 0.0, inputs[2u * index + 1u].xyz, 1.0e6);
    let hit = giTraceClosest(ray);
    if (hit.t < 0.0) {
        outputs[index] = -1.0;
        return;
    }
    let random = vec2f(inputs[2u * index].w, inputs[2u * index + 1u].w);
    outputs[index] = giDirectIrradiance(giSurfaceAt(ray, hit), 0xfu, random).x;
}
`;

/** A seeded generator (mulberry32), so every arm and every run traces the same rays. */
function randomNumbers(seed: number): () => number {
    let state = seed;
    return () => {
        state = (state + 0x6d2b79f5) | 0;
        let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
        mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
        return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
    };
}

/** Rays from random points in the room, 1 cm clear of its surfaces, in directions spread evenly over the sphere. */
function roomRays(): Float32Array {
    const random = randomNumbers(264);
    const rays = new Float32Array(RAYS * 8);
    const within = (size: number): number => (random() - 0.5) * (size - 0.02);
    for (let ray = 0; ray < RAYS; ray++) {
        const up = 2 * random() - 1;
        const around = 2 * Math.PI * random();
        const flat = Math.sqrt(1 - up * up);
        rays.set([within(ROOM.width), CENTRE.y + within(ROOM.height), within(ROOM.depth), random(), flat * Math.cos(around), up, flat * Math.sin(around), random()], ray * 8);
    }
    return rays;
}

/** The room as closed boxes that overlap at the corners: floor, roof and four walls, the +x wall with a 2 x 1.2 m window if asked for. */
function room(thickness: number, window: boolean): Group {
    const group = new Group();
    const material = new MeshStandardMaterial({ color: 0xcccccc });
    const box = (from: readonly number[], to: readonly number[]): void => {
        const mesh = new Mesh(new BoxGeometry(to[0] - from[0], to[1] - from[1], to[2] - from[2]), material);
        mesh.position.set((from[0] + to[0]) / 2, (from[1] + to[1]) / 2, (from[2] + to[2]) / 2);
        mesh.castShadow = mesh.receiveShadow = true;
        group.add(mesh);
    };
    const x = ROOM.width / 2, y = ROOM.height, z = ROOM.depth / 2, t = thickness;
    box([-x - t, -t, -z - t], [x + t, 0, z + t]);
    box([-x - t, y, -z - t], [x + t, y + t, z + t]);
    box([-x - t, -t / 2, -z - t], [-x, y + t / 2, z + t]);
    box([-x - t, -t / 2, -z - t], [x + t, y + t / 2, -z]);
    box([-x - t, -t / 2, z], [x + t, y + t / 2, z + t]);
    if (window) {
        box([x, -t / 2, -z - t], [x + t, 0.9, z + t]);
        box([x, 2.1, -z - t], [x + t, y + t / 2, z + t]);
        box([x, 0.5, -z - t], [x + t, 2.5, -1]);
        box([x, 0.5, 1], [x + t, 2.5, z + t]);
    } else {
        box([x, -t / 2, -z - t], [x + t, y + t / 2, z + t]);
    }
    return group;
}

type Edges = 'blend' | 'trace';
const EDGES: readonly Edges[] = ['blend', 'trace'];

/** The sun's light at every ray's hit, summed (misses add none), with the hits counted. */
interface Light {
    readonly values: Float32Array;
    readonly sum: number;
    readonly hits: number;
}

/** One room on a platform of its own, with three drawing its shadow map. */
class Stage {
    readonly scene = new Scene();
    readonly camera = new PerspectiveCamera(70, 1, 0.05, 50);
    readonly sun = new DirectionalLight(0xffffff, 1);
    private readonly rays = roomRays();
    private sunHandle: LightHandle | null = null;
    /** The map `ThreeGI` last handed the platform. */
    private map: SunShadowMap | null = null;
    private handOver: (map: SunShadowMap | null) => void = () => {};
    private constructor(
        private readonly device: GPUDevice,
        private readonly renderer: WebGPURenderer,
        readonly platform: GIPlatformImpl,
        private threeGI: ThreeGI | null,
        private kernel: ShadeKernel | null,
    ) {}

    static async create(device: GPUDevice, renderer: WebGPURenderer, thickness: number, window: boolean): Promise<Stage> {
        const platform = new GIPlatformImpl(device, { label: 'sun shadow map room', sunShadowMap: true });
        // ThreeGI needs an output technique; this one does no work that is read here.
        platform.setOutput(platform.addTechnique(new DDGITechnique({ volume: { center: CENTRE.toArray(), size: [4, 2, 4], spacing: 2 }, warmUpPasses: 0 })));
        await platform.prepare();
        const stage = new Stage(device, renderer, platform, null, null);
        // three has no setting for a sun's size, so the soft sun is set on the platform's own light.
        const createLight = platform.scene.createLight.bind(platform.scene);
        platform.scene.createLight = (descriptor) => {
            const handle = createLight(descriptor);
            if (descriptor.type === 'directional') stage.sunHandle = handle;
            return handle;
        };
        const setSunShadowMap = platform.setSunShadowMap.bind(platform);
        stage.handOver = setSunShadowMap;
        platform.setSunShadowMap = (map) => {
            stage.map = map;
            setSunShadowMap(map);
        };
        const { scene, camera, sun } = stage;
        renderer.shadowMap.enabled = true;
        // three counts animation frames only while a loop runs; `renderOnly` waits for them.
        renderer.setAnimationLoop(() => {});
        scene.add(room(thickness, window), sun, sun.target);
        sun.castShadow = true;
        sun.shadow.mapSize.setScalar(MAP_SIZE);
        sun.shadow.camera.near = 0.5;
        sun.shadow.camera.far = 2 * SUN_DISTANCE;
        sun.target.position.copy(CENTRE);
        stage.aim(TOWARDS_SUN);
        camera.position.set(-2.5, 1.5, 2);
        camera.lookAt(2, 0.5, -1);
        stage.threeGI = new ThreeGI(platform, scene, { renderer, sunShadowMap: true, environment: null });
        await stage.frame();
        await platform.rays.whenBuilt();
        stage.kernel = await ShadeKernel.create(device, platform, 'sun at hits', KERNEL);
        return stage;
    }

    aim(towardsSun: Vector3): void {
        this.sun.position.copy(CENTRE).addScaledVector(towardsSun, SUN_DISTANCE);
    }

    /** The map's reach: `halfWidth` metres each way from the room's middle. */
    reach(halfWidth: number, near = 0.5): void {
        const shadowCamera = this.sun.shadow.camera;
        shadowCamera.left = shadowCamera.bottom = -halfWidth;
        shadowCamera.right = shadowCamera.top = halfWidth;
        shadowCamera.near = near;
        shadowCamera.updateProjectionMatrix();
    }

    soften(angularRadius: number): void {
        assert(this.sunHandle, 'the sun has not reached the platform');
        this.platform.scene.updateLight(this.sunHandle, { angularRadius });
    }

    /** The order ThreeGI documents: update, then render. */
    async frame(): Promise<void> {
        this.threeGI!.update(this.camera);
        await this.renderOnly();
    }

    /** Frames until three's map, its matrix and the platform's light all belong to the same sun. */
    async settle(): Promise<void> {
        for (let count = 0; count < 3; count++) await this.frame();
        this.threeGI!.update(this.camera);
        assert(this.threeGI!.sunShadowMapInUse, 'ThreeGI handed no shadow map over');
    }

    /** All three ways at this moment: the light as this frame's GI reads it, and traced. Takes the map away: `updateOnly` or `settle` before the next. */
    async measure(): Promise<Reading> {
        // The map as this frame's `update` handed it over, so only how its edges are read changes.
        const map = this.map;
        const blended = await this.readWith(map && { ...map, edges: 'blend' });
        const edgesTraced = await this.readWith(map && { ...map, edges: 'trace' });
        const traced = await this.readWith(null);
        return { blend: { traced, mapped: blended }, trace: { traced, mapped: edgesTraced } };
    }

    private readWith(map: SunShadowMap | null): Promise<Light> {
        this.handOver(map);
        return this.read();
    }

    updateOnly(): void {
        this.threeGI!.update(this.camera);
    }

    /**
     * One render in an animation frame of its own: three draws a shadow map
     * once per animation frame however often it renders, so renders in a
     * plain loop would leave the map behind.
     */
    async renderOnly(): Promise<void> {
        const before = this.renderer.info.frame;
        for (let tries = 0; this.renderer.info.frame === before; tries++) {
            assert(tries < 100, 'three counts no animation frames');
            await new Promise((resolve) => requestAnimationFrame(resolve));
        }
        this.renderer.render(this.scene, this.camera);
    }

    private async read(): Promise<Light> {
        const values = new Float32Array(await this.kernel!.run(this.rays, RAYS * 4, RAYS));
        let sum = 0, hits = 0;
        for (const value of values) {
            if (value < 0) continue;
            hits++;
            sum += value;
        }
        return { values, sum, hits };
    }

    async dispose(): Promise<void> {
        await this.device.queue.onSubmittedWorkDone();
        this.threeGI!.dispose();
        this.platform.dispose();
        this.sun.shadow.dispose();
    }
}

interface Result {
    /** Percent of the open room's traced sunlight. */
    traced: number;
    mapped: number;
    wronglyLit: number;
    wronglyDark: number;
}

/** The sun swung round the room's vertical axis. */
function turned(degrees: number): Vector3 {
    return TOWARDS_SUN.clone().applyAxisAngle(new Vector3(0, 1, 0), (degrees * Math.PI) / 180);
}

const round = (value: number): number => Math.round(value * 100) / 100;

interface Pair { readonly traced: Light; readonly mapped: Light }

/** One moment read three ways: each way of reading the map beside the same traced light. */
type Reading = Record<Edges, Pair>;

/** `full`: the open room's traced light over as many pairs. */
function compare(pairs: readonly Pair[], full: number): Result {
    let lit = 0, dark = 0, traced = 0, mapped = 0;
    for (const pair of pairs) {
        traced += pair.traced.sum;
        mapped += pair.mapped.sum;
        for (let ray = 0; ray < RAYS; ray++) {
            const delta = pair.mapped.values[ray] - pair.traced.values[ray];
            if (delta > 0) lit += delta;
            else dark -= delta;
        }
    }
    const percent = (value: number): number => round((100 * value) / full);
    return { traced: percent(traced), mapped: percent(mapped), wronglyLit: percent(lit), wronglyDark: percent(dark) };
}

await runThreePage(async ({ device, renderer, data, log }) => {
    const say = (name: string, result: Result): void => log(`${name}: traced ${result.traced}, map ${result.mapped}, wrongly lit ${result.wronglyLit}, wrongly dark ${result.wronglyDark}`);
    const results: Record<Edges, Record<string, Result>> = { blend: {}, trace: {} };
    const keep = (name: string, readings: readonly Reading[]): void => {
        for (const edges of EDGES) {
            results[edges][name] = compare(readings.map((reading) => reading[edges]), full);
            say(`${name}, edges ${edges}`, results[edges][name]);
        }
    };
    let full = 0;
    data.rays = RAYS;
    data.mapSize = MAP_SIZE;
    data.percentOfOpenRoomsTracedSun = results;

    // ---- Thin walls against a coarse map, with the window and without ----
    for (const thickness of THICKNESSES) {
        for (const window of [true, false]) {
            const stage = await Stage.create(device, renderer, thickness, window);
            for (const texel of TEXELS) {
                stage.reach((texel * MAP_SIZE) / 2);
                // Where the map's texels fall on the walls changes the answer, so it is the mean of a few sun angles.
                const readings: Reading[] = [];
                for (const degrees of SUN_TURNS) {
                    stage.aim(turned(degrees));
                    await stage.settle();
                    readings.push(await stage.measure());
                }
                assert(readings.every((reading) => reading.blend.traced.hits > RAYS * 0.9), 'too few rays hit the room');
                // Each thickness is read against its own open room: a thick wall's window lets less sun in.
                const tracedSum = readings.reduce((sum, reading) => sum + reading.blend.traced.sum, 0);
                if (window) full = tracedSum;
                else assert(tracedSum === 0, 'the closed room leaks with traced rays');
                keep(`${window ? 'open' : 'closed'} room, walls ${thickness * 100} cm, texel ${texel * 100} cm`, readings);
            }
            await stage.dispose();
        }
    }

    const stage = await Stage.create(device, renderer, 0.3, true);
    const record = async (name: string): Promise<void> => keep(name, [await stage.measure()]);
    stage.reach(20);
    await stage.settle();
    full = (await stage.measure()).blend.traced.sum;
    stage.updateOnly();
    await record('20 m reach, the one to compare the rest with');

    // ---- A scene larger than the map's reach ----
    // The map's edge then runs through the patch of sun on the floor.
    stage.reach(1.7);
    await stage.settle();
    await record('reach smaller than the room (3.4 m across)');
    // A slab between the sun and the window, 15 m up the sun's line: it shades the whole room.
    const slab = new Mesh(new BoxGeometry(12, 0.3, 12), new MeshStandardMaterial());
    slab.position.copy(CENTRE).addScaledVector(TOWARDS_SUN, 15);
    slab.castShadow = true;
    slab.lookAt(CENTRE);
    slab.rotateX(Math.PI / 2);
    stage.scene.add(slab);
    stage.reach(20);
    await stage.settle();
    await stage.platform.rays.whenBuilt();
    await stage.settle();
    await record('shaded by a slab the map sees');
    stage.reach(20, SUN_DISTANCE - 10);
    await stage.settle();
    await record('shaded by a slab nearer the sun than the map starts');
    stage.scene.remove(slab);
    stage.reach(20);
    await stage.settle();

    // ---- A moving sun ----
    for (const matricesFirst of [false, true]) {
        for (const step of [0.1, 0.25, 1, 10]) {
            stage.aim(TOWARDS_SUN);
            await stage.settle();
            for (let count = 1; count <= 3; count++) {
                await stage.renderOnly();
                stage.aim(turned(step * count));
                // A host that updates its own matrices each frame shows GI the new sun before three has drawn its map.
                if (matricesFirst) stage.scene.updateMatrixWorld();
                stage.updateOnly();
            }
            await record(`sun turning ${step} degrees a frame${matricesFirst ? ', matrices updated before GI' : ''}`);
        }
    }
    // A shadow map drawn once, as a still scene's often is, and then the sun moves.
    stage.aim(TOWARDS_SUN);
    await stage.settle();
    stage.sun.shadow.autoUpdate = false;
    stage.aim(turned(10));
    await stage.settle();
    await record('sun turned 10 degrees after a map drawn once');
    stage.sun.shadow.autoUpdate = true;
    stage.aim(TOWARDS_SUN);
    await stage.settle();

    // ---- A sun with a size ----
    for (const degrees of [0.27, 2, 5]) {
        stage.soften((degrees * Math.PI) / 180);
        stage.updateOnly();
        await record(`soft sun, ${degrees} degrees radius`);
    }
    await stage.dispose();

    // ---- Reversed depth ----
    const reversed = new WebGPURenderer({ device, antialias: false, reversedDepthBuffer: true } as ConstructorParameters<typeof WebGPURenderer>[0]);
    await reversed.init();
    reversed.setSize(256, 256, false);
    for (const window of [true, false]) {
        const reversedStage = await Stage.create(device, reversed, 0.3, window);
        reversedStage.reach(20);
        await reversedStage.settle();
        const reading = await reversedStage.measure();
        if (window) full = reading.blend.traced.sum;
        keep(`reversed depth, ${window ? 'open' : 'closed'} room, 20 m reach`, [reading]);
        await reversedStage.dispose();
    }

    // ---- What must hold (the rest is recorded) ----
    const wrong = (edges: Edges, name: string): number => results[edges][name].wronglyLit + results[edges][name].wronglyDark;
    for (const name of Object.keys(results.trace).filter((candidate) => / texel [125] cm$/.test(candidate) || candidate.startsWith('reversed'))) {
        assert(wrong('trace', name) <= 0.1, `${name}: ${wrong('trace', name)}% of the sunlight is wrong with traced edges`);
    }
    // A sun that has left its map behind must be traced, not read from the old map.
    for (const name of ['sun turning 10 degrees a frame, matrices updated before GI', 'sun turned 10 degrees after a map drawn once']) {
        for (const edges of EDGES) assert(wrong(edges, name) === 0, `${name}: the old sun's map was read (${wrong(edges, name)}% wrong)`);
    }
});
