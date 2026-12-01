/**
 * pmndrs/gi#100 (sibling migration step F): the oracle audit of three's
 * `velocity` as gi's three adapter hands it to techniques, on a real GPU.
 *
 * `FrameScreen.velocity` promises `@pmndrs/motion-vectors`' contract (NDC,
 * current − previous, y up, jitter-free, zero on a first frame;
 * packages/core/src/platform/contract/frame.ts). The three adapter's
 * `screenInputs` gives three's own `velocity` node for it. This page checks
 * that promise the way the package checks producers: its `MotionOracle`
 * renders the exact contract value for the same rasterized point as one more
 * MRT output of the same scene pass, and `MotionAnalyzer.encodeCompare`
 * scores the velocity the technique received against it, per pixel and per
 * object, in render pixels of endpoint error (the package's CONTRACT.md,
 * "Conformance").
 *
 * Two-room (procedural, no download) at 1280 × 720, with two boxes the oracle
 * instruments: box 1 slides and turns; box 2 sits off-centre in a group that
 * turns and scales, so its motion comes through a parent. Segments: still,
 * the camera moving past still objects, the objects moving under a still
 * camera, and both.
 *
 * **Gate** (the package's bar for camera and rigid motion, `EXACT_PIXELS` in
 * its scripts/measure-motion.mjs): three's mean endpoint error against the
 * oracle is at most 0.01 render pixels for every object (0: everything not
 * instrumented, assumed static) in every segment, weighted by pixels over the
 * segment's frames. Also: each object covers pixels in each segment, and in a
 * segment that moves something the oracle says it moved (at least half a
 * pixel a frame on average), so the bar is not met by nothing moving.
 *
 * **Reported, not gated:** the share of pixels over 0.25 px and over 1 px;
 * zero motion's error (how much each object moved); and camera motion from
 * depth (`MotionFromDepth` on the pass's own depth, the no-velocity fallback
 * of step F) against the same oracle: exact for static geometry by the
 * package's design, and blind to object motion. The `.z` flag and `.w`
 * previous-depth bars do not apply: three's `velocity` writes neither (the
 * adapter puts 0 in `.z`). Not covered: jitter (gi's adapter draws no jitter
 * of its own), deformation (skinning, morphs, `positionNode`: three's
 * `velocity` is known to miss them, the package's audit lists by how much)
 * and several renders a frame.
 *
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --gpu nvidia --filter three-velocity-oracle`
 */

import { BoxGeometry, Group, Mesh, MeshStandardNodeMaterial, RenderPipeline, Vector3, type Node, type WebGPURenderer } from 'three/webgpu';
import { mrt, output, pass } from 'three/tsl';
import { getGPUTexture, MotionOracle, ORACLE_OUTPUT } from '@pmndrs/motion-vectors/three';
import { COMPARE_OBJECTS, MotionAnalyzer, type CompareObjectStats } from '@pmndrs/motion-vectors/webgpu';
import type { GITechnique, TechniqueContext, TechniqueScreenFrame } from '../../../../packages/core/src/platform/contract/technique.ts';
import { depthMotionCameraMatrices } from '../../../../packages/cache/src/depth-motion.ts';
import { screenInputs } from '../../../../packages/three/src/screen-inputs.ts';
import { runThreePage, type ThreePageContext } from '../three-shared/harness.ts';
import { advanceThreeFrame, loadCompositeScene, type CompositeScene } from '../three-composite-shared/composite-check.ts';

const SIZE = { width: 1280, height: 720 } as const;
/** The package's bar for a source that is exact on camera and rigid motion, in render pixels (CONTRACT.md, "Conformance"). */
const EXACT_PIXELS = 0.01;
/** A segment that moves an object must move it at least this much a frame on average (oracle motion, render pixels). */
const MOVING_PIXELS = 0.5;
/** Frames drawn before the audit, while three compiles its pipelines (objects are skipped until theirs is ready). */
const COMPILE_FRAMES = 8;
const FPS = 60;
/** Animation seconds per frame, times 1 / FPS: fast enough for a few pixels of motion a frame. */
const SPEED = 3;

/** Candidates of the comparison, in `encodeCompare`'s order after zero motion. */
const CANDIDATES = ['zero', 'three velocity (FrameScreen.velocity)', 'camera motion from depth'] as const;
const OBJECTS = ['static (not instrumented)', 'box 1 (slides and turns)', 'box 2 (in a turning, scaling group)'] as const;

interface Segment {
    readonly name: string;
    readonly frames: number;
    readonly cameraMoves: boolean;
    readonly objectsMove: boolean;
}
const SEGMENTS: readonly Segment[] = [
    { name: 'still', frames: 20, cameraMoves: false, objectsMove: false },
    { name: 'camera', frames: 60, cameraMoves: true, objectsMove: false },
    { name: 'objects', frames: 60, cameraMoves: false, objectsMove: true },
    { name: 'both', frames: 60, cameraMoves: true, objectsMove: true },
];

/**
 * A screen technique that asks for velocity and, inside its own `encodeScreen` (where a
 * technique reads `FrameScreen`), scores what it received against the oracle.
 */
class OracleAudit implements GITechnique {
    readonly id = 'velocity-oracle-audit';
    readonly requirements = { queries: [], screen: { velocity: true } } satisfies GITechnique['requirements'];
    readonly settings = {};
    readonly debugViews = [];
    readonly counters: Record<string, number> = {};
    readonly memoryBytes = 0;
    readonly msPerUnit = undefined;
    /** The oracle's target this frame (the scene pass draws it before the screen stage). */
    oracleTexture: (() => GPUTexture) | null = null;
    /** Compare this frame (the camera motion from depth runs every frame, for its history). */
    compare = false;
    stages = 0;
    velocityFormat = '';
    depthFormat = '';

    private device: GPUDevice | null = null;
    private analyzerInstance: MotionAnalyzer | null = null;
    private size: [number, number] = [0, 0];

    get shading(): never {
        throw new Error('the oracle audit has no shading module');
    }

    get analyzer(): MotionAnalyzer {
        if (!this.analyzerInstance) throw new Error('the oracle audit is not prepared');
        return this.analyzerInstance;
    }

    attach(context: TechniqueContext): void {
        this.device = context.device;
    }

    async prepare(): Promise<void> {
        this.analyzerInstance = new MotionAnalyzer(this.device!);
        await this.analyzerInstance.init();
    }

    encode(): number {
        return 0;
    }

    encodeScreen(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame): void {
        this.stages++;
        const screen = frame.screen;
        if (!screen.velocity) throw new Error('the screen has no velocity');
        this.velocityFormat = screen.velocity.format;
        this.depthFormat = screen.depth.format;
        const analyzer = this.analyzer;
        if (this.size[0] !== screen.width || this.size[1] !== screen.height) {
            analyzer.configure(screen.width, screen.height);
            this.size = [screen.width, screen.height];
        }
        analyzer.beginFrame(encoder);
        analyzer.encodeCameraMotion(encoder, screen.depth, depthMotionCameraMatrices(frame.camera, screen.reversedDepth === true));
        if (this.compare && this.oracleTexture) analyzer.encodeCompare(encoder, this.oracleTexture(), [screen.velocity, analyzer.cameraMotion.gpu]);
        analyzer.endFrame();
    }

    resetHistory(): void {
        this.analyzerInstance?.reset();
    }

    dispose(): void {
        this.analyzerInstance?.dispose();
        this.analyzerInstance = null;
    }
}

/** One candidate's numbers for one object over a segment, weighted by the object's valid pixels per frame. */
interface CandidateSummary {
    meanError: number;
    over025: number;
    over1: number;
}
interface ObjectSummary {
    /** Valid oracle pixels per frame, on average. */
    validPixels: number;
    /** Covered pixels with no previous position, over the segment. */
    noPrevious: number;
    /** The oracle's mean motion, render pixels a frame. */
    meanMotion: number;
    candidates: Record<string, CandidateSummary>;
}

function summarize(frames: readonly (CompareObjectStats[] | null)[]): Record<string, ObjectSummary | null> {
    const result: Record<string, ObjectSummary | null> = {};
    OBJECTS.forEach((name, id) => {
        const rows = frames.map((frame) => frame?.[id]).filter((row): row is CompareObjectStats => row !== undefined);
        const valid = rows.reduce((sum, row) => sum + row.valid, 0);
        if (valid === 0) {
            result[name] = null;
            return;
        }
        const weighted = (pick: (row: CompareObjectStats) => number): number => rows.reduce((sum, row) => sum + pick(row) * row.valid, 0) / valid;
        const candidates: Record<string, CandidateSummary> = {};
        CANDIDATES.forEach((candidate, index) => {
            candidates[candidate] = {
                meanError: Number(weighted((row) => row.candidates[index].meanError).toPrecision(4)),
                over025: Number(weighted((row) => row.candidates[index].over025).toPrecision(4)),
                over1: Number(weighted((row) => row.candidates[index].over1).toPrecision(4)),
            };
        });
        result[name] = {
            validPixels: Math.round(valid / frames.length),
            noPrevious: rows.reduce((sum, row) => sum + row.noPrevious, 0),
            meanMotion: Number(weighted((row) => row.meanMotion).toPrecision(4)),
            candidates,
        };
    });
    return result;
}

interface Rig {
    readonly scene: CompositeScene;
    readonly audit: OracleAudit;
    readonly oracle: MotionOracle;
    readonly pipeline: RenderPipeline;
    readonly box1: Mesh;
    readonly turning: Group;
}

/** The scene's state at animation time `t` (seconds). Camera and objects advance only in the segments that move them. */
function pose(rig: Rig, cameraTime: number, objectTime: number, cameraStart: { position: Vector3; target: Vector3 }): void {
    const camera = rig.scene.camera;
    // A sideways dolly with a turning look: a few pixels a frame of camera motion. The bookmark stands
    // 0.4 m from room A's west wall (x = 0) and its south wall (z = 4): the offsets stay inside the room.
    camera.position.set(
        cameraStart.position.x + 0.3 + 0.3 * Math.sin(cameraTime * 0.9),
        cameraStart.position.y + 0.15 * Math.sin(cameraTime * 1.7),
        cameraStart.position.z - 0.3 - 0.3 * Math.sin(cameraTime * 0.6),
    );
    camera.lookAt(cameraStart.target.x + 0.5 * Math.sin(cameraTime * 1.1), cameraStart.target.y, cameraStart.target.z + 0.3 * Math.cos(cameraTime * 0.8));
    camera.updateMatrixWorld(true);
    rig.box1.position.set(2.4 + 0.5 * Math.sin(objectTime * 1.3), 0.6 + 0.1 * Math.sin(objectTime * 2.1), 1.8 + 0.3 * Math.cos(objectTime * 0.9));
    rig.box1.rotation.set(0.3 * objectTime, 0.8 * objectTime, 0);
    rig.turning.rotation.y = 0.9 * objectTime;
    rig.turning.scale.setScalar(1 + 0.2 * Math.sin(objectTime * 1.5));
    rig.scene.scene.updateMatrixWorld(true);
}

/** One frame the way an app draws it, with the oracle's history rolled first (its `beginFrame`, after the matrices). */
function drawFrame(renderer: WebGPURenderer, rig: Rig, time: number): void {
    const camera = rig.scene.camera;
    // No jitter on this page: the projection three draws with is the unjittered one.
    rig.oracle.beginFrame(camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse), time, camera.matrixWorldInverse);
    rig.scene.threeGI.update(camera, 1 / FPS);
    advanceThreeFrame(renderer);
    rig.pipeline.render();
}

async function audit(context: ThreePageContext): Promise<void> {
    const { renderer, device, data, log } = context;
    const technique = new OracleAudit();
    const scene = await loadCompositeScene(device, 'two-room', { ...SIZE, giFrames: 2, probesPerFrame: 256, log, techniques: [technique] });
    const oracle = new MotionOracle();

    // The instrumented boxes: each its own node material (the oracle sets its mrtNode), kept out of GI.
    const box1 = new Mesh(new BoxGeometry(0.5, 0.5, 0.5), new MeshStandardNodeMaterial({ color: 0xd0a060 }));
    const turning = new Group();
    turning.position.set(1.8, 0.9, 1.0);
    const box2 = new Mesh(new BoxGeometry(0.35, 0.6, 0.35), new MeshStandardNodeMaterial({ color: 0x60a0d0 }));
    box2.position.set(0.55, 0, 0);
    turning.add(box2);
    for (const mesh of [box1, box2]) mesh.userData.giContributes = false;
    scene.scene.add(box1, turning);
    oracle.instrument(box1, 1);
    oracle.instrument(box2, 2);

    const scenePass = pass(scene.scene, scene.camera);
    const screen = screenInputs(scenePass, scene.threeGI);
    if (!screen.channels.velocity) throw new Error('the pass does not render velocity, which the audit technique asked for');
    scenePass.setMRT(mrt({ output, ...screen.outputs, [ORACLE_OUTPUT]: oracle.staticNode }));
    // An MRT output is drawn only once its texture exists (NOTES); half float, as the package's lab has it.
    const oracleTarget = scenePass.getTexture(ORACLE_OUTPUT);
    technique.oracleTexture = () => getGPUTexture(renderer, oracleTarget);
    const pipeline = new RenderPipeline(renderer, screen.encodeBefore(scenePass.getTextureNode('output') as unknown as Node));
    const rig: Rig = { scene, audit: technique, oracle, pipeline, box1, turning };

    const cameraStart = { position: scene.camera.position.clone(), target: new Vector3(...scene.manifest.cameras[0].target) };
    let frame = 0;
    let cameraTime = 0;
    let objectTime = 0;
    pose(rig, cameraTime, objectTime, cameraStart);
    for (let index = 0; index < COMPILE_FRAMES; index++) {
        drawFrame(renderer, rig, frame++ / FPS);
        await device.queue.onSubmittedWorkDone();
    }

    const failures: string[] = [];
    const segments: Record<string, unknown> = {};
    for (const segment of SEGMENTS) {
        const frames: (CompareObjectStats[] | null)[] = [];
        for (let index = 0; index < segment.frames; index++) {
            if (segment.cameraMoves) cameraTime += SPEED / FPS;
            if (segment.objectsMove) objectTime += SPEED / FPS;
            pose(rig, cameraTime, objectTime, cameraStart);
            technique.compare = true;
            const stagesBefore = technique.stages;
            drawFrame(renderer, rig, frame++ / FPS);
            technique.compare = false;
            if (technique.stages !== stagesBefore + 1) throw new Error(`a frame ran ${technique.stages - stagesBefore} screen stages, expected 1`);
            frames.push((await technique.analyzer.readStats()).compare);
        }
        const summary = summarize(frames);
        segments[segment.name] = summary;
        for (const [id, name] of OBJECTS.entries()) {
            const object = summary[name];
            if (!object) {
                failures.push(`${segment.name}: ${name} covers no pixel with a previous position`);
                continue;
            }
            const three = object.candidates[CANDIDATES[1]];
            if (!(three.meanError <= EXACT_PIXELS)) failures.push(`${segment.name}: three's velocity is off the oracle by ${three.meanError} px on ${name} (bar ${EXACT_PIXELS} px; ${(100 * three.over1).toFixed(2)}% of its pixels over 1 px)`);
            const moves = segment.cameraMoves || (segment.objectsMove && id > 0);
            if (moves && !(object.meanMotion >= MOVING_PIXELS)) failures.push(`${segment.name}: ${name} moved ${object.meanMotion} px a frame by the oracle, expected at least ${MOVING_PIXELS}: the segment checks nothing`);
            log(
                `${segment.name.padEnd(8)} ${name.padEnd(38)} ${String(object.validPixels).padStart(7)} px  moved ${object.meanMotion.toFixed(3).padStart(7)} px  three ${three.meanError.toFixed(5)} px (>0.25 px ${(100 * three.over025).toFixed(2)}%, >1 px ${(100 * three.over1).toFixed(2)}%)  from depth ${object.candidates[CANDIDATES[2]].meanError.toFixed(5)} px`,
            );
        }
        data.segments = segments;
    }
    data.formats = { velocity: technique.velocityFormat, depth: technique.depthFormat, oracle: technique.oracleTexture().format };
    data.bar = { exactPixels: EXACT_PIXELS, movingPixels: MOVING_PIXELS, objects: COMPARE_OBJECTS };
    data.failures = failures;
    pipeline.dispose();
    if (failures.length > 0) throw new Error(failures.join(' | '));
}

await runThreePage(audit, SIZE);
