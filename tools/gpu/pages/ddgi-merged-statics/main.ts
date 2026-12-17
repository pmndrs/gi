/**
 * DDGI with merged static trees gives the same picture as with instanced
 * trees (pmndrs/gi#244, follow-up of #53). #236 checked the `mergedStatics`
 * trace lever on the platform's own kernels (`trace-oracle`, `tlas-oracle`,
 * `trace-materials`: the same hits, cutouts and single-sided faces
 * included), and `trace-merged-statics-cost` timed DDGI's passes with it.
 * Nothing yet checked what DDGI makes of those hits: its probe trace
 * (`ddgi/trace`, closest hit) and hit shading (`ddgi/gi-direct`, shadow
 * rays) through merged groups, and the field it builds, before and after a
 * static object leaves its group.
 *
 * Per scene (default Sponza and Bistro interior, loaded as the viewer loads
 * them and handed to the three adapter), the scene's single-use meshes are
 * marked `giStatic` (both modes; three-shared/single-use-statics.ts), then
 * for each mode, instanced (lever off) and merged (lever on), on its own
 * platform, one after the other on the same loaded scene:
 *
 * 1. The handover, until nothing builds (merged: the groups placed).
 * 2. Paused frames until the platform's frame number is START_FRAME. DDGI
 *    turns its rays by a rotation picked from the frame number
 *    (packages/ddgi/src/ray-rotation.ts), so both modes trace the same ray
 *    directions from the same frames, and any difference between them is
 *    the trees' (not a different random draw). A merged handover can take
 *    more updates than an instanced one; the padding hides that.
 * 3. CONVERGE_FRAMES frames of UNITS probes (about 40 whole passes on
 *    either scene), each at a fixed 1/60 s, then the engine-free test view
 *    (ddgi-shared/harness.ts `TestView`) at each camera bookmark: the
 *    indirect image (albedo / π × the field), the full image (direct light
 *    by `giDirectIrradiance`'s shadow rays, plus the field), and the world
 *    position each pixel's primary ray hit. Rendered twice, a paused frame
 *    apart (two draws: see "Stochastic surfaces" below).
 * 4. A static object moves (the 90th-percentile-sized shown single-use
 *    mesh, up by MOVE_DISTANCE in world space): with the lever on it leaves its group, and
 *    the group's tree is rebuilt without it. AFTER_MOVE_FRAMES more frames,
 *    then the test view again. Merged, the page requires the object to have
 *    left and nothing to be building by then.
 *
 * The merged mode's first draw is compared with the instanced mode's (compare.ts):
 * - the share of pixels whose primary ray hit somewhere else (MOVED_HIT_DISTANCE),
 *   which is the trees' own agreement as the test view sees it;
 * - per image, the means (MEAN_TOLERANCE) and the share of pixels off by more
 *   than PIXEL_TOLERANCE.
 *
 * **Stochastic surfaces.** A transparent material (Sponza's curtains, Bistro's
 * glass) is traced with stochastic alpha: a ray passes or stops by a hash of
 * the frame, the instance, the triangle and the barycentrics
 * (`giMaterialStochasticValue`, packages/core/src/platform/trace/material-test-wgsl.ts).
 * Merged, a mesh's triangles belong to its group's instance and are
 * renumbered, so every such pixel is a fresh draw from the same odds, not the
 * same draw. The first Mac run (2026-12-17) failed on exactly that: up to
 * 9% of Sponza's upper-gallery pixels hit the wall a few centimetres behind
 * a curtain in one mode and the curtain in the other, the same share as the
 * instanced mode against itself one frame later. So the per-pixel shares are
 * judged against the instanced mode's own draw-to-draw change (its first
 * draw against its second, a frame apart): merged may differ from instanced
 * at most NOISE_FACTOR times as often as instanced differs from itself, plus
 * HIT_SLACK for grazing edges (IMAGE_SLACK for the images, whose fields also
 * differ by the probe rays' own draws). A mesh missing from a group, in the wrong
 * place or with the wrong material shows up as an excess over that, and in
 * the means.
 *
 * Environment: `VITE_DDGI_MERGED_SCENES` (default `sponza,bistro-interior`;
 * `bistro-exterior` adds a scene with repeated meshes, which stay instanced).
 *
 * Manual (needs the scene downloads). Not a timing page; no bench lock needed
 * for its numbers, but it loads the GPU for a minute or two:
 *   pnpm test:gpu --filter ddgi-merged-statics --json <file>
 */

import { PerspectiveCamera, Vector3, type Mesh } from 'three/webgpu';
import { loadScene, type LoadedScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import type { FrameBudget } from '../../../../packages/core/src/platform/contract/frame.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { MergedStaticCounts } from '../../../../packages/core/src/platform/trace/ray-queries.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { ThreeGI } from '../../../../packages/three/src/three-gi.ts';
import type { CameraBookmark, SceneManifest } from '../../../../scenes/src/manifest.ts';
import { assert } from '../../client.ts';
import { TestView, type TestViewImages } from '../ddgi-shared/harness.ts';
import { environmentFor, yieldToCallbacks } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { markSingleUseStatics, pickBySize, triangleCount } from '../three-shared/single-use-statics.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';
import { compareImages, movedHitShare, type ImageComparison } from './compare.ts';

const env = import.meta.env as Record<string, unknown>;
const SCENES = (typeof env.VITE_DDGI_MERGED_SCENES === 'string' && env.VITE_DDGI_MERGED_SCENES.trim() !== '' ? env.VITE_DDGI_MERGED_SCENES : 'sponza,bistro-interior')
    .split(',')
    .map((name) => name.trim())
    .filter((name) => name !== '');

type Mode = 'instanced' | 'merged';
const MODES: readonly Mode[] = ['instanced', 'merged'];

/** Probes a frame: DDGI's default `maxProbesPerFrame`, so every frame is one full batch. */
const UNITS = 4096;
/** About 40 whole passes over Sponza's or Bistro interior's ~19,000 probes: well into the hysteresis's settled range. */
const CONVERGE_FRAMES = 200;
/** About 20 whole passes after the move: the moved object is in the field, and the move's one stale frame (merged) has faded. */
const AFTER_MOVE_FRAMES = 100;
/** Frames recorded before waiting for the GPU, as `volume.start` does. */
const FRAMES_IN_FLIGHT = 4;
/** A 60 Hz host's frame: adaptive hysteresis reads the time between a probe's updates from it. */
const FRAME_SECONDS = 1 / 60;
/** The frame number both modes start their DDGI frames from (see the file comment, step 2). */
const START_FRAME = 64;
const MAX_HANDOVER_UPDATES = 400;
/** How far the moved object goes up, in metres: enough to change what probes near it see. */
const MOVE_DISTANCE = 0.25;
/** Which shown single-use mesh moves, by its place in the size-sorted list. */
const MOVE_SHARE = 0.9;
const VIEW_WIDTH = 320;
const VIEW_HEIGHT = 180;

/** Two hits further apart than this (metres) are on different surfaces, not the same surface in another float space. */
const MOVED_HIT_DISTANCE = 0.001;
/** The merged image's mean within this of the instanced one's. */
const MEAN_TOLERANCE = 0.01;
/** A pixel counts as differing when its rgb sum is off by more than this share of the instanced one's. */
const PIXEL_TOLERANCE = 0.05;
/** Below this rgb sum, a pixel's difference is measured against this instead (deep shadow, black). */
const PIXEL_FLOOR = 0.01;
/**
 * Per-pixel shares (hits elsewhere, pixels differing) may be at most this many times the instanced
 * mode's own draw-to-draw share, plus a slack (see "Stochastic surfaces" in the file comment). On the
 * M5 Pro (2026-12-17) merged against instanced came to 0.96-1.08 times the instanced draw-to-draw
 * share for hits, on every view of Sponza and Bistro interior. 1.2 leaves room for that spread, and
 * on Sponza's upper gallery (9.3% draw to draw) still fails a missing or misplaced mesh covering 2% of the view.
 */
const NOISE_FACTOR = 1.2;
/** On top of that, for hits: grazing edges and silhouettes, as a share of the view's pixels. Measured excess: at most 0.03%. */
const HIT_SLACK = 0.002;
/**
 * On top of that, for the images: the field's own stochastic difference. DDGI's probe rays meet the
 * transparent surfaces as fresh draws too, so the two modes' fields differ a little, which two draws of
 * one field can't show. Measured excess over the draw-to-draw share: at most 0.53% of the pixels
 * (Bistro interior's indirect image, both views), with the image means within 0.41%.
 */
const IMAGE_SLACK = 0.01;

const round = (value: number, digits = 5) => Number(value.toFixed(digits));

// ---------------------------------------------------------------------------
// One mode: a platform, the scene handed over, DDGI's frames, the test view
// ---------------------------------------------------------------------------

interface Session {
    readonly platform: GIPlatformImpl;
    readonly ddgi: DDGITechnique;
    readonly threeGI: ThreeGI;
    frame(budget: FrameBudget): void;
    dispose(): void;
}

async function openSession(device: GPUDevice, manifest: SceneManifest, loaded: LoadedScene, camera: PerspectiveCamera, mode: Mode): Promise<{ session: Session; handoverUpdates: number }> {
    const platform = new GIPlatformImpl(device, { label: `ddgi-merged-statics ${manifest.id} ${mode}`, gpuTiming: false, traceLevers: { mergedStatics: mode === 'merged' } });
    const volume = manifest.volume;
    const ddgi = platform.addTechnique(new DDGITechnique({ volume: { center: volume.center, size: volume.size, spacing: volume.probeSpacing }, warmUpPasses: 0 }));
    platform.setOutput(ddgi);
    await platform.prepare();
    const threeGI = new ThreeGI(platform, loaded.scene, { budget: { paused: true }, environment: environmentFor(manifest), warn: () => {} });
    let handoverUpdates = 0;
    const pausedUpdate = () => {
        threeGI.update(camera, 0);
        handoverUpdates++;
    };
    pausedUpdate();
    await device.queue.onSubmittedWorkDone();
    while (platform.rays.building) {
        assert(handoverUpdates < MAX_HANDOVER_UPDATES, `${manifest.id} ${mode}: still building after ${handoverUpdates} updates`);
        await platform.rays.whenBuilt();
        pausedUpdate();
        await device.queue.onSubmittedWorkDone();
    }
    const session: Session = {
        platform,
        ddgi,
        threeGI,
        frame(budget) {
            threeGI.budget = budget;
            threeGI.update(camera, budget.paused === true ? 0 : FRAME_SECONDS);
        },
        dispose() {
            threeGI.dispose();
            platform.dispose();
        },
    };
    return { session, handoverUpdates };
}

/** Paused frames until the platform's frame number is `target`, so both modes' DDGI frames draw the same ray rotations. */
async function padToFrame(session: Session, device: GPUDevice, target: number, label: string): Promise<void> {
    let frame = session.platform.stats.frame;
    assert(frame <= target, `${label}: already at frame ${frame} after the handover, past START_FRAME ${target}`);
    while (frame < target) {
        session.frame({ paused: true });
        const next = session.platform.stats.frame;
        assert(next > frame, `${label}: a paused update did not advance the platform's frame (${frame})`);
        frame = next;
    }
    assert(frame === target, `${label}: padded to frame ${frame}, not ${target}`);
    await device.queue.onSubmittedWorkDone();
}

async function runFrames(session: Session, device: GPUDevice, count: number): Promise<void> {
    for (let index = 0; index < count; index++) {
        session.frame({ units: UNITS });
        if (index % FRAMES_IN_FLIGHT === FRAMES_IN_FLIGHT - 1) {
            await device.queue.onSubmittedWorkDone();
            await yieldToCallbacks();
        }
    }
    await device.queue.onSubmittedWorkDone();
    await yieldToCallbacks();
}

/** One render of every camera, at the platform's current frame (which the stochastic surfaces' hash reads). */
async function renderViews(session: Session, view: TestView, cameras: readonly CameraBookmark[]): Promise<TestViewImages[]> {
    const field = session.ddgi.field;
    assert(field, 'DDGI has no field');
    const images: TestViewImages[] = [];
    for (const camera of cameras) images.push(await view.render(field, camera, VIEW_WIDTH, VIEW_HEIGHT));
    return images;
}

/** Two draws of every camera: now, and after one paused frame (no probe updates, the field unchanged). Both modes do the same, so their frame numbers stay level. */
interface TwoDraws {
    readonly first: TestViewImages[];
    readonly second: TestViewImages[];
}

async function renderTwice(session: Session, device: GPUDevice, view: TestView, cameras: readonly CameraBookmark[]): Promise<TwoDraws> {
    const first = await renderViews(session, view, cameras);
    session.frame({ paused: true });
    await device.queue.onSubmittedWorkDone();
    const second = await renderViews(session, view, cameras);
    return { first, second };
}

interface ModeResult {
    readonly mode: Mode;
    readonly handoverUpdates: number;
    readonly merged: MergedStaticCounts;
    readonly directLight: string | undefined;
    readonly probes: number;
    /** Merged: the move's group switch had happened by the after-move render. */
    readonly leftItsGroup: boolean;
    readonly mergedAfterMove: MergedStaticCounts;
    readonly counters: Readonly<Record<string, number>>;
    readonly before: TwoDraws;
    readonly after: TwoDraws;
}

/**
 * Where `mesh` goes for the move: MOVE_DISTANCE up in world space, as a position in its parent's space
 * (a glTF node's parents can scale it, so a local nudge could be a millimetre or ten metres).
 */
function movedPosition(mesh: Mesh): Vector3 {
    const target = mesh.getWorldPosition(new Vector3());
    target.y += MOVE_DISTANCE;
    return mesh.parent ? mesh.parent.worldToLocal(target) : target;
}

async function runMode(device: GPUDevice, manifest: SceneManifest, loaded: LoadedScene, camera: PerspectiveCamera, moved: Mesh, mode: Mode, log: (line: string) => void): Promise<ModeResult> {
    const startPosition = moved.position.clone();
    const label = `${manifest.id} ${mode}`;
    const { session, handoverUpdates } = await openSession(device, manifest, loaded, camera, mode);
    try {
        const merged = session.platform.rays.mergedStaticCounts;
        if (mode === 'merged') assert(merged.groups > 0, `${label}: the mergedStatics lever is on, but nothing merged`);
        const view = await TestView.create(device, session.platform);
        await padToFrame(session, device, START_FRAME, label);
        await runFrames(session, device, CONVERGE_FRAMES);
        const before = await renderTwice(session, device, view, manifest.cameras);

        const unmergedBefore = session.platform.rays.mergedStaticCounts.unmerged;
        moved.position.copy(movedPosition(moved));
        moved.updateMatrixWorld(true);
        await runFrames(session, device, AFTER_MOVE_FRAMES);
        const mergedAfterMove = session.platform.rays.mergedStaticCounts;
        const leftItsGroup = mergedAfterMove.unmerged > unmergedBefore;
        assert(!session.platform.rays.building, `${label}: still building ${AFTER_MOVE_FRAMES} frames after the move`);
        if (mode === 'merged') assert(leftItsGroup, `${label}: the moved object never left its group in ${AFTER_MOVE_FRAMES} frames`);
        const after = await renderTwice(session, device, view, manifest.cameras);

        const result: ModeResult = {
            mode,
            handoverUpdates,
            merged,
            directLight: session.ddgi.directLight,
            probes: session.ddgi.field?.grid.probeCount ?? 0,
            leftItsGroup,
            mergedAfterMove,
            counters: { ...session.ddgi.counters },
            before,
            after,
        };
        log(
            `${label}: ${handoverUpdates} handover updates; merged ${merged.instances} instances into ${merged.groups} group(s); ` +
                `${result.probes} probes, direct light ${result.directLight ?? '?'}; after the move: ${mergedAfterMove.unmerged} left, ${mergedAfterMove.regroups} regroups`,
        );
        return result;
    } finally {
        session.dispose();
        moved.position.copy(startPosition);
        moved.updateMatrixWorld(true);
    }
}

// ---------------------------------------------------------------------------
// Comparing the two modes
// ---------------------------------------------------------------------------

interface ViewComparison {
    readonly camera: string;
    /** Instanced first draw against merged first draw. */
    readonly movedHitShare: number;
    readonly indirect: ImageComparison;
    readonly full: ImageComparison;
    /** The same shares for the instanced mode against itself one frame later, and the merged mode likewise. */
    readonly noise: {
        readonly instanced: { readonly movedHitShare: number; readonly indirectDiffering: number; readonly fullDiffering: number };
        readonly merged: { readonly movedHitShare: number; readonly indirectDiffering: number; readonly fullDiffering: number };
    };
}

function rounded(comparison: ImageComparison): ImageComparison {
    return {
        meanReference: round(comparison.meanReference, 6),
        meanCompared: round(comparison.meanCompared, 6),
        meanRelative: round(comparison.meanRelative, 6),
        differingShare: round(comparison.differingShare, 6),
        worstRelative: round(comparison.worstRelative, 4),
        pixels: comparison.pixels,
    };
}

function drawToDraw(draws: TwoDraws, index: number) {
    const [first, second] = [draws.first[index], draws.second[index]];
    return {
        movedHitShare: round(movedHitShare(first.position, second.position, MOVED_HIT_DISTANCE), 6),
        indirectDiffering: round(compareImages(first.indirect, second.indirect, PIXEL_TOLERANCE, PIXEL_FLOOR).differingShare, 6),
        fullDiffering: round(compareImages(first.full, second.full, PIXEL_TOLERANCE, PIXEL_FLOOR).differingShare, 6),
    };
}

function compareViews(cameras: readonly CameraBookmark[], instanced: TwoDraws, merged: TwoDraws): ViewComparison[] {
    return cameras.map((camera, index) => ({
        camera: camera.name,
        movedHitShare: round(movedHitShare(instanced.first[index].position, merged.first[index].position, MOVED_HIT_DISTANCE), 6),
        indirect: rounded(compareImages(instanced.first[index].indirect, merged.first[index].indirect, PIXEL_TOLERANCE, PIXEL_FLOOR)),
        full: rounded(compareImages(instanced.first[index].full, merged.first[index].full, PIXEL_TOLERANCE, PIXEL_FLOOR)),
        noise: { instanced: drawToDraw(instanced, index), merged: drawToDraw(merged, index) },
    }));
}

/** The most a per-pixel share may be, given the instanced mode's own draw-to-draw share. */
const allowedShare = (noise: number, slack: number) => NOISE_FACTOR * noise + slack;
const percent = (share: number, digits = 2) => `${(share * 100).toFixed(digits)}%`;

/** What fails the gates, in words; empty when the two modes agree. */
function failures(scene: string, stage: string, views: readonly ViewComparison[]): string[] {
    const found: string[] = [];
    for (const view of views) {
        const at = `${scene} ${stage}, camera ${view.camera}`;
        const noise = view.noise.instanced;
        if (view.movedHitShare > allowedShare(noise.movedHitShare, HIT_SLACK)) {
            found.push(`${at}: ${percent(view.movedHitShare, 3)} of primary rays hit elsewhere merged (instanced against itself a frame later: ${percent(noise.movedHitShare, 3)}; at most ${percent(allowedShare(noise.movedHitShare, HIT_SLACK), 3)})`);
        }
        for (const [name, image, imageNoise] of [['indirect', view.indirect, noise.indirectDiffering], ['full', view.full, noise.fullDiffering]] as const) {
            if (image.meanRelative > MEAN_TOLERANCE) found.push(`${at}: the ${name} image's mean is ${percent(image.meanRelative)} off merged (at most ${percent(MEAN_TOLERANCE)})`);
            if (image.differingShare > allowedShare(imageNoise, IMAGE_SLACK)) {
                found.push(`${at}: ${percent(image.differingShare)} of the ${name} image's pixels differ by over ${percent(PIXEL_TOLERANCE, 0)} merged (instanced against itself: ${percent(imageNoise)}; at most ${percent(allowedShare(imageNoise, IMAGE_SLACK))})`);
            }
        }
    }
    return found;
}

function summarize(views: readonly ViewComparison[]): string {
    return views
        .map(
            (view) =>
                `${view.camera}: hits elsewhere ${percent(view.movedHitShare, 3)} (instanced draw to draw ${percent(view.noise.instanced.movedHitShare, 3)}, merged ${percent(view.noise.merged.movedHitShare, 3)}), ` +
                `indirect mean ${percent(view.indirect.meanRelative, 3)} / ${percent(view.indirect.differingShare)} pixels (draw to draw ${percent(view.noise.instanced.indirectDiffering)}), ` +
                `full mean ${percent(view.full.meanRelative, 3)} / ${percent(view.full.differingShare)} pixels (draw to draw ${percent(view.noise.instanced.fullDiffering)})`,
        )
        .join('; ');
}

await runThreePage(async ({ device, data, log: logLine }) => {
    const log = (line: string): void => {
        logLine(line);
        console.log(line);
    };
    data.benchmark = 'ddgi-merged-statics';
    data.userAgent = navigator.userAgent;
    data.browserVersion = await fullBrowserVersion();
    data.settings = {
        scenes: SCENES,
        units: UNITS,
        convergeFrames: CONVERGE_FRAMES,
        afterMoveFrames: AFTER_MOVE_FRAMES,
        startFrame: START_FRAME,
        moveDistance: MOVE_DISTANCE,
        view: [VIEW_WIDTH, VIEW_HEIGHT],
        gates: { movedHitDistance: MOVED_HIT_DISTANCE, meanTolerance: MEAN_TOLERANCE, pixelTolerance: PIXEL_TOLERANCE, pixelFloor: PIXEL_FLOOR, noiseFactor: NOISE_FACTOR, hitSlack: HIT_SLACK, imageSlack: IMAGE_SLACK },
    };
    const scenes: Record<string, unknown>[] = [];
    data.scenes = scenes;
    const problems: string[] = [];
    const manifests = loadAllManifests();
    for (const sceneId of SCENES) {
        const manifest = manifests.find((entry) => entry.id === sceneId);
        assert(manifest, `no manifest ${sceneId}`);
        const loaded = await loadScene(manifest, () => {});
        const statics = markSingleUseStatics(loaded.scene);
        const [moved] = pickBySize(statics.movable, [MOVE_SHARE]);
        const bookmark = manifest.cameras[0];
        const camera = new PerspectiveCamera(bookmark.fovYDeg, 1, 0.05, loaded.diagonal * 2);
        camera.position.set(...bookmark.position);
        camera.lookAt(...bookmark.target);
        camera.updateMatrixWorld();
        log(`${sceneId}: ${statics.marked.length} of ${statics.meshes} meshes marked static; moving ${moved.name || '(unnamed)'} (${triangleCount(moved.geometry)} triangles) by ${MOVE_DISTANCE} m`);

        const results = new Map<Mode, ModeResult>();
        for (const mode of MODES) results.set(mode, await runMode(device, manifest, loaded, camera, moved, mode, log));
        const instanced = results.get('instanced');
        const merged = results.get('merged');
        assert(instanced && merged, 'both modes ran');

        const before = compareViews(manifest.cameras, instanced.before, merged.before);
        const after = compareViews(manifest.cameras, instanced.after, merged.after);
        log(`${sceneId} before the move: ${summarize(before)}`);
        log(`${sceneId} after the move: ${summarize(after)}`);
        problems.push(...failures(sceneId, 'before the move', before), ...failures(sceneId, 'after the move', after));
        scenes.push({
            scene: sceneId,
            meshes: statics.meshes,
            markedStatic: statics.marked.length,
            moved: { name: moved.name, triangles: triangleCount(moved.geometry) },
            modes: [instanced, merged].map((result) => ({
                mode: result.mode,
                handoverUpdates: result.handoverUpdates,
                merged: result.merged,
                mergedAfterMove: result.mergedAfterMove,
                leftItsGroup: result.leftItsGroup,
                directLight: result.directLight,
                probes: result.probes,
                counters: result.counters,
            })),
            before,
            after,
        });
    }
    data.problems = problems;
    assert(problems.length === 0, `DDGI differs with merged statics:\n${problems.join('\n')}`);
});
