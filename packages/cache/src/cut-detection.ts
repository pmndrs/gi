/**
 * Camera-cut detection for the radiance cache's screen history (sibling
 * migration step F, pmndrs/gi#100; DECISIONS 2026-11-27 and 2026-11-30):
 * `@pmndrs/motion-vectors`' `MotionFromDepth` and `CutDetector`, run on the
 * host's depth each frame.
 *
 * **Why.** Until now nothing in gi noticed a cut. A host that jumped its
 * camera (a new shot, a teleport, a scene switch) had to call
 * `GIPlatform.resetHistory()` itself; if it didn't, the screen probes, the
 * denoiser and SSGI kept reprojecting the old view's history into the new one
 * until per-pixel plane and normal tests had rejected it, pixel by pixel:
 * ghosting. The package decides it for the whole frame instead, from depth
 * alone: the share of surface pixels that no motion candidate (none, the
 * camera's, the engine's velocity) maps onto a matching depth of the previous
 * frame. Above 20% the frame is a cut.
 *
 * **What it resets.** The screen history only (`resetScreenHistory`): the
 * screen probes' reprojection and off-screen cache, the GI denoiser and
 * SSGI's running means. The world cache and DDGI are world-space: a cut
 * changes what the camera sees, not what the cells and probes hold, so they
 * keep their light.
 *
 * **One or more frames late.** The verdict is a count on the GPU. The detector
 * also writes it to a 1 × 1 texture a kernel could read the same frame, but
 * gi's history resets are decided on the CPU (they choose which passes run),
 * so the verdict is read back: asked for at the start of the next frame, once
 * the host has submitted this one, and acted on when it arrives. Those frames
 * still blend the old history; the reset then starts the history over, as a
 * first frame does. Some ghosting against ghosting until the
 * per-pixel tests catch up (Dennis: ghosting is bad, latency is acceptable).
 *
 * **Any depth `FrameScreen` allows.** `FrameScreen.depth` may be a depth
 * format or a one-channel float colour format (`r32float`, `r16float`). Since
 * 0.1.1 the package reads its depth as `texture_2d<f32>`, which takes both
 * (motion-vectors#17, asked for by gi): the same depth values give the same
 * motion bit for bit in either kind. three's scene pass gives a depth format;
 * the GPU pages' screens give `r32float`.
 *
 * **The camera motion is shared** (depth-motion.ts): the technique owns one
 * `MotionFromDepth`, which the no-velocity fallback (`motionFromDepth`) reads
 * too, so with both on there is still one motion pass a frame.
 *
 * Engine-free: the package's `/webgpu` entry needs no three.
 */

import type { FrameScreen } from '@pmndrs/gi-core/platform/contract/frame';
import { CutDetector } from '@pmndrs/motion-vectors/webgpu';
import { halfBitsToFloat } from './capsaicin-math.ts';
import type { ScreenDepthMotion } from './depth-motion.ts';

/** Counts for `stats.counters` and the tests. */
export interface CutDetectionCounts {
    /** Frames the detector ran on. */
    readonly frames: number;
    /** Verdicts read back. */
    readonly verdicts: number;
    /** Verdicts that were a cut. */
    readonly cuts: number;
    /** The latest verdict's half-precision share of surface pixels with no matching previous depth (0 before any). */
    readonly lastInconsistentShare: number;
}

const FLAG_BYTES = 8;
const FLAGS_PER_PAGE = 32;

export class ScreenCutDetection {
    private readonly detector: CutDetector;
    // Keep writing to one page while up to three older pages are mapped.
    // Every entry is a single rgba16float verdict from the public flag texture.
    private readonly pages: GPUBuffer[];
    private readonly free: GPUBuffer[];
    private current: GPUBuffer;
    private count = 0;
    private latestFrame = 0;
    /** A cut or missing verdict requires a history reset. */
    private cutPending = false;
    /** One more at every {@link reset}: a verdict asked for before a reset is dropped. */
    private epoch = 0;
    private disposed = false;
    private frames = 0;
    private verdicts = 0;
    private cuts = 0;
    private lastInconsistentShare = 0;

    private constructor(device: GPUDevice) {
        this.detector = new CutDetector(device);
        this.pages = Array.from({ length: 4 }, () => device.createBuffer({
            label: 'motion-cut-verdicts',
            size: FLAGS_PER_PAGE * FLAG_BYTES,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }));
        this.current = this.pages[0];
        this.free = this.pages.slice(1);
    }

    /** Makes the detector and compiles its pipeline. */
    static async create(device: GPUDevice): Promise<ScreenCutDetection> {
        const detection = new ScreenCutDetection(device);
        await detection.detector.init();
        return detection;
    }

    get counts(): CutDetectionCounts {
        return { frames: this.frames, verdicts: this.verdicts, cuts: this.cuts, lastInconsistentShare: this.lastInconsistentShare };
    }

    /**
     * Requests a single reset for any cuts, a full backlog or a lost verdict. Also asks for the
     * verdict of the last encoded frame, which the host has submitted by now
     * (call it at the start of a frame, before {@link encode}).
     */
    takeCut(): boolean {
        // Called after the preceding frame has been submitted. If callbacks have been
        // starved for a full page, invalidate conservatively instead of losing a cut.
        if (this.disposed) return false;
        if (!this.cutPending) this.requestVerdicts();
        if (this.count === FLAGS_PER_PAGE) {
            this.count = 0;
            this.cutPending = true;
        }
        const cut = this.cutPending;
        this.cutPending = false;
        return cut;
    }

    /**
     * Records this frame's cut count into `encoder`, after `motion` has
     * encoded this frame's camera motion from the host's depth and before its
     * `endFrame`: the count is against last frame's depth. A resize gave
     * `motion` new textures and no previous frame, so it is not a cut (the
     * histories restart on a resize by themselves). The host's velocity, when
     * it has one, is a third candidate, so an object that moved across the
     * screen doesn't read as a cut.
     */
    encode(encoder: GPUCommandEncoder, motion: ScreenDepthMotion, screen: Pick<FrameScreen, 'velocity'>): void {
        if (this.disposed) return;
        this.detector.encode(encoder, motion.fromDepth, { motions: screen.velocity ? [screen.velocity] : [] });
        this.frames++;
        encoder.copyTextureToBuffer({ texture: this.detector.flag.gpu }, { buffer: this.current, offset: this.count * FLAG_BYTES }, [1, 1]);
        this.count++;
    }

    /**
     * The screen history was reset (the host asked, a setting changed, or a cut was
     * taken): a verdict still on its way for an earlier frame is dropped. The technique
     * resets the shared depth motion with it, so the frames after the reset are not
     * compared with the ones before it.
     */
    reset(): void {
        this.cutPending = false;
        this.count = 0;
        this.epoch++;
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.detector.dispose();
        for (const page of this.pages) page.destroy();
    }

    private requestVerdicts(): void {
        if (!this.count || this.disposed || !this.free.length) return;
        const page = this.current;
        const count = this.count;
        const epoch = this.epoch;
        const frame = this.frames;
        this.current = this.free.pop()!;
        this.count = 0;
        page.mapAsync(GPUMapMode.READ, 0, count * FLAG_BYTES).then(
            () => {
                if (this.disposed) return;
                try {
                    if (epoch !== this.epoch) return;
                    const words = new Uint16Array(page.getMappedRange(0, count * FLAG_BYTES));
                    this.verdicts += count;
                    // Maps may land out of order. Keep the latest share for diagnostics
                    // but take every cut with a previous frame, even in older batches.
                    if (frame > this.latestFrame) {
                        this.latestFrame = frame;
                        this.lastInconsistentShare = halfBitsToFloat(words[(count - 1) * 4 + 1]);
                    }
                    for (let i = 0; i < count; i++) {
                        if (words[4 * i] && words[4 * i + 3]) {
                            this.cuts++;
                            this.cutPending = true;
                        }
                    }
                } finally {
                    page.unmap();
                    this.free.push(page);
                }
            },
            () => {
                if (this.disposed) return;
                this.free.push(page);
                // A lost result can hide a cut just like a full backlog. Invalidate
                // once, without counting an unobserved cut or reviving an old epoch.
                if (epoch === this.epoch) this.cutPending = true;
            },
        );
    }
}
