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
 * **One or two frames late.** The verdict is a count on the GPU. The detector
 * also writes it to a 1 × 1 texture a kernel could read the same frame, but
 * gi's history resets are decided on the CPU (they choose which passes run),
 * so the verdict is read back: asked for at the start of the next frame, once
 * the host has submitted this one, and acted on when it arrives. Those frames
 * still blend the old history; the reset then starts the history over, as a
 * first frame does. Ghosting for two frames against ghosting until the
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
import type { ScreenDepthMotion } from './depth-motion.ts';

/** Counts for `stats.counters` and the tests. */
export interface CutDetectionCounts {
    /** Frames the detector ran on. */
    readonly frames: number;
    /** Verdicts read back. */
    readonly verdicts: number;
    /** Verdicts that were a cut. */
    readonly cuts: number;
    /** The latest verdict's share of surface pixels with no matching previous depth (0 before any). */
    readonly lastInconsistentShare: number;
}

export class ScreenCutDetection {
    private readonly detector: CutDetector;
    /** A frame was encoded whose verdict hasn't been asked for yet. */
    private unread = false;
    /** A readback is in flight (the detector allows one at a time). */
    private reading = false;
    /** A cut was read back and not yet taken. */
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
     * True once per cut read back since the last call. Also asks for the
     * verdict of the last encoded frame, which the host has submitted by now
     * (call it at the start of a frame, before {@link encode}).
     */
    takeCut(): boolean {
        this.requestVerdict();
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
        this.unread = true;
    }

    /**
     * The screen history was reset (the host asked, a setting changed, or a cut was
     * taken): a verdict still on its way for an earlier frame is dropped. The technique
     * resets the shared depth motion with it, so the frames after the reset are not
     * compared with the ones before it.
     */
    reset(): void {
        this.cutPending = false;
        this.unread = false;
        this.epoch++;
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.detector.dispose();
    }

    private requestVerdict(): void {
        if (!this.unread || this.reading || this.disposed) return;
        this.unread = false;
        this.reading = true;
        const epoch = this.epoch;
        this.detector.read().then(
            (result) => {
                this.reading = false;
                if (this.disposed || epoch !== this.epoch) return;
                this.verdicts++;
                this.lastInconsistentShare = result.share;
                // The package also says `cut` for a frame with no previous one (nothing to keep).
                // Here that frame follows a reset or a resize, which started the history over already.
                if (result.cut && result.hasPrevious) {
                    this.cuts++;
                    this.cutPending = true;
                }
            },
            () => {
                // A lost readback (the device went away): no verdict for that frame; the next one is asked for as usual.
                this.reading = false;
            },
        );
    }
}
