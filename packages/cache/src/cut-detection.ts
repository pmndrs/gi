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
 * **Depth formats only.** `FrameScreen.depth` may be a depth format or a
 * one-channel float colour format. The package's pass declares its depth as
 * `texture_depth_2d`, which a float colour texture can't be bound to
 * (0.1.0; an ask upstream is to read `texture_2d<f32>`, which takes both).
 * A host with a float colour depth gets no detection, said once: the frames
 * run as with the setting off. three's scene pass gives a depth format.
 *
 * Engine-free: the package's `/webgpu` entry needs no three.
 */

import type { FrameCamera, FrameScreen } from '@pmndrs/gi-core/platform/contract/frame';
import { CutDetector, MotionFromDepth, type CameraMatrices } from '@pmndrs/motion-vectors/webgpu';
import { invertMat4, jitteredProjection, multiplyMat4 } from './camera.ts';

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
    /** Frames skipped because the host's depth is a float colour texture, which the package can't read. */
    readonly framesSkipped: number;
}

/** Whether the package's passes can read this depth texture: a depth format (see the file comment). */
export function cutDetectionReadsDepth(format: GPUTextureFormat): boolean {
    return format.startsWith('depth');
}

/**
 * The camera matrices the package's passes take, from the platform's camera:
 * the unjittered view-projection (so the camera's motion is jitter-free, as
 * the velocity contract asks), the inverse of the *jittered* one (the depth
 * was drawn with the jitter), and the view. Throws for a camera whose
 * projection × view can't be inverted.
 */
export function cutCameraMatrices(camera: Pick<FrameCamera, 'view' | 'projection' | 'jitter'>, reversedDepth: boolean): CameraMatrices {
    const inverseJittered = invertMat4(multiplyMat4(jitteredProjection(camera), camera.view));
    if (!inverseJittered) throw new Error('@pmndrs/gi: cut detection needs a camera whose projection × view can be inverted');
    return {
        viewProjection: multiplyMat4(camera.projection, camera.view),
        inverseViewProjectionJittered: inverseJittered,
        view: camera.view,
        // The depth a pixel with no surface holds: the far plane.
        backgroundDepth: reversedDepth ? 0 : 1,
    };
}

export class ScreenCutDetection {
    private readonly fromDepth: MotionFromDepth;
    private readonly detector: CutDetector;
    private width = 0;
    private height = 0;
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
    private framesSkipped = 0;
    private readonly warn: (message: string) => void;

    private constructor(device: GPUDevice, warn: (message: string) => void) {
        this.warn = warn;
        this.fromDepth = new MotionFromDepth(device);
        this.detector = new CutDetector(device);
    }

    /** Makes the detector and compiles its pipelines. */
    static async create(device: GPUDevice, warn: (message: string) => void = (message) => console.warn(message)): Promise<ScreenCutDetection> {
        const detection = new ScreenCutDetection(device, warn);
        await Promise.all([detection.fromDepth.init(), detection.detector.init()]);
        return detection;
    }

    get counts(): CutDetectionCounts {
        return { frames: this.frames, verdicts: this.verdicts, cuts: this.cuts, lastInconsistentShare: this.lastInconsistentShare, framesSkipped: this.framesSkipped };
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
     * Records this frame's detection into `encoder`: camera motion from the
     * host's depth, then the cut count against last frame's depth. The host's
     * velocity, when it has one, is a third candidate, so an object that moved
     * across the screen doesn't read as a cut.
     */
    encode(encoder: GPUCommandEncoder, screen: Pick<FrameScreen, 'depth' | 'velocity' | 'width' | 'height' | 'reversedDepth'>, camera: Pick<FrameCamera, 'view' | 'projection' | 'jitter'>): void {
        if (this.disposed) return;
        if (!cutDetectionReadsDepth(screen.depth.format)) {
            if (this.framesSkipped === 0) {
                this.warn(
                    `@pmndrs/gi: the radiance cache's cutDetection needs the screen's depth in a depth format, and this host gives '${screen.depth.format}', so camera cuts are not detected (call resetHistory() at a cut)`,
                );
            }
            this.framesSkipped++;
            return;
        }
        if (screen.width !== this.width || screen.height !== this.height) {
            // New textures, and no previous frame to compare with: a resize is not a cut
            // (the histories restart on a resize by themselves).
            this.fromDepth.configure(screen.width, screen.height);
            this.width = screen.width;
            this.height = screen.height;
        }
        this.fromDepth.encode(encoder, screen.depth, cutCameraMatrices(camera, screen.reversedDepth === true));
        this.detector.encode(encoder, this.fromDepth, { motions: screen.velocity ? [screen.velocity] : [] });
        this.fromDepth.endFrame();
        this.frames++;
        this.unread = true;
    }

    /**
     * The screen history was reset (the host asked, a setting changed, or a cut was
     * taken): the detector forgets its previous frame too, so the frames after the
     * reset are not compared with the ones before it, and a verdict still on its way
     * for an earlier frame is dropped.
     */
    reset(): void {
        this.fromDepth.reset();
        this.cutPending = false;
        this.unread = false;
        this.epoch++;
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.detector.dispose();
        this.fromDepth.dispose();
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
