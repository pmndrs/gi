/**
 * Camera motion from the host's depth (sibling migration step F, pmndrs/gi#100;
 * DECISIONS 2026-12-01): `@pmndrs/motion-vectors`' `MotionFromDepth`, one
 * compute pass in the frame's encoder, shared by the two things that read it.
 *
 * - **Cut detection** (cut-detection.ts, `settings.cutDetection`) compares
 *   this frame's depth with the last one's through it.
 * - **The no-velocity fallback** (`settings.motionFromDepth`): a host whose
 *   `FrameScreen` has no velocity gets this motion in its place, and the probe
 *   reprojection and the GI denoiser read it where the host's velocity would
 *   go. `motionFromDepthAlways` uses it even when the host has velocity, for
 *   comparing the two in the viewer (compare `rcdepthmotion`, register E14).
 *
 * **What it gets wrong.** It knows only the camera: the motion of a point
 * assumed still (the package's flag 2, `CameraOnly`). On still geometry it is
 * exact (0 px against the oracle on `three-velocity-oracle`); on a moving
 * object it is off by the object's whole motion, so the object's history is
 * reprojected as if it stood still and ghosts until the per-pixel plane and
 * normal tests reject it. That is why the fallback is a setting, off by
 * default: ghosting is worse than latency (Dennis).
 *
 * **Its value is the velocity contract's** (CONTRACT.md: NDC delta, current −
 * previous, y up, jitter-free; zero on a first frame and after a reset), in
 * an `rgba16float` texture whose `.xy` every reader of `FrameScreen.velocity`
 * reads (they read rg only). On the depth's clear value it holds the far
 * plane's camera motion where a host's velocity holds 0; the readers skip sky
 * pixels.
 *
 * **No readback and no submit of its own:** one compute pass recorded into
 * the encoder it is given, and one `queue.writeBuffer` of its camera
 * constants (SPEC's rule for every frame). Engine-free: the package's
 * `/webgpu` entry needs no three.
 */

import type { FrameCamera, FrameScreen } from '@pmndrs/gi-core/platform/contract/frame';
import { MotionFromDepth, type CameraMatrices } from '@pmndrs/motion-vectors/webgpu';
import { invertMat4, jitteredProjection, multiplyMat4 } from './camera.ts';
import type { RadianceCacheSettings } from './settings.ts';

/** Where a frame's screen motion comes from: the host's `FrameScreen.velocity`, or camera motion from depth. */
export type ScreenMotionSource = 'host' | 'depth';

/**
 * The motion a frame reprojects by. The host's velocity whenever it has one, unless
 * `motionFromDepthAlways` (the compare toggle) asks for depth motion anyway; depth motion
 * where it has none and `motionFromDepth` is on. Without either, the host's: the platform
 * has already refused a screen without velocity (the cache needs it then).
 */
export function screenMotionSource(settings: Pick<RadianceCacheSettings, 'motionFromDepth' | 'motionFromDepthAlways'>, hostHasVelocity: boolean): ScreenMotionSource {
    if (settings.motionFromDepthAlways) return 'depth';
    return settings.motionFromDepth && !hostHasVelocity ? 'depth' : 'host';
}

/** Whether `prepare` makes the depth motion: something may read it (cut detection, or either depth-motion setting). */
export function depthMotionWanted(settings: Pick<RadianceCacheSettings, 'cutDetection' | 'motionFromDepth' | 'motionFromDepthAlways'>): boolean {
    return settings.cutDetection || settings.motionFromDepth || settings.motionFromDepthAlways;
}

/**
 * The camera matrices the package's passes take, from the platform's camera:
 * the unjittered view-projection (so the camera's motion is jitter-free, as
 * the velocity contract asks), the inverse of the *jittered* one (the depth
 * was drawn with the jitter), and the view. Throws for a camera whose
 * projection × view can't be inverted.
 */
export function depthMotionCameraMatrices(camera: Pick<FrameCamera, 'view' | 'projection' | 'jitter'>, reversedDepth: boolean): CameraMatrices {
    const inverseJittered = invertMat4(multiplyMat4(jitteredProjection(camera), camera.view));
    if (!inverseJittered) throw new Error('@pmndrs/gi: camera motion from depth needs a camera whose projection × view can be inverted');
    return {
        viewProjection: multiplyMat4(camera.projection, camera.view),
        inverseViewProjectionJittered: inverseJittered,
        view: camera.view,
        // The depth a pixel with no surface holds: the far plane.
        backgroundDepth: reversedDepth ? 0 : 1,
    };
}

/**
 * `MotionFromDepth` sized to the host's screen. Per frame: {@link encode}, then
 * whatever reads it (the cut detector reads last frame's depth through
 * {@link fromDepth}), then {@link endFrame}.
 */
export class ScreenDepthMotion {
    /** The package's pass: the cut detector reads it directly. */
    readonly fromDepth: MotionFromDepth;
    private width = 0;
    private height = 0;
    private disposed = false;
    /** Frames encoded, for `stats.counters`. */
    frames = 0;

    private constructor(device: GPUDevice) {
        this.fromDepth = new MotionFromDepth(device);
    }

    /** Makes the pass and compiles its pipeline. */
    static async create(device: GPUDevice): Promise<ScreenDepthMotion> {
        const motion = new ScreenDepthMotion(device);
        await motion.fromDepth.init();
        return motion;
    }

    /**
     * Records this frame's camera motion from the host's depth into `encoder`
     * and returns the motion texture (`rgba16float`, the velocity contract in
     * `.xy`), valid until the next frame's encode. A new screen size makes new
     * textures and forgets the previous frame: the motion is zero that frame.
     */
    encode(encoder: GPUCommandEncoder, screen: Pick<FrameScreen, 'depth' | 'width' | 'height' | 'reversedDepth'>, camera: Pick<FrameCamera, 'view' | 'projection' | 'jitter'>): GPUTexture {
        if (screen.width !== this.width || screen.height !== this.height) {
            this.fromDepth.configure(screen.width, screen.height);
            this.width = screen.width;
            this.height = screen.height;
        }
        this.fromDepth.encode(encoder, screen.depth, depthMotionCameraMatrices(camera, screen.reversedDepth === true));
        this.frames++;
        return this.fromDepth.motion.gpu;
    }

    /** Keeps this frame's depth and camera as the previous ones; after the frame's last reader. */
    endFrame(): void {
        this.fromDepth.endFrame();
    }

    /** Forgets the previous frame: the next one's motion is zero (the history was reset with it). */
    reset(): void {
        this.fromDepth.reset();
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.fromDepth.dispose();
    }
}
