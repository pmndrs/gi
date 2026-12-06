/**
 * The one place the adapter reaches into three's WebGPU backend (RC1.1,
 * register row D13 in docs/internal/design/radiance-cache.md, DECISIONS 2026-11-09).
 *
 * The screen inputs hand three's own render targets to the platform as
 * `GPUTexture`s, with no copy. three r187 has no public way to get the
 * `GPUTexture` behind a `Texture`: the only path from outside is the
 * backend's per-object data map, `renderer.backend.get(texture).texture`
 * (`WebGPUTextureUtils.createTexture` stores it there; three's own XR path,
 * `WebGPUBackend.setXRRenderTargetTextures`, writes the same field). The
 * opposite direction is public (`ExternalTexture` wraps our `GPUTexture`,
 * r180+), and no three issue or PR asks for this one as of 2026-11-09.
 *
 * So this reads that one field, and only on the three revision it was
 * checked against: any other revision throws, naming this file, rather than
 * hand the platform something that may have changed meaning. To move to a
 * new three: check that `backend.get(texture).texture` is still the
 * texture's `GPUTexture` (single-sampled: the resolve target when the pass
 * is multisampled), then add the revision here.
 *
 * Since issue #12 the file holds a second, opt-in step of the same kind:
 * {@link watchFramebufferCopies}, for the composite's `giBehindGlass:
 * 'same-pass'` mode. Same rule: r187 only, and it throws on any other.
 */

import { REVISION, type Texture } from 'three';

/** The three revision `threeGpuTexture` was checked against. */
export const PINNED_THREE_REVISION = '187';

/**
 * Throws unless `revision` is the one this backend step was checked against.
 * `reader` says what reads the backend, for the message.
 */
export function checkThreeRevision(revision: string, reader = "the screen inputs read three's render targets"): void {
    if (revision !== PINNED_THREE_REVISION) {
        throw new Error(
            `@pmndrs/gi/three: ${reader} through its WebGPU backend, which was checked on three r${PINNED_THREE_REVISION}; ` +
                `this is r${revision}. See packages/three/src/three-gpu-texture.ts for what to check before allowing it.`,
        );
    }
}

/** The parts of three r187's `WebGPUBackend` this reads. */
interface BackendShape {
    readonly isWebGPUBackend?: boolean;
    get(object: object): { texture?: unknown };
}

/** The renderer as far as this file needs it: anything with three's `backend`. */
export interface RendererWithBackend {
    readonly backend: unknown;
}

function isGpuTexture(value: unknown): value is GPUTexture {
    const candidate = value as Partial<GPUTexture> | null | undefined;
    return typeof candidate === 'object' && candidate !== null && typeof candidate.createView === 'function' && typeof candidate.width === 'number' && typeof candidate.format === 'string';
}

/**
 * The `GPUTexture` three made for `texture`, or null if three hasn't made
 * one yet (a render target is allocated at its first draw, and again after
 * every resize). The texture stays three's: never destroy it, and fetch it
 * again each frame, since a resize replaces it.
 *
 * `revision` is three's `REVISION` unless given (for the unit test).
 */
export function threeGpuTexture(renderer: RendererWithBackend, texture: Texture, revision: string = REVISION): GPUTexture | null {
    checkThreeRevision(revision);
    const backend = renderer.backend as Partial<BackendShape> | null | undefined;
    if (!backend || backend.isWebGPUBackend !== true || typeof backend.get !== 'function') {
        throw new Error("@pmndrs/gi/three: the screen inputs need three's WebGPU backend (WebGPURenderer on a WebGPU device, not its WebGL 2 fallback)");
    }
    const stored = backend.get(texture).texture;
    if (stored === undefined) return null;
    if (!isGpuTexture(stored)) throw new Error(`@pmndrs/gi/three: three r${revision}'s backend data for texture '${texture.name}' isn't a GPUTexture; see three-gpu-texture.ts`);
    return stored;
}

/**
 * Called right after three copies a render pass's colour into a texture in
 * the middle of the pass, with the command encoder of that copy and the
 * copied `GPUTexture`. The render pass has ended at this point, so the
 * pass's other attachments may be copied on the same encoder. A listener
 * must not end or begin passes.
 */
export type FramebufferCopyListener = (encoder: GPUCommandEncoder, copiedTexture: GPUTexture) => void;

/** The part of three r187's `WebGPUBackend` the copy watch wraps. */
interface CopyingBackendShape {
    readonly isWebGPUBackend?: boolean;
    _copyFramebufferToTexture(encoder: GPUCommandEncoder, texture: unknown, sourceGPU: GPUTexture, ...rest: unknown[]): void;
}

/** What the revision message names for the copy watch. */
export const SAME_PASS_GLASS_READER = "the GI composite's giBehindGlass: 'same-pass' watches three's colour copies for glass";

/** The listeners per backend. The backend's copy method is wrapped once, the first time. */
const framebufferCopyListeners = new WeakMap<object, Set<FramebufferCopyListener>>();

/**
 * The second backend step (issue #12, option B: `giBehindGlass: 'same-pass'`;
 * docs/decisions/2026-12-06-issue-12-same-pass-glass-reads-threes-backend.md,
 * which extends D13): `listener` runs right after each of three's mid-pass
 * framebuffer copies, on the same command encoder.
 *
 * Why it is needed: three draws glass (transmission) by copying the scene
 * pass's colour into its viewport texture just before the first glass draw,
 * and the glass samples that copy. Only the colour is copied
 * (`WebGPUBackend.copyFramebufferToTexture`), and the glass then overwrites
 * the pass's other targets. The composite's same-pass mode needs those other
 * targets as they were at that moment, so it copies them at the same point.
 * three r187 has no public hook there. `_copyFramebufferToTexture(encoder,
 * texture, sourceGPU, …)` is the one method every such copy goes through
 * (the mid-pass copy, and the layered-camera copy in `finishRender`), after
 * the render pass has ended and before it restarts. This wraps it on the
 * renderer's own backend object (not on three's prototype): three's copy
 * first, then the listeners.
 *
 * Throws on any three revision other than {@link PINNED_THREE_REVISION}, on a
 * backend that isn't WebGPU, and when the method isn't there. To move to a
 * new three: check that the method still exists with this signature and is
 * still called after the pass has ended, then add the revision. Returns a
 * function that removes the listener.
 */
export function watchFramebufferCopies(renderer: RendererWithBackend, listener: FramebufferCopyListener, revision: string = REVISION): () => void {
    checkThreeRevision(revision, SAME_PASS_GLASS_READER);
    const backend = renderer.backend as Partial<CopyingBackendShape> | null | undefined;
    if (!backend || backend.isWebGPUBackend !== true) {
        throw new Error("@pmndrs/gi/three: giBehindGlass 'same-pass' needs three's WebGPU backend (WebGPURenderer on a WebGPU device, not its WebGL 2 fallback)");
    }
    if (typeof backend._copyFramebufferToTexture !== 'function') {
        throw new Error(`@pmndrs/gi/three: three r${revision}'s WebGPU backend has no _copyFramebufferToTexture; see three-gpu-texture.ts`);
    }
    let listeners = framebufferCopyListeners.get(backend);
    if (!listeners) {
        const installed = new Set<FramebufferCopyListener>();
        listeners = installed;
        framebufferCopyListeners.set(backend, installed);
        const threesCopy = backend._copyFramebufferToTexture;
        backend._copyFramebufferToTexture = function (this: CopyingBackendShape, encoder: GPUCommandEncoder, texture: unknown, sourceGPU: GPUTexture, ...rest: unknown[]): void {
            // three's arguments exactly as given: its last two parameters have defaults that read `texture`.
            threesCopy.call(this, encoder, texture, sourceGPU, ...rest);
            for (const watcher of installed) watcher(encoder, sourceGPU);
        };
    }
    const registered = listeners;
    registered.add(listener);
    return () => {
        registered.delete(listener);
    };
}
