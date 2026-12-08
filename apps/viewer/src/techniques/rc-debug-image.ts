/**
 * The radiance cache's `image` debug views (`kind: 'image'` in
 * `technique.debugViews`; EX.1's world-cache cells) in the viewer. The core
 * technique draws such a view engine-free into a screen-sized `rgba8unorm`
 * storage texture (the entry's `encode`); this shows that texture full
 * screen, wrapped with `wrapGpuTexture`, so nothing is read back. Its
 * colours are display colours already, so it replaces the picture after
 * tone mapping (the technique's `overlay`), as the albedo view does.
 *
 * The view is drawn before the frame's screen stage runs (in
 * `renderBeforePipeline`), so it shows the previous frame's cells, as the
 * probe views show the previous frame's probes.
 */

import type { Node, TextureNode } from 'three/webgpu';
import { screenUV, texture } from 'three/tsl';
import { wrapGpuTexture, type DebugView } from '../ddgi/library';

type ImageDebugView = Extract<DebugView, { kind: 'image' }>;

const USAGE = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

export class RcDebugImage {
    /** The latest drawn view, full screen, in display colours. */
    readonly node: Node;
    private readonly picture: TextureNode;
    private target: GPUTexture;

    constructor(private readonly device: GPUDevice) {
        this.target = this.makeTarget(1, 1);
        this.picture = texture(wrapGpuTexture(this.target, { dimension: '2d', sampleType: 'float' }), screenUV) as TextureNode;
        this.node = this.picture as unknown as Node;
    }

    /** Draws `view` of the technique's latest frame, `width` × `height` being the screen it last read. */
    draw(view: ImageDebugView, width: number, height: number): void {
        if (this.target.width !== width || this.target.height !== height) {
            // A new screen size: a new texture, which three binds at its next draw (a reallocated
            // texture needs a new ExternalTexture on the node; NOTES).
            this.target.destroy();
            this.target = this.makeTarget(width, height);
            this.picture.value = wrapGpuTexture(this.target, { dimension: '2d', sampleType: 'float' });
        }
        const encoder = this.device.createCommandEncoder({ label: `viewer radiance cache debug view: ${view.label}` });
        view.encode(encoder, this.target);
        this.device.queue.submit([encoder.finish()]);
    }

    dispose(): void {
        this.target.destroy();
    }

    private makeTarget(width: number, height: number): GPUTexture {
        return this.device.createTexture({ label: 'viewer radiance cache debug view', size: [width, height], format: 'rgba8unorm', usage: USAGE });
    }
}
