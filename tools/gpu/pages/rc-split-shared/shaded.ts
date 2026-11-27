/**
 * A test screen with the texture Split RC's shading writes to, for the GPU
 * pages that run the solver through to its output.
 */

import { halfToFloat } from '../../../../packages/ddgi-core/src/platform/sky/half-float.ts';
import { SHADED_FORMAT } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/shading.ts';
import { TestScreen } from './probes.ts';

/** A test screen with the texture the shading writes to. */
export class ShadedScreen {
    readonly inputs: TestScreen;
    private readonly texture: GPUTexture;
    readonly view: GPUTextureView;

    constructor(private readonly device: GPUDevice, readonly width: number, readonly height: number) {
        this.inputs = new TestScreen(device, width, height);
        this.texture = device.createTexture({ size: [width, height], format: SHADED_FORMAT, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
        this.view = this.texture.createView();
    }

    /** The shaded texture's pixels, four floats each, row by row. */
    async read(): Promise<Float32Array> {
        // Rows of a texture copy are padded to a multiple of 256 bytes.
        const bytesPerRow = Math.ceil((this.width * 8) / 256) * 256;
        const readback = this.device.createBuffer({ size: bytesPerRow * this.height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        try {
            const encoder = this.device.createCommandEncoder();
            encoder.copyTextureToBuffer({ texture: this.texture }, { buffer: readback, bytesPerRow }, [this.width, this.height]);
            this.device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const halves = new Uint16Array(readback.getMappedRange());
            const pixels = new Float32Array(this.width * this.height * 4);
            for (let y = 0; y < this.height; y++) {
                for (let x = 0; x < this.width * 4; x++) pixels[y * this.width * 4 + x] = halfToFloat(halves[(y * bytesPerRow) / 2 + x]);
            }
            return pixels;
        } finally {
            readback.destroy();
        }
    }

    destroy(): void {
        this.inputs.destroy();
        this.texture.destroy();
    }
}
