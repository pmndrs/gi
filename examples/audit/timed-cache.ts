import type { TechniqueContext, TechniqueScreenFrame } from '@pmndrs/gi/core';
import { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';

/**
 * denoiser@2.1.0 times dispatch(), but encode() on a shared encoder
 * leaves timestampWrites unset. In the lab only, use the platform's
 * existing query ring for those passes. Keep all WebGPU methods bound
 * to the native encoder and leave descriptors with timestamps alone.
 */
export class TimedCache extends RadianceCacheTechnique {
    private scope?: TechniqueContext['timer'];

    override attach(context: TechniqueContext): void {
        super.attach(context);
        this.scope = context.timer;
    }

    override encodeScreen(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame): void {
        const scope = this.scope;
        if (!scope) return super.encodeScreen(encoder, frame);
        const view = new Proxy(encoder, {
            get(target, key) {
                if (key === 'beginComputePass')
                    return (descriptor: GPUComputePassDescriptor = {}) => {
                        const label = descriptor.label;
                        if (label?.startsWith('gi1 ') && !descriptor.timestampWrites) {
                            const timestampWrites = scope.computePass('radiance-cache/' + label);
                            return target.beginComputePass({ ...descriptor, timestampWrites });
                        }
                        return target.beginComputePass(descriptor);
                    };
                const value = Reflect.get(target, key, target);
                return typeof value === 'function' ? value.bind(target) : value;
            },
        });
        super.encodeScreen(view, frame);
    }
}
