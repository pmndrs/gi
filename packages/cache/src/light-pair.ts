import type { GpuTimerScope } from '@pmndrs/gi-core/platform/contract/timing';
import { beginTimedPass } from './timed-pass.ts';

/** Experimental two-source transport for a fixed, opaque, diffuse scene.
 * The host sets giLightGroup 0 and 1 and excludes all other light and emission.
 * Keep the source colors fixed and only vary their nonnegative intensities.
 */
interface Source {
    intensity: number;
    color: { r: number; g: number; b: number };
    userData: { giLightGroup?: number };
}

function spectrum(light: Source): [number, number, number] {
    const { r, g, b } = light.color;
    if (![r, g, b].every((v) => Number.isFinite(v) && v > 0)) throw new RangeError('Expected positive lamp colors');
    const mean = (r + g + b) / 3;
    return [r / mean, g / mean, b / mean];
}

/** Host-only logic kept independent of GPU allocation for deterministic tests. */
export function referenceLights(a: Source, b: Source) {
    const pa = a.intensity,
        pb = b.intensity;
    const first = spectrum(a),
        second = spectrum(b);
    const colors = [a.color.r, a.color.g, a.color.b, b.color.r, b.color.g, b.color.b];
    const powers: [number, number] = [1, 1];
    if (a === b || ![pa, pb].every((v) => Number.isFinite(v) && v > 0))
        throw new RangeError('Expected two distinct lights at reference strength');
    function validate() {
        if (a.userData.giLightGroup !== 0 || b.userData.giLightGroup !== 1) throw new Error('Expected lamp groups 0 and 1');
        if ([a.color.r, a.color.g, a.color.b, b.color.r, b.color.g, b.color.b].some((v, i) => colors[i] !== v))
            throw new Error('Light pair requires fixed colors');
    }
    validate();
    return {
        first,
        second,
        powers,
        get dormantMask() {
            return Number(powers[0] === 0) | (Number(powers[1] === 0) << 1);
        },
        /** Run synchronous GI scene synchronization before the host renders direct lighting. */
        sync(update: () => void) {
            validate();
            const x = a.intensity,
                y = b.intensity;
            const u = x / pa,
                v = y / pb;
            if (![u, v].every((k) => Number.isFinite(k) && k >= 0)) throw new RangeError('Invalid lamp intensity');
            try {
                a.intensity = pa;
                b.intensity = pb;
                update();
                powers[0] = u;
                powers[1] = v;
            } finally {
                a.intensity = x;
                b.intensity = y;
            }
        },
    };
}

export type LightPair = ReturnType<typeof createLightPair>;

/** Use the same pair on the cache and the opaque composite. A pair belongs
 * to one device and screen size. The owning technique disposes its resources.
 */
export function createLightPair(device: GPUDevice, width: number, height: number, a: Source, b: Source) {
    const lights = referenceLights(a, b);
    if (![width, height].every((n) => Number.isInteger(n) && n > 0 && n % 16 === 0 && n <= device.limits.maxTextureDimension2D)) {
        throw new RangeError('Light pair requires a fixed screen with dimensions divisible by 16');
    }
    const cols = width / 16,
        rows = height / 16;
    const size = [cols, rows];
    const count = cols * rows;
    if (Math.ceil(count / 64) > device.limits.maxComputeWorkgroupsPerDimension)
        throw new RangeError('Light pair screen too large');
    const bins = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createTexture({
        size,
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const history = device.createTexture({
        size,
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const empty = device.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const pipeline = (label: string, code: string) =>
        device.createComputePipeline({
            label,
            layout: 'auto',
            compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
    const scatter = pipeline('radiance-cache/light-pair/scatter', `
@group(0) @binding(0) var<storage,read> lists:array<u32>;
@group(0) @binding(1) var<storage,read> spawn:array<u32>;
@group(0) @binding(2) var<storage,read_write> bins:array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if(i>=spawn[0]){return;}
    let pos=spawn[i+1u];
    let tile=2u*((pos>>20u)+${cols}u*((pos&65535u)/16u));
    let index=arrayLength(&lists)-${2 * count}u+2u*i;
    // At most four 8x8 seeds per 16x16 area. Leave headroom for bright hits.
    atomicAdd(&bins[tile],lists[index]>>3u);
    atomicAdd(&bins[tile+1u],lists[index+1u]>>3u);
}`);
    const smooth = pipeline('radiance-cache/light-pair/smooth', `
@group(0) @binding(0) var<storage,read> bins:array<vec2u>;
@group(0) @binding(1) var motion:texture_2d<f32>;
@group(0) @binding(2) var last:texture_2d<f32>;
@group(0) @binding(3) var linearSampler:sampler;
@group(0) @binding(4) var result:texture_storage_2d<rgba16float,write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=${cols}u||id.y>=${rows}u){return;}
    let p=vec2i(id.xy);
    var f=vec2f(0.0);
    for(var y=-3;y<=3;y++){
        for(var x=-3;x<=3;x++){
            let q=p+vec2i(x,y);
            if(any(q<vec2i(0))||any(q>=vec2i(${cols},${rows}))){continue;}
            // Half the spatial standard deviation limits mixing across surfaces.
            let w=exp(-0.32*f32(x*x+y*y));
            f+=vec2f(bins[q.x+${cols}*q.y])*w;
        }
    }
    let uv=(vec2f(p)+0.5)/vec2f(${cols},${rows});
    let prev=uv-textureLoad(motion,p*16+8,0).xy*vec2f(0.5,-0.5);
    let h=textureSampleLevel(last,linearSampler,prev,0.0);
    let keep=h.y>0.0&&all(prev>=vec2f(0))&&all(prev<=vec2f(1));
    let share=select(select(0.5,h.x,keep),f.x/max(f.x+f.y,1.0),f.x+f.y>0.0);
    // A quarter of the spatial sample area needs about four times as much
    // history. Keep the shorter history for motion above half a pixel.
    // This filters reference shares only. Lamp powers apply on the current draw.
    let motionPixels = (uv-prev)*vec2f(${width},${height});
    let alpha = select(0.2, 1.0/18.5, dot(motionPixels,motionPixels)<0.25);
    textureStore(result,p,vec4f(select(share,mix(h.x,share,alpha),keep),1,0,0));
}`);
    let published = -1;
    let fresh = true;
    const view = output.createView(),
        prev = history.createView();
    const encode = (encoder: GPUCommandEncoder, lists: GPUBuffer, spawn: GPUBuffer, motion: GPUTextureView, frame: number, timer: GpuTimerScope) => {
        const run = (section: string, kernel: GPUComputePipeline, resources: GPUBindingResource[], x: number, y = 1) => {
            const pass = beginTimedPass(encoder, timer, section);
            pass.setPipeline(kernel);
            pass.setBindGroup(
                0,
                device.createBindGroup({
                    layout: kernel.getBindGroupLayout(0),
                    entries: resources.map((resource, binding) => ({ binding, resource })),
                }),
            );
            pass.dispatchWorkgroups(x, y);
            pass.end();
        };
        const restart = fresh || (published + 1) >>> 0 !== frame;
        encoder.clearBuffer(bins);
        run('ScatterLampShares', scatter, [{ buffer: lists }, { buffer: spawn }, { buffer: bins }], Math.ceil(count / 64));
        run(
            'FilterLampShares', smooth,
            [{ buffer: bins }, motion, restart ? empty.createView() : prev, sampler, view],
            Math.ceil(cols / 8),
            Math.ceil(rows / 8),
        );
        encoder.copyTextureToTexture({ texture: output }, { texture: history }, size);
        fresh = false;
        published = frame;
    };
    return {
        width,
        height,
        device,
        encode,
        output,
        first: lights.first,
        second: lights.second,
        powers: lights.powers,
        sync: lights.sync,
        get dormantMask() {
            return lights.dormantMask;
        },
        bytes: bins.size + 2 * count * 8 + 8,
        frame: () => published,
        reset() {
            fresh = true;
        },
        dispose() {
            output.destroy();
            history.destroy();
            empty.destroy();
            bins.destroy();
        },
    };
}
