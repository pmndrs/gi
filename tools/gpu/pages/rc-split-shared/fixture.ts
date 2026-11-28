/**
 * A stand-in for the transport that the Split RC GPU pages share: it traces
 * nothing, and writes each ray's result from a rule the page sets.
 */

import { linearDispatch } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/dispatch.ts';
import type { SplitRcSettings } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/settings.ts';
import { SPLIT_RC_RESULT_WGSL, type SplitRcRayJob, type SplitRcTransport } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { splitRcMathWgsl } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/math.ts';


/** A ray's result as the transport writes it: radiance in rgb, hit distance (-1 for a miss). */
export type Result = readonly [number, number, number, number];

/** The rule the fixture makes its results by. */
export type FixtureRule =
    /** Every ray gets the same result. */
    | { kind: 'uniform'; result: Result }
    /** Rays that point towards +x get one result, the others another. */
    | { kind: 'split'; towardsX: Result; away: Result }
    /**
     * Every ray hits at `distance`, with a grey radiance that depends on
     * where the ray starts: `base + slope · centre`, with `centre` the
     * centre of the cell of size `cellSize` that holds the start. All rays
     * that start in one cell see the same light.
     */
    | { kind: 'gradient'; base: number; slope: readonly [number, number, number]; cellSize: number; distance: number }
    /** Every ray misses, into a grey sky brighter to one side: `base + towards · direction`. */
    | { kind: 'directional'; base: number; towards: readonly [number, number, number] }
    /**
     * Every ray hits a surface `distance` away that faces straight back at
     * it, with the given albedo, and a grey radiance that depends on the
     * ray's direction: `base + towards · direction`. For the second bounce,
     * which needs a hit's normal and albedo. With `missesUpward`, a ray that
     * points more up than sideways misses instead, and one that points
     * mostly along +x gets a distance that is not a number; both results
     * still carry a normal and an albedo, as a careless transport's might.
     */
    | { kind: 'surfaces'; base: number; towards: readonly [number, number, number]; distance: number; albedo: readonly [number, number, number]; missesUpward?: boolean }
    /** Each ray gets its own: a miss, a hit anywhere from 1 mm to 100 m, or a hit at an interval's end; dark, very bright, very dim, or not a finite number. With `absurdRays`, one ray in sixteen is also bright enough (3e38) that two of them would overflow a float sum. */
    | { kind: 'mixed'; seed: number; absurdRays?: boolean };

const FIXTURE_KIND = { uniform: 0, split: 1, mixed: 2, gradient: 3, directional: 4, surfaces: 5 } as const;
const FIXTURE_BYTES = 48;
const FIXTURE_WORKGROUP_SIZE = 64;

function fixtureWgsl(settings: SplitRcSettings): string {
    return /* wgsl */ `
${splitRcMathWgsl(settings)}
${SPLIT_RC_RESULT_WGSL}

struct Ray { origin: vec3f, tMin: f32, direction: vec3f, tMax: f32 }
struct Fixture { kind: u32, seed: u32, absurdRays: u32, first: vec4f, second: vec4f }
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
// The lanes' records: like a real transport, the stand-in writes their results and leaves their sources alone.
@group(0) @binding(1) var<storage, read_write> lanes: array<SplitRcLane>;

fn store(lane: u32, result: SplitRcResult) {
    lanes[lane].result = splitRcStoredResult(result);
}

// A result with no surface to bounce off: the stand-in's hits have no normal and no albedo.
fn bare(result: vec4f) -> SplitRcResult {
    return SplitRcResult(result.rgb, result.w, vec3f(0.0), 0u);
}
@group(0) @binding(2) var<uniform> fixture: Fixture;

fn unit(bits: u32) -> f32 {
    return f32(bits >> 8u) / 16777216.0;
}

fn mixedResult(lane: u32) -> vec4f {
    let a = splitRcPcg3d(vec3u(lane, fixture.seed, 77u));
    let b = splitRcPcg3d(vec3u(lane, fixture.seed, 78u));

    // A hit from 1 mm to 100 m, spread evenly over the decades.
    var distance = pow(10.0, unit(a.x) * 5.0 - 3.0);
    let place = a.y % 8u;
    if (place == 0u) {
        distance = -1.0;
    } else if (place <= 2u) {
        // Exactly at the far end of a cascade's interval in one of the first four levels of
        // detail, or one float step to either side of it.
        var end = splitRcProbeSpacing(i32(a.z % 4u), 0u) * SPLIT_RC_INTERVAL_SCALE;
        for (var cascade = 0u; cascade < (a.z >> 8u) % (SPLIT_RC_CASCADES - 1u); cascade++) {
            end *= SPLIT_RC_LENGTH_SCALE;
        }
        distance = bitcast<f32>(bitcast<u32>(end) + (a.z >> 16u) % 3u - 1u);
    }

    var radiance = vec3f(unit(b.x), unit(b.y), unit(b.z)) * 2.0;
    let brightness = (a.y >> 8u) % 16u;
    if (brightness == 0u) {
        // Very bright: up to 2,000.
        radiance *= 1000.0;
    } else if (brightness == 1u) {
        radiance = vec3f(0.0);
    } else if (brightness == 2u) {
        // Nothing a transport should return, but the deposit must not wrap on it.
        radiance.y = -radiance.y;
    } else if (brightness == 3u) {
        // Very dim: under 1/16,384, which sums in whole steps of that size would lose.
        radiance *= 0.00003;
    } else if (brightness == 4u) {
        // Not a number, as a broken transport might return. Built from a runtime value: WGSL
        // refuses a constant that is not finite.
        radiance.z = bitcast<f32>(0x7fc00000u | (b.x & 1u));
    } else if (brightness == 5u) {
        // An infinite distance.
        distance = bitcast<f32>(0x7f800000u | (b.x & 0u));
    } else if (brightness == 6u && fixture.absurdRays == 1u) {
        // Finite, but two of them in one sum would pass the largest float.
        radiance.x = 3.0e38;
    }
    return vec4f(radiance, distance);
}

@compute @workgroup_size(${FIXTURE_WORKGROUP_SIZE})
fn trace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = id.y * workgroups.x * ${FIXTURE_WORKGROUP_SIZE}u + id.x;
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    if (fixture.kind == ${FIXTURE_KIND.uniform}u) {
        store(lane, bare(fixture.first));
    } else if (fixture.kind == ${FIXTURE_KIND.split}u) {
        store(lane, bare(select(fixture.second, fixture.first, rays[lane].direction.x > 0.0)));
    } else if (fixture.kind == ${FIXTURE_KIND.gradient}u) {
        // first: base, then the slope along x, y and z. second: the cell size, and in w the hit distance.
        let centre = (floor(rays[lane].origin / fixture.second.x) + 0.5) * fixture.second.x;
        let grey = fixture.first.x + dot(fixture.first.yzw, centre);
        store(lane, bare(vec4f(vec3f(grey), fixture.second.w)));
    } else if (fixture.kind == ${FIXTURE_KIND.directional}u) {
        // first: base, then the vector the sky brightens towards. A miss.
        store(lane, bare(vec4f(vec3f(fixture.first.x + dot(fixture.first.yzw, rays[lane].direction)), -1.0)));
    } else if (fixture.kind == ${FIXTURE_KIND.surfaces}u) {
        // first: base, then the vector the light brightens towards. second: the albedo, and in w the distance.
        let direction = rays[lane].direction;
        let radiance = vec3f(fixture.first.x + dot(fixture.first.yzw, direction));
        // seed: 1 when rays that point more up than sideways miss, and rays mostly along +x get a
        // distance that is not a number.
        var distance = fixture.second.w;
        if (fixture.seed == 1u && direction.y > 0.75) {
            distance = -1.0;
        } else if (fixture.seed == 1u && direction.x > 0.75) {
            // Made from the seed, which is 1 here: WGSL refuses a constant that is not a number.
            distance = bitcast<f32>(0x7fbfffffu + fixture.seed);
        }
        store(lane, SplitRcResult(radiance, distance, -direction, splitRcPackAlbedo(fixture.second.xyz)));
    } else {
        store(lane, bare(mixedResult(lane)));
    }
}
`;
}

/** A transport that traces nothing: it writes each ray's result from the rule last set. */
export class FixtureTransport implements SplitRcTransport {
    /** Rays passed to the last `encode`, to check the job the solver hands over. */
    lastJobCount = 0;

    private constructor(
        private readonly device: GPUDevice,
        private readonly pipeline: GPUComputePipeline,
        private readonly constants: GPUBuffer,
    ) {}

    static async create(device: GPUDevice, settings: SplitRcSettings): Promise<FixtureTransport> {
        const pipeline = await device.createComputePipelineAsync({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: fixtureWgsl(settings) }), entryPoint: 'trace' },
        });
        const constants = device.createBuffer({ size: FIXTURE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        return new FixtureTransport(device, pipeline, constants);
    }

    set(rule: FixtureRule): void {
        const data = new ArrayBuffer(FIXTURE_BYTES);
        const words = new Uint32Array(data);
        const floats = new Float32Array(data);
        words[0] = FIXTURE_KIND[rule.kind];
        if (rule.kind === 'uniform') floats.set(rule.result, 4);
        if (rule.kind === 'split') {
            floats.set(rule.towardsX, 4);
            floats.set(rule.away, 8);
        }
        if (rule.kind === 'gradient') {
            floats.set([rule.base, ...rule.slope], 4);
            floats.set([rule.cellSize, 0, 0, rule.distance], 8);
        }
        if (rule.kind === 'directional') floats.set([rule.base, ...rule.towards], 4);
        if (rule.kind === 'surfaces') {
            floats.set([rule.base, ...rule.towards], 4);
            floats.set([...rule.albedo, rule.distance], 8);
            words[1] = rule.missesUpward ? 1 : 0;
        }
        if (rule.kind === 'mixed') {
            words[1] = rule.seed;
            words[2] = rule.absurdRays ? 1 : 0;
        }
        this.device.queue.writeBuffer(this.constants, 0, data);
    }

    beginFrame(): void {}

    encode(encoder: GPUCommandEncoder, job: SplitRcRayJob): void {
        this.lastJobCount = job.count;
        const group = this.device.createBindGroup({
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: job.rays } },
                { binding: 1, resource: { buffer: job.results } },
                { binding: 2, resource: { buffer: this.constants } },
            ],
        });
        const pass = encoder.beginComputePass({ label: 'fixture transport' });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(...linearDispatch(job.count, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    dispose(): void {
        this.constants.destroy();
    }
}
