/**
 * EX.1: the radiance cache's world-cache cells debug view
 * (`RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells`), drawn engine-free into a
 * screen-sized `rgba8unorm` image, as the other debug views are
 * (wgsl/debug.ts). For each pixel of the latest frame it rebuilds the
 * surface point from the screen's depth, asks the world cache which of its
 * cells hold that point (`WorldCache.debugCells`, debug-cells-wgsl.ts) and
 * colours it:
 *
 * - **by the cells' samples:** blue for a cell with few, through cyan, green
 *   and yellow, to red for a full one (the hash grid's sample cap, SHaRC's
 *   `minSamples`); a neutral grey where the cache has no cell there; black
 *   where the screen has no surface;
 * - **with the cell edges** at the point's own cell size, one dark pixel
 *   where the next pixel right or down falls in another cell of that size,
 *   so the cells' size by distance (their levels of detail) shows as a
 *   grid that stays about the same size on screen. Only the two axes along
 *   the surface count (all but the normal's dominant one): a wall that lies
 *   on a cell boundary plane, such as a floor at y = 0, would otherwise show
 *   rounding noise between the cells on its two sides as edges;
 * - shaded a little by how squarely the surface faces the camera, so the
 *   scene's shapes stay readable.
 *
 * Every colour is a display colour already. The cells view is a grey
 * (equal channels) only where there is no cell, and the edges and the sky
 * are their own exact values, so a test can tell them apart in the image.
 *
 * The world caches' cells are in storage buffers, which the shading module
 * can't bind (shading-module.ts), so unlike the probe views this one has no
 * `giDebugColor` side: the technique lists it as an `image` debug view.
 * The kernel is compiled at `prepare` with the rest, for the world cache
 * prepared then (so choosing the view compiles nothing), and runs only when
 * a host asks for the view.
 */

import type { TechniqueContext } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernel } from '@pmndrs/gi-core/platform/contract/wgsl';
import { FRAME_WGSL, LAYOUT, screenDepthWgsl, screenNormalWgsl, UNIFORM_ENTRY } from './wgsl/screen-probes.ts';
import type { WorldCache } from './world-cache/world-cache.ts';

export const WORLD_CACHE_CELLS_ENTRY_POINT = 'radianceCacheWorldCacheCells';

/** Pixels per workgroup side. */
const WORKGROUP_SIDE = 8;

/** The world cache's own bindings go in group 2; group 1 is the screen's. */
const CACHE_GROUP = 2;

const SCREEN_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'radiance-cache/world-cache-cells group 1',
    entries: [UNIFORM_ENTRY, LAYOUT.texture(1), LAYOUT.texture(2), LAYOUT.storageTexture(3, 'rgba8unorm')],
};

/**
 * The view's exact colours, as the image holds them (0-255 per channel), for
 * the kernel and for tests that read the image back.
 */
export const WORLD_CACHE_CELLS_COLOURS = {
    /** No surface on the screen. */
    sky: [0, 0, 0],
    /** A cell edge. */
    edge: [5, 5, 5],
} as const;

/**
 * A cell's fill (0 to 1) as a colour, before the facing shade: these stops at
 * 0, 1/4, 1/2, 3/4 and 1 (blue, cyan, green, yellow, red), mixed linearly
 * between. No stop, nor any mix of neighbouring ones, has equal channels, so
 * a cell never reads as grey.
 */
export const WORLD_CACHE_CELLS_HEAT_STOPS: readonly (readonly [number, number, number])[] = [
    [0.1, 0.2, 0.85],
    [0.05, 0.65, 0.75],
    [0.2, 0.8, 0.3],
    [0.95, 0.85, 0.15],
    [0.9, 0.2, 0.1],
];

/** The kernel: the screen's frame, depth and normals in group 1, the world cache's `debugCells` code in group 2. */
export function worldCacheCellsWgsl(cacheCode: string): string {
    const channel = (value: number): string => `${(value / 255).toFixed(6)}`;
    const colour = (rgb: readonly number[]): string => `vec3f(${rgb.map(channel).join(', ')})`;
    const heatStops = WORLD_CACHE_CELLS_HEAT_STOPS.map((stop) => `        vec3f(${stop.map((value) => value.toFixed(2)).join(', ')}),`).join('\n');
    return /* wgsl */ `
${FRAME_WGSL}
${screenDepthWgsl(1)}
${screenNormalWgsl(2)}
@group(1) @binding(3) var rcCellsImage: texture_storage_2d<rgba8unorm, write>;
${cacheCode}

const RC_CELLS_SKY: vec3f = ${colour(WORLD_CACHE_CELLS_COLOURS.sky)};
const RC_CELLS_EDGE: vec3f = ${colour(WORLD_CACHE_CELLS_COLOURS.edge)};
// A surface with no cell: grey, the one colour of the view with equal channels besides the two above.
const RC_CELLS_EMPTY: vec3f = vec3f(0.3);
// The facing shade keeps this share of the colour on a surface seen edge-on, all of it face-on.
const RC_CELLS_SHADE_FLOOR: f32 = 0.55;

// The surface point seen through the pixel's centre (Capsaicin's (did + 0.5) / g_BufferDimensions).
fn rcCellsPosition(pixel: vec2u) -> vec3f {
    let uv = (vec2f(pixel) + 0.5) / vec2f(rcFrame.bufferDimensions);
    return rcTransformPointProjection(uv, rcLoadDepth(pixel));
}

// A cell's fill (0 to 1) as a colour (WORLD_CACHE_CELLS_HEAT_STOPS): blue, cyan, green, yellow, red.
fn rcCellsHeat(fill: f32) -> vec3f {
    var stops = array<vec3f, ${WORLD_CACHE_CELLS_HEAT_STOPS.length}>(
${heatStops}
    );
    let scaled = clamp(fill, 0.0, 1.0) * ${WORLD_CACHE_CELLS_HEAT_STOPS.length - 1}.0;
    let lower = min(u32(scaled), ${WORLD_CACHE_CELLS_HEAT_STOPS.length - 2}u);
    return mix(stops[lower], stops[lower + 1u], scaled - f32(lower));
}

// The axes along a surface: all but its normal's dominant one (ties go to x, then y).
fn rcCellsTangentAxes(normal: vec3f) -> vec3<bool> {
    let a = abs(normal);
    if (a.x >= a.y && a.x >= a.z) {
        return vec3<bool>(false, true, true);
    }
    if (a.y >= a.z) {
        return vec3<bool>(true, false, true);
    }
    return vec3<bool>(true, true, false);
}

// Whether the pixel 'offset' away holds a surface in another cell of this size than 'cell', along
// the 'tangent' axes.
fn rcCellsEdgeTowards(pixel: vec2u, offset: vec2u, cell: vec3f, cellSize: f32, tangent: vec3<bool>) -> bool {
    let neighbour = pixel + offset;
    if (any(neighbour >= rcFrame.bufferDimensions) || rcIsSkyPixel(neighbour)) {
        return false;
    }
    return any((floor(rcCellsPosition(neighbour) / cellSize) != cell) & tangent);
}

@compute @workgroup_size(${WORKGROUP_SIDE}, ${WORKGROUP_SIDE})
fn ${WORLD_CACHE_CELLS_ENTRY_POINT}(@builtin(global_invocation_id) id: vec3u) {
    let pixel = id.xy;
    if (any(pixel >= rcFrame.bufferDimensions)) {
        return;
    }
    if (rcIsSkyPixel(pixel)) {
        textureStore(rcCellsImage, pixel, vec4f(RC_CELLS_SKY, 1.0));
        return;
    }
    let position = rcCellsPosition(pixel);
    let normal = rcLoadNormal(pixel);
    let cells = worldCacheDebugCells(position, normal);
    let cell = floor(position / cells.cellSize);
    let tangent = rcCellsTangentAxes(normal);
    var colour: vec3f;
    if (rcCellsEdgeTowards(pixel, vec2u(1u, 0u), cell, cells.cellSize, tangent) || rcCellsEdgeTowards(pixel, vec2u(0u, 1u), cell, cells.cellSize, tangent)) {
        colour = RC_CELLS_EDGE;
    } else {
        let base = select(RC_CELLS_EMPTY, rcCellsHeat(cells.fill), cells.found > 0u);
        let facing = abs(dot(normal, normalize(position - rcFrame.eye)));
        colour = base * mix(RC_CELLS_SHADE_FLOOR, 1.0, facing);
    }
    textureStore(rcCellsImage, pixel, vec4f(colour, 1.0));
}
`;
}

/** What the view reads of the latest frame: the technique's frame uniforms (`RcFrame`) and the host's screen. */
export interface WorldCacheCellsScreen {
    readonly frameUniforms: GPUBuffer;
    readonly depth: GPUTexture;
    readonly normal: GPUTexture;
    readonly width: number;
    readonly height: number;
}

/** The cells view's kernel for one prepared world cache. */
export class WorldCacheCellsView {
    private constructor(
        private readonly device: GPUDevice,
        /** The cache the kernel was built for: a new `prepare` makes a new view. */
        readonly cache: WorldCache,
        private readonly kernel: ComputeKernel,
        private readonly cacheGroup: GPUBindGroup,
    ) {}

    /** Compiles the kernel for `cache`; null when the cache offers no `debugCells`. */
    static async create(context: Pick<TechniqueContext, 'device' | 'kernels'>, cache: WorldCache): Promise<WorldCacheCellsView | null> {
        const read = cache.debugCells;
        if (!read) return null;
        const kernel = await context.kernels.computeKernel({
            label: 'radiance-cache/world-cache-cells',
            // None of the platform's modules: the kernel reads only the screen and the cache.
            modules: [],
            code: worldCacheCellsWgsl(read.code(CACHE_GROUP)),
            entryPoint: WORLD_CACHE_CELLS_ENTRY_POINT,
            ownGroups: [SCREEN_GROUP, { label: `radiance-cache/world-cache-cells group ${CACHE_GROUP} (${cache.id})`, entries: [...read.entries] }],
        });
        return new WorldCacheCellsView(context.device, cache, kernel, read.createBindGroup(kernel.ownLayouts[CACHE_GROUP - 1]));
    }

    /** Records the view of the latest frame into `target` (`rgba8unorm`, `STORAGE_BINDING`, at least the screen's size). */
    encode(encoder: GPUCommandEncoder, screen: WorldCacheCellsScreen, target: GPUTexture): void {
        const group = this.device.createBindGroup({
            label: 'radiance-cache/world-cache-cells',
            layout: this.kernel.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: screen.frameUniforms } },
                { binding: 1, resource: screenTextureView(screen.depth) },
                { binding: 2, resource: screenTextureView(screen.normal) },
                { binding: 3, resource: target.createView({ baseMipLevel: 0, mipLevelCount: 1 }) },
            ],
        });
        const pass = encoder.beginComputePass({ label: 'radiance-cache/world-cache-cells' });
        this.kernel.bind(pass);
        pass.setBindGroup(1, group);
        pass.setBindGroup(CACHE_GROUP, this.cacheGroup);
        pass.dispatchWorkgroups(Math.ceil(screen.width / WORKGROUP_SIDE), Math.ceil(screen.height / WORKGROUP_SIDE));
        pass.end();
    }
}

/** A screen texture as the kernel reads it: a depth format through its depth aspect. */
function screenTextureView(texture: GPUTexture): GPUTextureView {
    const isDepth = texture.format.startsWith('depth');
    return texture.createView({ aspect: isDepth ? 'depth-only' : 'all', baseMipLevel: 0, mipLevelCount: 1 });
}
