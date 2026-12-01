/**
 * The surface light lookup (pmndrs/gi#151): a second way for one technique to
 * read another's light, beside the bounce source (`GIPlatform.setFallback`,
 * {@link BounceSource}).
 *
 * The two answer different questions:
 * - a **bounce source** is a shading module: irradiance arriving at a point,
 *   read through textures, samplers and `vec4f` uniforms, so a renderer's
 *   fragment shader can read it too;
 * - a **surface light lookup** answers "what indirect light does this surface
 *   reflect toward me?" at a ray's hit, from the provider's own GPU buffers,
 *   in a compute kernel. A technique that traces rays and lights its hits
 *   directly itself (the direct light from lights and the sky) adds this to
 *   get every later bounce without tracing them.
 *
 * A host names the provider with `GIPlatform.setSurfaceLightSource(consumer,
 * provider)`. The platform then encodes the provider before the consumer
 * (in `prepare`, `encode` and `encodeScreen`), and the consumer reads the
 * provider's lookup from `TechniqueContext.surfaceLight`.
 */

import type { RequiredLimits } from './platform';

/**
 * A provider's surface light lookup: WGSL, the bind group layout entries it
 * declares, and a way to make the bind group for them.
 *
 * The WGSL function, always this name and signature (a kernel binds one
 * provider, so the name is fixed, unlike a shading module's entry points,
 * which each technique names itself so two fit in one shader):
 *
 * ```wgsl
 * // The indirect light leaving the surface at `position` toward -`direction`: the light that
 * // reached the surface after bouncing off at least one other surface, reflected by it, as
 * // outgoing radiance already multiplied by the surface's colour (albedo), in rgb. Not the
 * // surface's own emission, and not the light reaching it straight from lights and the sky:
 * // the consumer lights its hits directly itself, so adding those again would count them twice.
 * // In w, a weight from 0 to 1: how far to trust rgb. 0 means "I don't know" (no data for
 * // this surface yet, or none at all): rgb is then 0 and the consumer uses its own estimate.
 * fn giSurfaceLight(position: vec3f, normal: vec3f, direction: vec3f) -> vec4f
 * ```
 *
 * - `position`: a world-space point on a surface, in metres (a ray's hit).
 * - `normal`: the surface's unit normal there, on the side the ray arrived
 *   from. A provider whose data doesn't depend on it ignores it.
 * - `direction`: the unit direction of the ray that found the surface, from
 *   the viewer toward `position`. The answer is the light leaving toward
 *   `-direction`. A provider that keys its data by the arriving direction
 *   needs it (the radiance cache's hash grid files a hit under the ray's
 *   direction as well as its position, so a lookup without it would find few
 *   cells); for the platform's diffuse materials the light itself doesn't
 *   depend on it.
 *
 * How a consumer uses it:
 * 1. Include `code(group)` in its kernel's WGSL, `group` one of its own
 *    groups (1 to 3; the kernel builder's group 0 is the platform's).
 * 2. Pass `{ entries }` as that group's layout descriptor
 *    (`ComputeKernelOptions.ownGroups`), so the kernel builder counts the
 *    entries' storage buffers with the rest of the kernel's against
 *    `maxStorageBuffersPerShaderStage` (and throws `GILimitError` before
 *    compiling if they don't fit). The entries may include storage buffers,
 *    read-write ones too (a provider may write while it reads: the radiance
 *    cache marks the cells read so it keeps them).
 * 3. Bind `createBindGroup(layout)` at that group, `layout` the kernel's
 *    layout for it.
 *
 * Its buffers may be larger than WebGPU's default binding size (the radiance
 * cache's are hundreds of megabytes). `limits` says what a pipeline binding
 * them needs. The provider's `prepare` has already checked the device has it
 * (its own kernels bind the same buffers), so a consumer prepared after it
 * needs to request nothing more; `limits` is there for its own messages and
 * for hosts sizing a device.
 *
 * Only compute stages see the entries (`visibility` is `COMPUTE`).
 *
 * Every name `code` declares at module scope is the provider's: the
 * consumer's own names must differ (keep them to the consumer's prefix, as
 * the shading module's rule asks, and the two never meet).
 *
 * A lookup belongs to one `prepare` of its provider. The provider makes a new
 * object whenever its code or buffers change (each `prepare`), so a consumer
 * compares the object it built its kernel and bind group from with
 * `TechniqueContext.surfaceLight` and rebuilds when they differ. The
 * platform prepares the provider before the consumer, so a consumer that
 * builds in its own `prepare` sees the new one.
 */
export interface SurfaceLightLookup {
    /** WGSL defining `giSurfaceLight` (above), with its bindings declared in `group`. */
    code(group: number): string;
    /** The layout entries of that group, for the consumer's layout descriptor (and its storage-buffer count). */
    readonly entries: readonly GPUBindGroupLayoutEntry[];
    /** A bind group of the provider's resources, for a layout made from {@link entries}. */
    createBindGroup(layout: GPUBindGroupLayout): GPUBindGroup;
    /**
     * Device limits a pipeline that binds {@link entries} needs above
     * WebGPU's defaults: `maxStorageBufferBindingSize`, the largest storage
     * binding's bytes. Empty when the defaults suffice.
     */
    readonly limits: RequiredLimits;
}
