import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import type { DirtyRegion, SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';

/**
 * Separate history for emitters whose first segment is evaluated outside GI-1.
 * The world cache still needs both ends of a move to update reflected light.
 * Identify the dedicated geometry by slot even at zero radiance so lit and
 * dark controls exercise the same history. Unattributed changes stay intact.
 */
export function splitEmitterMotion(changes: SceneChanges, slots?: ReadonlySet<number>, margin = 0): { changes: SceneChanges; world: readonly Aabb[] } {
    const world: Aabb[] = [];
    if (!slots?.size || !changes.regions.length) return { changes, world };
    if (!Number.isFinite(margin) || margin < 0) throw new RangeError('@pmndrs/gi: emitter motion margin must be finite and nonnegative');
    const regions: DirtyRegion[] = [];
    const boundsBySlot = new Map<number, number>();
    for (const region of changes.regions) {
        if (region.reason !== 'geometry' || region.instance === undefined || !slots.has(region.instance)) {
            regions.push(region);
        } else if (region.moved === undefined) {
            // Preserve local geometry resets for creation or visibility changes.
            regions.push({ ...region, emits: false });
        } else {
            // Match the soft SHaRC update footprint used by receiverChanges.
            const { min, max } = region.bounds;
            const r = Math.min(margin, 3 * Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]));
            const index = boundsBySlot.get(region.instance);
            const box: Aabb = { min: [min[0] - r, min[1] - r, min[2] - r], max: [max[0] + r, max[1] + r, max[2] + r] };
            if (index === undefined) {
                boundsBySlot.set(region.instance, world.length);
                world.push(box);
            } else {
                const before = world[index];
                const lo = (i: number) => Math.min(before.min[i], box.min[i]);
                const hi = (i: number) => Math.max(before.max[i], box.max[i]);
                // Combine overlapping old/new bounds. Avoid sweeping across
                // unrelated rooms when a source teleports.
                if ([0, 1, 2].every(i => box.min[i] <= before.max[i] && before.min[i] <= box.max[i])) {
                    world[index] = { min: [lo(0), lo(1), lo(2)], max: [hi(0), hi(1), hi(2)] };
                } else world.push(box);
            }
        }
    }
    return { changes: { ...changes, regions }, world };
}
