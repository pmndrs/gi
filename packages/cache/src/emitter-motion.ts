import { compactReceivers } from './compact-receivers.ts';
import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import type { DirtyRegion, SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';

/**
 * Separate history for emitters whose first segment is evaluated outside GI-1.
 * The world cache still needs both ends of a move to update reflected light.
 * Identify the dedicated geometry by slot even at zero radiance so lit and
 * dark controls exercise the same history. Unattributed changes stay intact.
 */
export function splitEmitterMotion(
    changes: SceneChanges,
    slots?: ReadonlySet<number>,
    margin = 0,
    reach?: number,
    travelLimit?: number,
): { changes: SceneChanges; world: readonly Aabb[] } {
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
            const expansion = reach ?? Math.min(margin, 3 * Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]));
            // A small displacement rarely explains a large change far away.
            // Limit only the probe response. SHaRC keeps the full reach.
            const r = travelLimit === undefined ? expansion : Math.min(expansion, travelLimit * region.moved);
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
                if ([0, 1, 2].every((i) => box.min[i] <= before.max[i] && before.min[i] <= box.max[i])) {
                    world[index] = { min: [lo(0), lo(1), lo(2)], max: [hi(0), hi(1), hi(2)] };
                } else world.push(box);
            }
        }
    }
    return { changes: { ...changes, regions }, world };
}

/** Omitted duration keeps the shared lifetime. Overriding it only affects
 * the separate, travel-limited screen-probe footprints. */
export function probeMotionOptions(
    world: { reach: number; frames: number } | undefined,
    gate: { frames?: number } | undefined,
) {
    if (!gate || !world) return undefined;
    if (gate.frames === undefined) return world;
    if (!Number.isSafeInteger(gate.frames) || gate.frames < 1) throw new RangeError('@pmndrs/gi: emitterDirectionGate.frames must be a positive integer');
    return { reach: world.reach, frames: gate.frames };
}

/** Keep a bounded set of recent world-space footprints, independent of camera cuts.
 * Compact each fresh set once. Never feed a union of old and new boxes back into
 * history, which would carry old locations along with a moving light indefinitely.
 */
export class EmitterMotionWindow {
    private recent: { box: Aabb; until: number }[] = [];
    private lastFrame = -1;
    private reach = 0;
    private frames = 0;

    clear() {
        this.recent.length = 0;
        this.lastFrame = -1;
    }

    update(
        current: readonly Aabb[],
        frame: number,
        options: { reach: number; frames: number; minNewWeight?: number } | undefined,
        budget: number,
    ): readonly Aabb[] {
        if (!options) {
            if (this.lastFrame !== -1) this.clear();
            return current;
        }
        const { reach, frames, minNewWeight = 0.25 } = options;
        if (!(Number.isFinite(reach) && reach >= 0 && Number.isSafeInteger(frames) && frames >= 1 && minNewWeight >= 0.25 && minNewWeight <= 1)) {
            throw new RangeError('@pmndrs/gi: invalid emitter motion window');
        }
        if (frame < this.lastFrame || this.reach !== reach || this.frames !== frames) this.clear();
        this.lastFrame = frame;
        this.reach = reach;
        this.frames = frames;
        if (frames === 1) return current;
        const live = compactReceivers([], current, budget).map((box) => ({ box, until: frame + frames }));
        for (const entry of this.recent) {
            if (live.length >= 2 * budget) break;
            if (entry.until <= frame) continue;
            // Coalesce sub-footprint motion without expanding a fresh box or its lifetime.
            const { min, max } = entry.box;
            const nearby = live.some(({ box }) => {
                for (let i = 0; i < 3; i++) {
                    const tolerance = (max[i] - min[i]) / 8;
                    if (Math.abs(min[i] - box.min[i]) > tolerance || Math.abs(max[i] - box.max[i]) > tolerance) return false;
                }
                return true;
            });
            if (!nearby) live.push(entry);
        }
        this.recent = live;
        return live.map((entry) => entry.box);
    }
}
