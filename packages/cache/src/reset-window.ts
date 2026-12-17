import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import type { HistoryChanges } from './screen-probe-history.ts';

// denoiser@2.1.0 Gi1Denoiser changesFor() applies its limit over the entire
// rolling window. A pair of old/new bounds per moving light can exhaust it.
const BOX_LIMIT = 16;
const volume = ({ min, max }: Aabb) => (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]);

/** Cover every changed box. Prefer adding a new box to the one it grows
 * least. Only merge into this frame's output, so old bounds can expire. */
export function compactRegions(input: readonly Aabb[]): Aabb[] {
    const boxes = input.slice(0, BOX_LIMIT);
    for (let i = BOX_LIMIT; i < input.length; i++) {
        const { min, max } = input[i];
        let best = 0,
            cost = Infinity;
        for (let j = 0; j < boxes.length; j++) {
            const b = boxes[j];
            const growth =
                (Math.max(max[0], b.max[0]) - Math.min(min[0], b.min[0])) *
                    (Math.max(max[1], b.max[1]) - Math.min(min[1], b.min[1])) *
                    (Math.max(max[2], b.max[2]) - Math.min(min[2], b.min[2])) -
                volume(b);
            if (growth < cost) {
                cost = growth;
                best = j;
                if (growth === 0) break;
            }
        }
        const b = boxes[best];
        const lo = (axis: number) => Math.min(min[axis], b.min[axis]);
        const hi = (axis: number) => Math.max(max[axis], b.max[axis]);
        boxes[best] = { min: [lo(0), lo(1), lo(2)], max: [hi(0), hi(1), hi(2)] };
    }
    return boxes;
}

export class ResetWindow {
    private frames: HistoryChanges[] = [];
    count = 0;
    global = false;
    clear() {
        this.frames.length = 0;
        this.global = false;
        this.count = 0;
    }

    push(change: HistoryChanges, compact: boolean): HistoryChanges {
        this.frames.push(change);
        if (this.frames.length > 8) this.frames.shift();
        this.count = this.frames.reduce((n, f) => n + f.boxes.length, 0);
        this.global = this.frames.some((f) => f.everything) || (!compact && this.count > BOX_LIMIT);
        if (this.global || !this.count) return { everything: this.global, boxes: [] };
        return { everything: false, boxes: compactRegions(this.frames.flatMap((f) => f.boxes)) };
    }
}
