import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';

/**
 * SHaRC writes hard changes first, then ordinary motion, then the soft
 * reflected-light updates. The supplied budget already excludes hard changes.
 * On overflow partition only the indirect boxes, so a late emitter gets the
 * same coverage as an early one. A global union would wake unrelated rooms.
 */
export function compactReceivers(ordinary: readonly Aabb[], indirect: readonly Aabb[], budget: number): readonly Aabb[] {
    const free = budget - ordinary.length;
    if (!indirect.length || free <= 0) return ordinary;
    if (indirect.length <= free) return ordinary.length ? [...ordinary, ...indirect] : indirect;
    const result = [...ordinary];
    partition([...indirect], free, result);
    return result;
}

function partition(boxes: Aabb[], slots: number, result: Aabb[]) {
    if (boxes.length === slots) {
        result.push(...boxes);
        return;
    }
    if (slots === 1) {
        const min: [number, number, number] = [Infinity, Infinity, Infinity];
        const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
        for (const box of boxes) {
            for (let i = 0; i < 3; i++) {
                min[i] = Math.min(min[i], box.min[i]);
                max[i] = Math.max(max[i], box.max[i]);
            }
        }
        result.push({ min, max });
        return;
    }
    // Split along the widest range of centers. Allocate boxes in proportion
    // to slots, including odd budgets. Depth is bounded by log2(slot count).
    let axis = 0, widest = -1;
    for (let i = 0; i < 3; i++) {
        let min = Infinity, max = -Infinity;
        for (const box of boxes) {
            const center = box.min[i] + box.max[i];
            min = Math.min(min, center);
            max = Math.max(max, center);
        }
        if (max - min > widest) {
            widest = max - min;
            axis = i;
        }
    }
    boxes.sort((a, b) => (a.min[axis] + a.max[axis]) - (b.min[axis] + b.max[axis]));
    const left = Math.floor(slots / 2);
    const mid = Math.round(boxes.length * left / slots);
    partition(boxes.slice(0, mid), left, result);
    partition(boxes.slice(mid), slots - left, result);
}
