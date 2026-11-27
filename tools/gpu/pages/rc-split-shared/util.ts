/**
 * Small helpers the Split RC GPU pages share: a seeded random number
 * generator, buffer readback, and a collector of failed comparisons.
 */

/** A seeded generator of numbers in [0, 1) (mulberry32), so a failing case can be found again. */
export function seededRandom(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
}

/** A unit vector, uniform over the sphere. */
export function randomDirection(random: () => number): [number, number, number] {
    const z = 2 * random() - 1;
    const phi = 2 * Math.PI * random();
    const r = Math.sqrt(1 - z * z);
    return [r * Math.cos(phi), r * Math.sin(phi), z];
}

/** Copies a buffer's contents to the CPU: all of it, or `byteLength` bytes from `byteOffset`. */
export async function readBuffer(device: GPUDevice, source: GPUBuffer, byteLength = source.size, byteOffset = 0): Promise<ArrayBuffer> {
    const readback = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(source, byteOffset, readback, 0, byteLength);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        return readback.getMappedRange().slice(0);
    } finally {
        readback.destroy();
    }
}

/**
 * Collects failed comparisons, so a page reports how many cases were wrong
 * and shows the first few, where one assert would stop at the first.
 */
export class Mismatches {
    private count = 0;
    private readonly first: string[] = [];

    /** Records a failure unless `condition` holds. `describe` is only called for the first few. */
    expect(condition: boolean, describe: () => string): void {
        if (condition) return;
        this.count += 1;
        if (this.first.length < 6) this.first.push(describe());
    }

    /** Throws if anything failed. */
    assertNone(what: string): void {
        if (this.count > 0) throw new Error(`${what}: ${this.count} wrong. First: ${this.first.join(' | ')}`);
    }
}
