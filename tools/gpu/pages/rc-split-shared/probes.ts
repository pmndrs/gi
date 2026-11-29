/**
 * What the Split RC GPU pages share for probes: test screens, the probes a
 * frame should hold by the CPU functions, the store's state read back from
 * the GPU, and scenes.
 */

import {
    EMPTY_KEY,
    hashKey,
    KEY_OFFSET,
    keyOf,
    levelIndex,
    levelsOf,
    parentCell,
    surfaceCell,
} from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/cells.ts';
import type { Vec3 } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/directions.ts';
import type { SplitRcProbes, SplitRcScreen } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/probes.ts';
import { probeSpacing, type SplitRcSettings } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/settings.ts';
import {
    COUNTER,
    countersPerFrame,
    MAX_TABLE_STEPS,
    NO_SLOT,
    PROBE_BYTES,
    PROBE_LEVEL_BITS,
    PROBE_WORD,
    type SplitRcStorageRange,
} from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/probes.ts';
import { assert } from '../../client.ts';
import { readBuffer, seededRandom } from './util.ts';

/** A pixel's surface, or null for the background. */
export type Pixel = { position: Vec3; normal: Vec3 } | null;

/** A probe the frame should have: its cell in its cascade, and its level of detail. */
export interface Probe {
    cell: [number, number, number];
    level: number;
}

/** Probes by key. */
export type ProbeSet = Map<number, Probe>;

// ---------------------------------------------------------------------------
// The screen
// ---------------------------------------------------------------------------

/** Position and normal textures a test writes its pixels to. */
export class TestScreen {
    readonly screen: SplitRcScreen;
    private readonly textures: GPUTexture[];

    constructor(private readonly device: GPUDevice, readonly width: number, readonly height: number) {
        const create = () =>
            device.createTexture({ size: [width, height], format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        this.textures = [create(), create()];
        this.screen = { worldPosition: this.textures[0].createView(), worldNormal: this.textures[1].createView(), width, height };
    }

    /** Writes the pixels, row by row. Missing pixels are background. */
    write(pixels: readonly Pixel[]): void {
        assert(pixels.length <= this.width * this.height, 'more pixels than the screen holds');
        const positions = new Float32Array(this.width * this.height * 4);
        const normals = new Float32Array(this.width * this.height * 4);
        pixels.forEach((pixel, index) => {
            if (!pixel) return;
            positions.set([...pixel.position, 1], index * 4);
            normals.set(pixel.normal, index * 4);
        });
        const layout = { bytesPerRow: this.width * 16 };
        this.device.queue.writeTexture({ texture: this.textures[0] }, positions, layout, [this.width, this.height]);
        this.device.queue.writeTexture({ texture: this.textures[1] }, normals, layout, [this.width, this.height]);
    }

    destroy(): void {
        for (const texture of this.textures) texture.destroy();
    }
}

/** A position as the texture's 32-bit floats hold it, so the CPU computes from what the GPU reads. */
export function asFloats(position: readonly number[]): Vec3 {
    return [Math.fround(position[0]), Math.fround(position[1]), Math.fround(position[2])];
}

/** Distance from the nearest whole number. */
export function toInteger(value: number): number {
    return Math.abs(value - Math.round(value));
}

/**
 * Whether the GPU's 32-bit floats and the CPU's 64-bit ones could disagree on
 * a surface's levels or cells: it is within a rounding step of a level's
 * edge, the start of a blend, or a cell face. Such pixels are left out of
 * the screens (`rc-split-math` counts how rare they are).
 */
export function isAmbiguous(settings: SplitRcSettings, surface: NonNullable<Pixel>, camera: Vec3): boolean {
    const index = levelIndex(settings, surface.position, camera);
    if (toInteger(index) < 1e-3 || toInteger(index + Math.log2(settings.blendingRadius)) < 1e-3) return true;
    return levelsOf(settings, surface.position, camera).some(({ level, weight }) => {
        if (weight <= 0) return false;
        const spacing = probeSpacing(settings, level, 0);
        return surface.position.some((coordinate, axis) => toInteger((coordinate + surface.normal[axis] * spacing * KEY_OFFSET) / spacing) < 0.02);
    });
}

// ---------------------------------------------------------------------------
// What a frame should hold, from the CPU functions
// ---------------------------------------------------------------------------

/** The first-cascade probes the pixels ask for. */
export function pixelProbes(settings: SplitRcSettings, pixels: readonly Pixel[], camera: Vec3): ProbeSet {
    const probes: ProbeSet = new Map();
    for (const pixel of pixels) {
        if (!pixel) continue;
        for (const { level, weight } of levelsOf(settings, pixel.position, camera)) {
            if (weight <= 0) continue;
            const cell = surfaceCell(settings, pixel.position, pixel.normal, level, 0);
            probes.set(keyOf(cell, level), { cell, level });
        }
    }
    return probes;
}

/** The probes of the next cascade that a cascade's probes ask for: the cells around them. */
export function parentProbes(probes: ProbeSet): ProbeSet {
    const parents: ProbeSet = new Map();
    for (const { cell, level } of probes.values()) {
        const parent = parentCell(cell);
        parents.set(keyOf(parent, level), { cell: parent, level });
    }
    return parents;
}

// ---------------------------------------------------------------------------
// What a frame holds, read back from the GPU
// ---------------------------------------------------------------------------

export interface ProbeRecord extends Probe {
    born: number;
    alive: number;
    expiry: number;
    /** The rays the probe has seen (a float; the deposit passes write it). */
    raysSeen: number;
    /** Of those, the rays deposited into it this frame: a whole number, counted beside its level. */
    frameRays: number;
}

export interface CascadeState {
    /** This frame's table of the cascade, entry by entry. */
    tableKeys: Uint32Array;
    tableSlots: Uint32Array;
    /** The cascade's whole share of the free list. Its first `counters.free` entries count. */
    freeList: Uint32Array;
    counters: Record<keyof typeof COUNTER, number>;
    record(slot: number): ProbeRecord;
}

export interface StoreState {
    frame: number;
    cascades: CascadeState[];
}

export async function readState(device: GPUDevice, store: SplitRcProbes): Promise<StoreState> {
    const { buffers, layout, frame, storageLayout } = store;
    // The storage is one buffer of words; each part is a range of it (probeStorageLayout).
    const words = new Uint32Array(await readBuffer(device, buffers.storage));
    const range = ({ start, words: length }: SplitRcStorageRange) => words.subarray(start, start + length);
    const [keys, slots, probes, free, counters] = [
        storageLayout.tableKeys,
        storageLayout.tableSlots,
        storageLayout.probes,
        storageLayout.freeList,
        storageLayout.counters,
    ].map(range);
    const signedProbes = new Int32Array(probes.buffer, probes.byteOffset, probes.length);
    const floatProbes = new Float32Array(probes.buffer, probes.byteOffset, probes.length);
    const probeWords = PROBE_BYTES / 4;
    // A frame's tables and counters are at the half its number's lowest bit names.
    const half = frame & 1;
    const cascadeCount = layout.cascades.length;
    return {
        frame,
        cascades: layout.cascades.map(({ tableOffset, tableSize, slotOffset, capacity }, cascade) => {
            const tableStart = half * layout.tableEntries + tableOffset;
            const counter = (kind: number) => counters[half * countersPerFrame(layout) + kind * cascadeCount + cascade];
            return {
                tableKeys: keys.subarray(tableStart, tableStart + tableSize),
                tableSlots: slots.subarray(tableStart, tableStart + tableSize),
                freeList: free.subarray(slotOffset, slotOffset + capacity),
                counters: {
                    probes: counter(COUNTER.probes),
                    requested: counter(COUNTER.requested),
                    free: counter(COUNTER.free),
                    unassigned: counter(COUNTER.unassigned),
                    refused: counter(COUNTER.refused),
                },
                record(slot: number): ProbeRecord {
                    const base = (slotOffset + slot) * probeWords;
                    // The level and this frame's count of rays share a word (PROBE_LEVEL_BITS).
                    const levelAndFrameRays = probes[base + PROBE_WORD.levelAndFrameRays];
                    return {
                        cell: [signedProbes[base + PROBE_WORD.cell], signedProbes[base + PROBE_WORD.cell + 1], signedProbes[base + PROBE_WORD.cell + 2]],
                        level: levelAndFrameRays & ((1 << PROBE_LEVEL_BITS) - 1),
                        born: probes[base + PROBE_WORD.born],
                        alive: probes[base + PROBE_WORD.alive],
                        expiry: probes[base + PROBE_WORD.expiry],
                        // The rays of the frames before, and this frame's.
                        raysSeen: floatProbes[base + PROBE_WORD.raysSeen] + (levelAndFrameRays >>> PROBE_LEVEL_BITS),
                        frameRays: levelAndFrameRays >>> PROBE_LEVEL_BITS,
                    };
                },
            };
        }),
    };
}

/** The table entry a lookup of a key ends at, walking as the shader does, or -1. */
export function findEntry(tableKeys: Uint32Array, key: number): number {
    const mask = tableKeys.length - 1;
    let entry = hashKey(key) & mask;
    for (let step = 0; step < MAX_TABLE_STEPS; step++) {
        if (tableKeys[entry] === key) return entry;
        if (tableKeys[entry] === EMPTY_KEY) return -1;
        entry = (entry + 1) & mask;
    }
    return -1;
}

/** The slot of each key in a cascade's table that has one. */
export function slotsByKey(state: CascadeState): Map<number, number> {
    const slots = new Map<number, number>();
    state.tableKeys.forEach((key, entry) => {
        if (key !== EMPTY_KEY && state.tableSlots[entry] !== NO_SLOT) slots.set(key, state.tableSlots[entry]);
    });
    return slots;
}

/** Rebuilds the tables for a screen and reads the result back. */
export async function frame(device: GPUDevice, store: SplitRcProbes, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3): Promise<StoreState> {
    screen.write(pixels);
    const encoder = device.createCommandEncoder();
    store.rebuild(encoder, screen.screen, camera);
    device.queue.submit([encoder.finish()]);
    return readState(device, store);
}

// ---------------------------------------------------------------------------
// The scenes
// ---------------------------------------------------------------------------

/**
 * A floor and a tilted wall around `anchor`, a pixel per surface point,
 * 0.17 m apart, with one pixel in thirteen left as background. From a camera
 * near the anchor the floor spans four levels of detail.
 */
export function roomSurfaces(anchor: Vec3, width: number, height: number): Pixel[] {
    const random = seededRandom(7);
    const floorRows = Math.floor(height * 0.75);
    const wallNormal = asFloats([0.3 / 1.0247, 0.2 / 1.0247, -0.959 / 1.0247]);
    const pixels: Pixel[] = [];
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            if ((x + 3 * y) % 13 === 0) {
                pixels.push(null);
                continue;
            }
            const across = anchor[0] + (x - width / 2 + 0.5) * 0.17 + (random() - 0.5) * 0.05;
            if (y < floorRows) {
                const along = anchor[2] + (y - floorRows / 2 + 0.5) * 0.17 + (random() - 0.5) * 0.05;
                pixels.push({ position: asFloats([across, 0.013, along]), normal: [0, 1, 0] });
            } else {
                pixels.push({ position: asFloats([across, 0.05 + (y - floorRows) * 0.19, anchor[2] + 3.37]), normal: wallNormal });
            }
        }
    }
    return pixels;
}

/** The surfaces as a camera's screen: those the GPU and CPU could key differently become background. */
export function seenFrom(settings: SplitRcSettings, surfaces: readonly Pixel[], camera: Vec3): Pixel[] {
    return surfaces.map((surface) => (surface && !isAmbiguous(settings, surface, camera) ? surface : null));
}

/** A block of `columns` × `rows` first-cascade cells of a floor, a pixel at the middle of each. */
export function floorCells(settings: SplitRcSettings, corner: Vec3, columns: number, rows: number): Pixel[] {
    const pixels: Pixel[] = [];
    for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
            pixels.push({
                position: asFloats([corner[0] + (column + 0.5) * settings.spacing, corner[1] + settings.spacing * 0.1, corner[2] + (row + 0.5) * settings.spacing]),
                normal: [0, 1, 0],
            });
        }
    }
    return pixels;
}

export function countWhere<T>(items: Iterable<T>, predicate: (item: T) => boolean): number {
    let count = 0;
    for (const item of items) if (predicate(item)) count += 1;
    return count;
}
