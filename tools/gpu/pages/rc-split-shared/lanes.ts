/**
 * The lanes' records (`SplitRcLane` in `split/transport.ts`) read back on
 * the CPU, for the Split RC GPU pages and the transport pages.
 *
 * A record is a ray's result followed by the lane's source, and on the
 * 'in-lanes' placement (a solver made for the fused kernel) the lane's ray
 * after them (`SplitRcRayPlacement`). The pages check results, sources and
 * rays one lane at a time, so the records are split into a source a lane, a
 * result a lane packed `RESULT_BYTES` apart, and a ray a lane packed
 * `RAY_BYTES` apart: a result's fields are then at
 * `lane * RESULT_BYTES / 4 + RESULT_FLOAT.*`, a ray's at
 * `lane * RAY_BYTES / 4 + RAY_FLOAT.*`, as in the rays' own buffer.
 */

import {
    LANE_WITH_RAY_WORD,
    LANE_WORD,
    laneBytes,
    RESULT_BYTES,
    STORED_RAY_BYTES,
    type SplitRcRayPlacement,
} from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { readBuffer } from './util.ts';

export interface LaneData {
    /** Each lane's source: the pixel its ray starts at, the key of its hit's probe, or `NO_RAY`. */
    sources: Uint32Array;
    /** Each lane's result, packed `RESULT_BYTES` apart, as floats and as the same bits in words. */
    results: Float32Array;
    resultWords: Uint32Array;
    /** On the 'in-lanes' placement, each lane's ray, packed `RAY_BYTES` apart; null when the rays are a buffer of their own. */
    rays: Float32Array | null;
}

const resultWords = RESULT_BYTES / 4;
const rayWords = STORED_RAY_BYTES / 4;

/** Splits read-back lane records of a placement into their sources, their results and, if they hold them, their rays. */
export function splitLanes(data: ArrayBuffer, placement: SplitRcRayPlacement): LaneData {
    const words = new Uint32Array(data);
    const laneWords = laneBytes(placement) / 4;
    const lanes = Math.floor(words.length / laneWords);
    const sources = new Uint32Array(lanes);
    // Copied as words, so a result that is not a number keeps its exact bits.
    const results = new Uint32Array(lanes * resultWords);
    const rays = placement === 'in-lanes' ? new Uint32Array(lanes * rayWords) : null;
    for (let lane = 0; lane < lanes; lane++) {
        const record = lane * laneWords;
        sources[lane] = words[record + LANE_WORD.source];
        results.set(words.subarray(record + LANE_WORD.result, record + LANE_WORD.result + resultWords), lane * resultWords);
        rays?.set(words.subarray(record + LANE_WITH_RAY_WORD.ray, record + LANE_WITH_RAY_WORD.ray + rayWords), lane * rayWords);
    }
    return { sources, results: new Float32Array(results.buffer), resultWords: results, rays: rays ? new Float32Array(rays.buffer) : null };
}

/** Reads a buffer of lane records of a placement back and splits it (`splitLanes`). */
export async function readLanes(device: GPUDevice, lanes: GPUBuffer, placement: SplitRcRayPlacement): Promise<LaneData> {
    return splitLanes(await readBuffer(device, lanes), placement);
}
