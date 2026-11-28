/**
 * The lanes' records (`SplitRcLane` in `split/transport.ts`) read back on
 * the CPU, for the Split RC GPU pages and the transport pages.
 *
 * A record is a ray's result followed by the lane's source. The pages check
 * results and sources one lane at a time, so the records are split into a
 * source a lane and a result a lane, the results packed `RESULT_BYTES` apart:
 * a result's fields are then at `lane * RESULT_BYTES / 4 + RESULT_FLOAT.*`.
 */

import { LANE_BYTES, LANE_WORD, RESULT_BYTES } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { readBuffer } from './util.ts';

export interface LaneData {
    /** Each lane's source: the pixel its ray starts at, the key of its hit's probe, or `NO_RAY`. */
    sources: Uint32Array;
    /** Each lane's result, packed `RESULT_BYTES` apart, as floats and as the same bits in words. */
    results: Float32Array;
    resultWords: Uint32Array;
}

const laneWords = LANE_BYTES / 4;
const resultWords = RESULT_BYTES / 4;

/** Splits read-back lane records into their sources and their results. */
export function splitLanes(data: ArrayBuffer): LaneData {
    const words = new Uint32Array(data);
    const lanes = Math.floor(words.length / laneWords);
    const sources = new Uint32Array(lanes);
    // Copied as words, so a result that is not a number keeps its exact bits.
    const results = new Uint32Array(lanes * resultWords);
    for (let lane = 0; lane < lanes; lane++) {
        const record = lane * laneWords;
        sources[lane] = words[record + LANE_WORD.source];
        results.set(words.subarray(record + LANE_WORD.result, record + LANE_WORD.result + resultWords), lane * resultWords);
    }
    return { sources, results: new Float32Array(results.buffer), resultWords: results };
}

/** Reads a buffer of lane records back and splits it (`splitLanes`). */
export async function readLanes(device: GPUDevice, lanes: GPUBuffer): Promise<LaneData> {
    return splitLanes(await readBuffer(device, lanes));
}
