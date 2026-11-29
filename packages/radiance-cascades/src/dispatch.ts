/**
 * Dispatches of passes with more threads than one row of workgroups holds.
 *
 * A device allows a limited number of workgroups along each dimension
 * (65,535 by default). A pass with one thread a ray, or 64 a probe, needs
 * more at large settings, so it is dispatched as rows of workgroups and each
 * thread works out its number from its row.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';

/** Threads a workgroup of a pass dispatched with {@link linearDispatch}. */
export const LINEAR_WORKGROUP_SIZE = 64;

/**
 * Workgroups along x and y that give a pass at least `threads` threads, with
 * as few spare as the device's limit allows.
 *
 * @throws GILimitError when even a full grid of workgroups is too few.
 */
export function linearDispatch(threads: number, maxWorkgroupsPerDimension: number): [number, number] {
    const workgroups = Math.max(Math.ceil(threads / LINEAR_WORKGROUP_SIZE), 1);
    if (workgroups <= maxWorkgroupsPerDimension) return [workgroups, 1];
    const rows = Math.ceil(workgroups / maxWorkgroupsPerDimension);
    if (rows > maxWorkgroupsPerDimension) {
        throw new GILimitError('maxComputeWorkgroupsPerDimension', Math.ceil(Math.sqrt(workgroups)), maxWorkgroupsPerDimension);
    }
    return [Math.ceil(workgroups / rows), rows];
}

/**
 * The number of a thread of a pass dispatched with {@link linearDispatch}:
 * 0, 1, 2 and so on, row after row. A pass must ignore numbers past its
 * last thread, since the last row is rarely full.
 */
export const SPLIT_RC_LINEAR_DISPATCH_WGSL = /* wgsl */ `
const SPLIT_RC_LINEAR_WORKGROUP_SIZE = ${LINEAR_WORKGROUP_SIZE}u;

fn splitRcThreadNumber(id: vec3u, workgroups: vec3u) -> u32 {
    return id.y * workgroups.x * SPLIT_RC_LINEAR_WORKGROUP_SIZE + id.x;
}
`;
