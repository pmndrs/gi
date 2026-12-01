/**
 * Step E's trace levers (pmndrs/gi#99; `TraceLevers` in
 * packages/core/src/platform/trace/wgsl.ts) for the GPU pages, from
 * `VITE_GI_TRACE_LEVERS`: a comma-separated list of lever names. Unset or
 * empty is every lever off, the platform's default. `trace-oracle` and
 * `tlas-oracle` trace their platform variants with these levers on, so each
 * lever is checked against the CPU reference by the pages that check the
 * default:
 *
 *     VITE_GI_TRACE_LEVERS=quantized-nodes pnpm test:gpu --filter trace-oracle
 *     VITE_GI_TRACE_LEVERS=ray-masks pnpm test:gpu --filter tlas-oracle
 */

import type { TraceLevers } from '../../../../packages/core/src/platform/trace/wgsl.ts';

/** Each lever's name in `VITE_GI_TRACE_LEVERS`, and the `TraceLevers` field it turns on. */
export const TRACE_LEVER_NAMES = {
    'quantized-nodes': 'quantizedNodes',
    'ray-masks': 'rayMasks',
} as const satisfies Record<string, keyof TraceLevers>;

export type TraceLeverName = keyof typeof TRACE_LEVER_NAMES;

/** Reads a lever list (`quantized-nodes,ray-masks`); throws on a name it doesn't know, so a typo never runs the default by accident. */
export function parseTraceLevers(text: string | undefined): TraceLevers {
    const levers: { -readonly [K in keyof TraceLevers]: boolean } = {};
    for (const raw of (text ?? '').split(',')) {
        const name = raw.trim();
        if (name === '') continue;
        if (!(name in TRACE_LEVER_NAMES)) throw new Error(`VITE_GI_TRACE_LEVERS: unknown lever "${name}" (known: ${Object.keys(TRACE_LEVER_NAMES).join(', ')})`);
        levers[TRACE_LEVER_NAMES[name as TraceLeverName]] = true;
    }
    return levers;
}

/** The names of the levers that are on, for reports: `[]` when every lever is off. */
export function traceLeverNames(levers: TraceLevers): TraceLeverName[] {
    return (Object.keys(TRACE_LEVER_NAMES) as TraceLeverName[]).filter((name) => levers[TRACE_LEVER_NAMES[name]] === true);
}

/** The levers this page run asks for (`VITE_GI_TRACE_LEVERS`). */
export function pageTraceLevers(): TraceLevers {
    return parseTraceLevers(import.meta.env.VITE_GI_TRACE_LEVERS as string | undefined);
}
