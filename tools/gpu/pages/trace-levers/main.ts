/**
 * Step E's trace levers (pmndrs/gi#99), timed: see ../trace-bench/levers-bench.ts.
 *
 * `VITE_TRACE_LEVERS_SCENES` (default `sponza,bistro-interior`) and
 * `VITE_TRACE_LEVERS_ONLY` (default every comparison: `quantized-nodes`,
 * `ray-masks`, `finish-skipped`, `merged-statics`) narrow a run, and so does
 * `VITE_TRACE_LEVERS_MODES` (default `closest,any`: which ray sets).
 * `tools/reference/trace-levers-split.ts` uses all three for runs short enough
 * to time on a laptop GPU. `VITE_TRACE_LEVERS_ROUNDS` (default 8) sets the
 * A/B's rounds; 2 keeps both orders in a run of a few seconds' load.
 */
import { LEVER_COMPARISONS, runLeversPage, type LeverComparison } from '../trace-bench/levers-bench.ts';

function list(text: string | undefined, fallback: readonly string[]): string[] {
    const names = (text ?? '')
        .split(',')
        .map((name) => name.trim())
        .filter((name) => name !== '');
    return names.length > 0 ? names : [...fallback];
}

const scenes = list(import.meta.env.VITE_TRACE_LEVERS_SCENES as string | undefined, ['sponza', 'bistro-interior']);
const only = list(import.meta.env.VITE_TRACE_LEVERS_ONLY as string | undefined, LEVER_COMPARISONS);
const unknown = only.filter((name) => !(LEVER_COMPARISONS as readonly string[]).includes(name));
if (unknown.length > 0) throw new Error(`VITE_TRACE_LEVERS_ONLY: unknown comparison(s) ${unknown.join(', ')} (known: ${LEVER_COMPARISONS.join(', ')})`);

const MODES = ['closest', 'any'] as const;
const modes = list(import.meta.env.VITE_TRACE_LEVERS_MODES as string | undefined, MODES);
const unknownModes = modes.filter((name) => !(MODES as readonly string[]).includes(name));
if (unknownModes.length > 0) throw new Error(`VITE_TRACE_LEVERS_MODES: unknown mode(s) ${unknownModes.join(', ')} (known: ${MODES.join(', ')})`);

await runLeversPage(scenes, only as LeverComparison[], modes as (typeof MODES)[number][]);
