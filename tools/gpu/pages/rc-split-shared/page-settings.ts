/**
 * Settings the Split RC pages with known answers run under besides their
 * own, from the environment, so one page checks its answers under each:
 *
 * - `VITE_SPLIT_RC_DIRECTION_FRAME=diagonal` lays the directions out with
 *   their pole on world (1, 1, 1) (the solver's `directionFrame`); left out,
 *   `'world'`, the solver's default.
 * - `VITE_SPLIT_RC_SECONDARY_LEVELS_COARSER=1` puts second-bounce probes one
 *   level of detail coarser than their hit's instead of two (the solver's
 *   `secondaryLevelsCoarser`); left out, the solver's default.
 *
 * Each page's CPU model reads the frame and the level from the settings its
 * solver or store resolved, never from here, so the two cannot disagree.
 */

import { DIRECTION_FRAMES, type DirectionFrame } from '../../../../packages/radiance-cascades/src/directions.ts';
import { DEFAULT_SPLIT_RC_SETTINGS, MAX_SECONDARY_LEVELS_COARSER, type SplitRcSettings } from '../../../../packages/radiance-cascades/src/settings.ts';

function environment(name: string): string | undefined {
    const value = (import.meta.env as Record<string, unknown>)[name];
    return value === undefined || value === '' ? undefined : String(value);
}

/** The direction frame the pages run under. */
export function pageDirectionFrame(): DirectionFrame {
    const asked = environment('VITE_SPLIT_RC_DIRECTION_FRAME');
    if (asked === undefined) return DEFAULT_SPLIT_RC_SETTINGS.directionFrame;
    const frame = DIRECTION_FRAMES.find((choice) => choice === asked);
    if (!frame) throw new Error(`VITE_SPLIT_RC_DIRECTION_FRAME: '${asked}' is none of ${DIRECTION_FRAMES.join(', ')}`);
    return frame;
}

/** The levels of detail second-bounce probes are coarser than their hit's, as the pages run. */
export function pageSecondaryLevelsCoarser(): number {
    const asked = environment('VITE_SPLIT_RC_SECONDARY_LEVELS_COARSER');
    if (asked === undefined) return DEFAULT_SPLIT_RC_SETTINGS.secondaryLevelsCoarser;
    const levels = Number(asked);
    if (!Number.isInteger(levels) || levels < 0 || levels > MAX_SECONDARY_LEVELS_COARSER) {
        throw new Error(`VITE_SPLIT_RC_SECONDARY_LEVELS_COARSER: '${asked}' is not an integer from 0 to ${MAX_SECONDARY_LEVELS_COARSER}`);
    }
    return levels;
}

/** A page's own settings with the environment's under them: the page's own win where both set one. */
export function withPageSettings<Settings extends Partial<SplitRcSettings>>(settings: Settings): Settings & Pick<SplitRcSettings, 'directionFrame' | 'secondaryLevelsCoarser'> {
    return { directionFrame: pageDirectionFrame(), secondaryLevelsCoarser: pageSecondaryLevelsCoarser(), ...settings };
}

/** What a page's report says it ran under. */
export function pageSettingsSummary(): string {
    return `direction frame ${pageDirectionFrame()}, second-bounce probes ${pageSecondaryLevelsCoarser()} levels coarser`;
}
