/**
 * The viewer's state as a link, so a URL reproduces a view:
 *
 *   ?scene=sponza&camera=2&technique=vxgi&gi=on&wipe=lpg,vxgi&split=0.4&ev=0.5&tone=agx
 *
 * - `scene`      manifest id
 * - `camera`     bookmark number (1-based) or name; `cam=px,py,pz,tx,ty,tz,fov` is a free camera that overrides it
 * - `technique`  `ddgi` (default), `rc` (the radiance cache), `split-rc` (Split radiance cascades), `lpg` or `vxgi`
 *                (the GI technique shown when there is no wipe)
 * - `gi`         `off` (direct light only), `on` (default), or `only` (the indirect light alone)
 * - `wipe`       two techniques, `left,right`, each `none`, `ddgi`, `rc`, `split-rc`, `lpg`, `vxgi` or `cycles` (the
 *                reference image); turns the split screen on
 * - `split`      where the wipe line starts, 0 to 1
 * - `ev`, `tone` exposure in stops and the tone mapper; without `ev` the scene's own default (manifest `exposureEv`)
 * - `nav`        `orbit` or `fly`
 * - `upscale`    an upscaler quality preset; absent means off
 * - `preset`     DDGI's quality preset, `low` or `medium` (absent: `high`, the defaults); it sets the
 *                rays per probe, the tile sizes and the texture store, and the budget when the link
 *                has no `budget`. Changing it starts DDGI over
 * - `budget`     DDGI's GPU milliseconds per frame for probe updates (default: the preset's, 2 for `high`)
 * - `warmup`     `0`: DDGI starts without its warm-up, so the probes fill in live from black (for
 *                watching a saved bake load: the panel's "Load probes from a file")
 * - `probes`     `1` draws DDGI's probes as spheres coloured by state
 * - `debug`      one of DDGI's screen debug views: `gi-only`, `coverage`, `probe-states`, `gi-albedo`, or a screen input
 *                (RC1.1): `screen-depth`, `screen-normal`, `screen-velocity`, `screen-albedo`, `screen-instance`
 * - `rcdebug`    one of the radiance cache's debug views (RC2.2): `probe-atlas`, `probe-mask`, `probe-sh`,
 *                or the world cache's cells (EX.1): `world-cache-cells`
 * - `rcblend`, `rcfill`, `rccap`, ... the radiance cache's compare toggles (RC4.5), each under its
 *                registry entry's `urlName` (packages/cache/src/compare-toggles.ts),
 *                written only when it differs from ours: `rcblend=capsaicin-hysteresis&rcfill=capsaicin`
 * - `splitspacing`, `splitprobes`, `splitreach`, `splitlevels`, `splitstride`, `splitbounce`, `splitchanges`,
 *                `splitkept`, `splitdecay`, `splitheld`: Split RC's probe spacing (m), probe budget, the finest
 *                level's reach (m), levels, pixels per ray along a side, `1` for the second bounce, `1` to react
 *                to scene changes, the rays' worth of history kept after a change, the history's decay a frame,
 *                and the rays at or below which a direction is not faded (techniques/split-rc-settings.ts),
 *                written only when they differ from the defaults. Changing one starts Split RC over.
 *                For measuring, with no control: `splitsource`, `splithits`, `splitgridcell`, `splitgridcap`,
 *                and `splitgridkept` (the samples a hit grid cell a change touches keeps, 1 by default;
 *                `off` turns the grid's response off)
 * - `splitpreset` `low-memory`: Split RC's low-memory preset (12.5 cm, 8,192 probes, one ray per 4 × 4 pixels,
 *                16-bit light; pmndrs/gi#148); a Split RC setting the link also names wins over it, and a link
 *                is written with it whenever all four have the preset's values
 * - `probecolor` `history` colours DDGI's probe spheres by how settled they are, `irradiance` by each
 *                probe's own light (RTXGI's probe view) (default: by state)
 * - `atlas`      `irradiance` or `distance`: that probe atlas drawn over the picture
 * - `atlasfill`  `1`: the atlas fills the view instead of the bottom-right corner
 * - `atlasev`    extra exposure for the irradiance atlas, in stops
 * - `change`     DDGI's change-per-frame view, full colour at this many percent (`0.25`, `1` or `4`)
 * - `gitextures` `0`: GI's rays read every texture as its average colour (default on, M4's T4.4)
 * - `resting`    `off`: every DDGI probe keeps being updated; by default settled probes rest on a still
 *                scene and are only re-checked every 4 s (DV-02, issue #16; the setting `probeResting`, on by
 *                default); live, for comparing by eye
 * - `changes`    `hidden`: DDGI is handed no scene changes, as on a host that reports nothing (a review aid
 *                for `resting`); live
 * - `groups`     DDGI light groups with a layer each: `2` or `4` (absent: off)
 * - `tod`        time of day on, at `hour,day` (sun time 0 to 24, day of the year 1 to 365); it also
 *                turns DDGI's sun layer on
 * - `motion`     a motion of the scene playing (`light-sweep`, `light-step`, `door-swing`, `fly-through`...)
 * - `scenario`   one of the viewer's moving-geometry scenarios (`scenarios.ts`); a link with only
 *                `scenario` opens its scene, camera view and motion
 * - `follow`     `camera`: DDGI adds a finer volume of probes that follows the camera (T3.6)
 * - `irradiance` `10bit`: DDGI keeps its irradiance atlas in 10 bits a channel, half the memory (DV-05,
 *                issue #17), where the GPU can store it (`texture-formats-tier1`); starts DDGI over
 * - `packing`    `pool`: DDGI packs its shared probe atlas as a tile pool (the setting `atlasPacking`,
 *                `'tile-pool'`, an experiment, PR #233), which saves memory only with two volumes of
 *                different footprints (`follow=camera`); starts DDGI over
 * - `wind`       the wind strength for a swaying tree, in percent of the strongest (default 60)
 * - `textures`   how model textures are kept on the GPU: `uncompressed`, or `compressed`; absent is
 *                `all-compressed` (BC7/BC5 for every texture; GI reads the compressed mips since M4's
 *                T4.3; scene/compress-textures.ts). Read when the scene loads
 * - `reach`      metres of reach for many shadowless lights with no range (`sponza-candles`' candles),
 *                so three can cull them; `0` keeps them unranged (exact and very slow). Read when the
 *                scene loads (render/scene-lighting.ts)
 * - `assets`     the address of a folder laid out like assets/downloads (`<assets>/<asset id>/<path>`), where
 *                the big scenes' models are read from. The published viewer opens Sponza or Bistro this way,
 *                since the site hosts no large downloads (scene/model-url.ts, issue #181). Kept as written
 * - anything else is kept as a scene setting by name, like `candles=4096` for `sponza-candles`
 *                (the manifest's `settings`; read when the scene loads, ignored by scenes without it)
 *
 * No engine imports, so it is unit-tested.
 */

import { MAX_DEFAULT_EXPOSURE_EV } from '../../../../scenes/src/manifest';
import type { GiTechniqueId, TechniqueId, UpscaleQuality } from '../techniques/types';
import { TEXTURE_COMPRESSIONS, type TextureCompression } from '../scene/texture-compression-mode';
import { ddgiPreset, isDDGIPresetName, type DDGIPresetName } from '../../../../packages/ddgi/src/presets';
import { COMPARE_URL_NAMES, readCompareValues, writeCompareValues, type CompareValues } from '../../../../packages/cache/src/compare-toggles';
import { DEFAULT_SPLIT_RC_VIEWER_SETTINGS, readSplitRcSettings, SPLIT_RC_URL_NAMES, writeSplitRcSettings, type SplitRcViewerSettings } from '../techniques/split-rc-settings';
import { SPLIT_RC_PRESET_URL_NAME } from '../techniques/split-rc-settings';

/**
 * The wind slider's start, a share of the strongest wind (`MAX_WIND_REACH_M`,
 * lighting/motion-drivers.ts): 0.6, a tree crown that moves about 0.9 m at a
 * full sway. Here, not in the motion player, so this file stays free of engine
 * imports; the player reads it from here.
 */
export const DEFAULT_WIND_STRENGTH = 0.6;

/** Exposure range in stops, for links and the slider: the same range a manifest's default may use. */
export const MAX_EXPOSURE_EV = MAX_DEFAULT_EXPOSURE_EV;

export type GiChoice = 'off' | 'on' | 'only';

/** DDGI's screen debug views by their link names (`techniques/ddgi-technique.ts`; `gi-albedo` is the viewer's own, the `screen-*` views are the screen inputs, RC1.1). */
export type DdgiScreenViewName = 'gi-only' | 'coverage' | 'probe-states' | 'gi-albedo' | 'screen-depth' | 'screen-normal' | 'screen-velocity' | 'screen-albedo' | 'screen-instance';
export const DDGI_SCREEN_VIEW_NAMES: readonly DdgiScreenViewName[] = ['gi-only', 'coverage', 'probe-states', 'gi-albedo', 'screen-depth', 'screen-normal', 'screen-velocity', 'screen-albedo', 'screen-instance'];

/** The radiance cache's debug views by their link names (ids in `techniques/radiance-cache-technique.ts`). */
export type RadianceCacheScreenViewName = 'probe-atlas' | 'probe-mask' | 'probe-sh' | 'world-cache-cells';
export const RADIANCE_CACHE_SCREEN_VIEW_NAMES: readonly RadianceCacheScreenViewName[] = ['probe-atlas', 'probe-mask', 'probe-sh', 'world-cache-cells'];

export type ProbeColorName = 'state' | 'history' | 'irradiance';
export type AtlasName = 'irradiance' | 'distance';
const ATLAS_NAMES: readonly AtlasName[] = ['irradiance', 'distance'];

/**
 * DDGI's change-per-frame view (`ddgi/frame-change.ts`): full colour at 0.25%, 1% or 4% change
 * per frame. Settled Cornell changes about 0.05-0.09% a frame on average and 0.16-0.26% at the
 * 95th percentile (T1.12 phase 2b, RTX), so 0.25% shows its faintest flicker.
 */
export const CHANGE_FULL_SCALE_PERCENTS = [0.25, 1, 4] as const;
export type ChangeFullScalePercent = (typeof CHANGE_FULL_SCALE_PERCENTS)[number];

/** The irradiance atlas's own exposure range, in stops (the slider's ends), and the slider's step. */
export const MAX_ATLAS_EV = 10;
export const ATLAS_EV_STEP = 0.5;

/** DDGI's per-frame budget range, in GPU milliseconds (the slider's ends). */
export const MIN_BUDGET_MS = 0.25;
export const MAX_BUDGET_MS = 8;
export const DEFAULT_BUDGET_MS = 2;

export interface ViewerUrlState {
    scene: string | null;
    camera: string | null;
    freeCamera: [number, number, number, number, number, number, number] | null;
    /** The GI technique (never `none`: "off" is expressed by `gi`; never the reference image). */
    technique: GiTechniqueId;
    gi: GiChoice;
    wipe: [TechniqueId, TechniqueId] | null;
    split: number;
    /** Exposure in stops; null means the scene's own default (the manifest's `exposureEv`). */
    ev: number | null;
    tone: string;
    nav: 'orbit' | 'fly';
    upscale: UpscaleQuality | null;
    /** DDGI's quality preset (`ddgiPreset`); `high` is the defaults. */
    preset: DDGIPresetName;
    budgetMs: number;
    /** DDGI warms its probes up before showing them (`warmup=0` in a link turns it off). */
    warmUp: boolean;
    probes: boolean;
    probeColor: ProbeColorName;
    debug: DdgiScreenViewName | null;
    /** The radiance cache's debug view, or null for its normal picture. */
    rcDebug: RadianceCacheScreenViewName | null;
    /** The radiance cache's compare toggles that differ from ours (RC4.5), by setting name. */
    rcCompare: CompareValues;
    /** Split RC's settings (read when it starts; a change starts it over). */
    splitRc: SplitRcViewerSettings;
    atlas: AtlasName | null;
    atlasFill: boolean;
    atlasEv: number;
    /** The change-per-frame view's full-colour change, in percent; null is off. */
    change: ChangeFullScalePercent | null;
    /** GI's rays read material textures (`gitextures=0` in a link turns them off; `textures` is T3.12's compression choice). */
    giTextures: boolean;
    /** DDGI's resting probes (on by default; `resting=off` in a link turns them off; the setting `probeResting`). */
    probeResting: boolean;
    /** DDGI is handed no scene changes (`changes=hidden`), as on a host that reports nothing. */
    hideSceneChanges: boolean;
    /** DDGI's light groups: 0 (off), 2 or 4. */
    lightGroups: 0 | 2 | 4;
    /** Time of day, when on: the hour (sun time) and the day of the year. */
    timeOfDay: { hour: number; dayOfYear: number } | null;
    /** The motion playing (a manifest motion id), or null. */
    motion: string | null;
    /** The moving-geometry scenario chosen in the panel (an id from `scenarios.ts`), or null. */
    scenario: string | null;
    /** DDGI's camera-following volume (`follow=camera`). */
    followCamera: boolean;
    /** DDGI's 10-bit irradiance atlas (`irradiance=10bit`, the setting `irradianceStorage`). */
    irradiance10Bit: boolean;
    /** DDGI's shared atlas as a tile pool (`packing=pool`, the setting `atlasPacking: 'tile-pool'`). */
    atlasTilePool: boolean;
    /** The wind strength, 0 to 1 (the link writes percent). */
    windStrength: number;
    /** Reach in metres for many unranged shadowless lights (render/scene-lighting.ts); null is the viewer's default. */
    lightReach: number | null;
    /** How model textures are kept on the GPU (scene/compress-textures.ts). */
    textures: TextureCompression;
    /** Where the big scenes' downloads are read from (`assets=`, read by scene/model-url.ts), as written; null without one. */
    assets: string | null;
    /** Scene settings by name (`candles=4096`), as written; the scene's manifest says which it reads. */
    sceneSettings: Record<string, string>;
}

export const DEFAULT_URL_STATE: ViewerUrlState = {
    scene: null,
    camera: null,
    freeCamera: null,
    technique: 'ddgi',
    gi: 'on',
    wipe: null,
    split: 0.5,
    ev: null,
    tone: 'aces',
    nav: 'orbit',
    upscale: null,
    preset: 'high',
    budgetMs: DEFAULT_BUDGET_MS,
    warmUp: true,
    probes: false,
    probeColor: 'state',
    debug: null,
    rcDebug: null,
    rcCompare: {},
    splitRc: DEFAULT_SPLIT_RC_VIEWER_SETTINGS,
    atlas: null,
    atlasFill: false,
    atlasEv: 0,
    change: null,
    giTextures: true,
    probeResting: true,
    hideSceneChanges: false,
    lightGroups: 0,
    timeOfDay: null,
    motion: null,
    scenario: null,
    followCamera: false,
    irradiance10Bit: false,
    atlasTilePool: false,
    windStrength: DEFAULT_WIND_STRENGTH,
    lightReach: null,
    textures: 'all-compressed',
    assets: null,
    sceneSettings: {},
};

/** The link's own names; any other name is a scene setting. */
const URL_KEYS = new Set([
    'scene',
    'camera',
    'cam',
    'technique',
    'gi',
    'wipe',
    'split',
    'ev',
    'tone',
    'nav',
    'upscale',
    'preset',
    'budget',
    'warmup',
    'probes',
    'debug',
    'rcdebug',
    'probecolor',
    'atlas',
    'atlasfill',
    'atlasev',
    'change',
    'gitextures',
    'groups',
    'tod',
    'motion',
    'scenario',
    'follow',
    'irradiance',
    'packing',
    'wind',
    'reach',
    'textures',
    'assets',
    ...COMPARE_URL_NAMES,
    ...SPLIT_RC_URL_NAMES,
    SPLIT_RC_PRESET_URL_NAME,
]);

const TECHNIQUES: readonly TechniqueId[] = ['none', 'ddgi', 'rc', 'split-rc', 'lpg', 'vxgi', 'cycles'];
const GI_TECHNIQUES: readonly GiTechniqueId[] = ['ddgi', 'rc', 'split-rc', 'lpg', 'vxgi'];
const UPSCALE_QUALITIES: readonly UpscaleQuality[] = ['native-aa', 'quality', 'balanced', 'performance', 'ultra-performance'];

function asTechnique(value: string | undefined): TechniqueId | null {
    return TECHNIQUES.find((id) => id === value) ?? null;
}

function finiteNumber(text: string | null): number | null {
    if (text === null || text.trim() === '') return null;
    const value = Number(text);
    return Number.isFinite(value) ? value : null;
}

/** A quality preset's budget in GPU milliseconds: what the budget slider moves to when the preset is picked. */
export function presetBudgetMs(preset: DDGIPresetName): number {
    return ddgiPreset(preset).budget.gpuMs;
}

/** Reads a query string. Unknown or malformed values fall back to the defaults. */
export function parseUrlState(search: string): ViewerUrlState {
    const params = new URLSearchParams(search);
    const state: ViewerUrlState = { ...DEFAULT_URL_STATE, sceneSettings: {}, rcCompare: {} };
    for (const [name, value] of params) if (!URL_KEYS.has(name)) state.sceneSettings[name] = value;

    state.scene = params.get('scene');
    state.camera = params.get('camera');

    const free = params.get('cam')?.split(',').map(Number);
    if (free && free.length === 7 && free.every(Number.isFinite)) state.freeCamera = free as ViewerUrlState['freeCamera'];

    const technique = GI_TECHNIQUES.find((id) => id === params.get('technique'));
    if (technique) state.technique = technique;

    const gi = params.get('gi');
    if (gi === 'off' || gi === 'on' || gi === 'only') state.gi = gi;

    const wipe = params.get('wipe')?.split(',');
    if (wipe && wipe.length === 2) {
        const left = asTechnique(wipe[0]);
        const right = asTechnique(wipe[1]);
        if (left && right && left !== right) state.wipe = [left, right];
    }

    const split = finiteNumber(params.get('split'));
    if (split !== null) state.split = Math.min(1, Math.max(0, split));

    const ev = finiteNumber(params.get('ev'));
    if (ev !== null) state.ev = Math.min(MAX_EXPOSURE_EV, Math.max(-MAX_EXPOSURE_EV, ev));

    state.tone = params.get('tone') ?? state.tone;
    if (params.get('nav') === 'fly') state.nav = 'fly';
    state.upscale = UPSCALE_QUALITIES.find((quality) => quality === params.get('upscale')) ?? null;

    const preset = params.get('preset');
    if (isDDGIPresetName(preset)) state.preset = preset;
    // Without a budget of its own, the link's budget is the preset's.
    state.budgetMs = presetBudgetMs(state.preset);
    const budget = finiteNumber(params.get('budget'));
    if (budget !== null) state.budgetMs = Math.min(MAX_BUDGET_MS, Math.max(MIN_BUDGET_MS, budget));
    state.warmUp = params.get('warmup') !== '0';
    state.probes = params.get('probes') === '1';
    state.debug = DDGI_SCREEN_VIEW_NAMES.find((name) => name === params.get('debug')) ?? null;
    state.rcDebug = RADIANCE_CACHE_SCREEN_VIEW_NAMES.find((name) => name === params.get('rcdebug')) ?? null;
    state.rcCompare = readCompareValues(params);
    state.splitRc = readSplitRcSettings(params);
    const probeColor = params.get('probecolor');
    if (probeColor === 'history' || probeColor === 'irradiance') state.probeColor = probeColor;
    state.atlas = ATLAS_NAMES.find((name) => name === params.get('atlas')) ?? null;
    state.atlasFill = params.get('atlasfill') === '1';
    const atlasEv = finiteNumber(params.get('atlasev'));
    // On the slider's steps, so the link and the slider agree.
    if (atlasEv !== null) state.atlasEv = Math.min(MAX_ATLAS_EV, Math.max(-MAX_ATLAS_EV, Math.round(atlasEv / ATLAS_EV_STEP) * ATLAS_EV_STEP));
    const change = finiteNumber(params.get('change'));
    state.change = CHANGE_FULL_SCALE_PERCENTS.find((percent) => percent === change) ?? null;
    state.giTextures = params.get('gitextures') !== '0';
    state.probeResting = params.get('resting') !== 'off';
    state.hideSceneChanges = params.get('changes') === 'hidden';
    const groups = finiteNumber(params.get('groups'));
    if (groups === 2 || groups === 4) state.lightGroups = groups;
    const timeOfDay = params.get('tod')?.split(',').map(Number);
    if (timeOfDay && timeOfDay.length === 2 && timeOfDay.every(Number.isFinite)) {
        state.timeOfDay = { hour: Math.min(24, Math.max(0, timeOfDay[0])), dayOfYear: Math.min(365, Math.max(1, Math.round(timeOfDay[1]))) };
    }
    const motion = params.get('motion');
    if (motion && /^[a-z0-9-]+$/.test(motion)) state.motion = motion;
    const scenario = params.get('scenario');
    if (scenario && /^[a-z0-9-]+$/.test(scenario)) state.scenario = scenario;
    state.followCamera = params.get('follow') === 'camera';
    state.irradiance10Bit = params.get('irradiance') === '10bit';
    state.atlasTilePool = params.get('packing') === 'pool';
    const wind = finiteNumber(params.get('wind'));
    if (wind !== null) state.windStrength = Math.min(1, Math.max(0, wind / 100));
    const reach = finiteNumber(params.get('reach'));
    if (reach !== null && reach >= 0) state.lightReach = reach;
    state.textures = TEXTURE_COMPRESSIONS.find((mode) => mode === params.get('textures')) ?? state.textures;
    state.assets = params.get('assets') || null;
    return state;
}

/** Writes only what differs from the defaults, so links stay short. */
export function serializeUrlState(state: ViewerUrlState): string {
    const params = new URLSearchParams();
    if (state.scene) params.set('scene', state.scene);
    if (state.freeCamera) params.set('cam', state.freeCamera.join(','));
    else if (state.camera) params.set('camera', state.camera);
    if (state.technique !== DEFAULT_URL_STATE.technique) params.set('technique', state.technique);
    if (state.gi !== DEFAULT_URL_STATE.gi) params.set('gi', state.gi);
    if (state.wipe) {
        params.set('wipe', state.wipe.join(','));
        if (state.split !== DEFAULT_URL_STATE.split) params.set('split', state.split.toFixed(2));
    }
    if (state.ev !== null) params.set('ev', String(state.ev));
    if (state.tone !== DEFAULT_URL_STATE.tone) params.set('tone', state.tone);
    if (state.nav !== 'orbit') params.set('nav', state.nav);
    if (state.upscale) params.set('upscale', state.upscale);
    if (state.preset !== DEFAULT_URL_STATE.preset) params.set('preset', state.preset);
    if (state.budgetMs !== presetBudgetMs(state.preset)) params.set('budget', String(state.budgetMs));
    if (!state.warmUp) params.set('warmup', '0');
    if (state.probes) params.set('probes', '1');
    if (state.debug) params.set('debug', state.debug);
    if (state.rcDebug) params.set('rcdebug', state.rcDebug);
    writeCompareValues(state.rcCompare, params);
    writeSplitRcSettings(state.splitRc, params);
    if (state.probeColor !== DEFAULT_URL_STATE.probeColor) params.set('probecolor', state.probeColor);
    if (state.atlas) params.set('atlas', state.atlas);
    if (state.atlasFill) params.set('atlasfill', '1');
    if (state.atlasEv !== DEFAULT_URL_STATE.atlasEv) params.set('atlasev', String(state.atlasEv));
    if (state.change !== null) params.set('change', String(state.change));
    if (!state.giTextures) params.set('gitextures', '0');
    if (!state.probeResting) params.set('resting', 'off');
    if (state.hideSceneChanges) params.set('changes', 'hidden');
    if (state.lightGroups !== 0) params.set('groups', String(state.lightGroups));
    if (state.timeOfDay) params.set('tod', `${state.timeOfDay.hour.toFixed(2)},${state.timeOfDay.dayOfYear}`);
    if (state.motion) params.set('motion', state.motion);
    if (state.scenario) params.set('scenario', state.scenario);
    if (state.followCamera) params.set('follow', 'camera');
    if (state.irradiance10Bit) params.set('irradiance', '10bit');
    if (state.atlasTilePool) params.set('packing', 'pool');
    if (state.windStrength !== DEFAULT_URL_STATE.windStrength) params.set('wind', String(Math.round(state.windStrength * 100)));
    if (state.lightReach !== null) params.set('reach', String(state.lightReach));
    if (state.textures !== DEFAULT_URL_STATE.textures) params.set('textures', state.textures);
    // Kept in the address bar, so a copied link, a reload and the next scene picked still find the downloads.
    if (state.assets) params.set('assets', state.assets);
    for (const [name, value] of Object.entries(state.sceneSettings)) if (!URL_KEYS.has(name)) params.set(name, value);
    return params.toString();
}
