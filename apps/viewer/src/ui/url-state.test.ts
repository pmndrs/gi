import { describe, expect, it } from 'vitest';
import { DEFAULT_URL_STATE, parseUrlState, serializeUrlState } from './url-state';
import { capsaicinCompareValues, RADIANCE_CACHE_COMPARE_TOGGLES } from '../../../../packages/cache/src/compare-toggles';
import { DEFAULT_SPLIT_RC_HISTORY } from '../../../../packages/radiance-cascades/src/history';
import { SPLIT_RC_NETWORK_SETTINGS } from '../../../../packages/radiance-cascades/src/platform-network-bounce';
import { SPLIT_RC_LOW_MEMORY } from '../../../../packages/radiance-cascades/src/presets';
import {
    bounceCacheFeedback,
    framesAveraged,
    solverBounceSource,
    SPLIT_RC_BOUNCE_SOURCE_CHOICES,
    SPLIT_RC_DECAY_CHOICES,
    SPLIT_RC_HELD_RAYS_CHOICES,
    SPLIT_RC_HIT_SAMPLES_CHOICES,
} from '../techniques/split-rc-settings';

describe('url state', () => {
    it("keeps each radiance-cache compare toggle (RC4.5) through a link, and doesn't take it for a scene setting", () => {
        for (const entry of RADIANCE_CACHE_COMPARE_TOGGLES) {
            if (entry.capsaicin === undefined || entry.capsaicin === entry.defaultValue) continue;
            const state = { ...DEFAULT_URL_STATE, technique: 'rc' as const, rcCompare: { [entry.setting]: entry.capsaicin } };
            const link = serializeUrlState(state);
            expect(link).toContain(`${entry.urlName}=`);
            const read = parseUrlState(`?${link}`);
            expect(read.rcCompare).toEqual(state.rcCompare);
            expect(read.sceneSettings).toEqual({});
        }
        const all = { ...DEFAULT_URL_STATE, rcCompare: capsaicinCompareValues() };
        expect(parseUrlState(`?${serializeUrlState(all)}`).rcCompare).toEqual(all.rcCompare);
        // Ours is the default: nothing written.
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, rcCompare: { probeBlend: 'running-mean' } })).toBe('');
    });

    it("keeps Split RC's technique and settings through a link, and doesn't take them for scene settings", () => {
        const state = parseUrlState('?technique=split-rc&wipe=split-rc,ddgi&splitspacing=0.125&splitprobes=8192&splitreach=8&splitlevels=12&splitstride=2&splitbounce=1&splitchanges=1&splitkept=2&splitdecay=0.94&splitheld=0&splitblend=2');
        expect(state.technique).toBe('split-rc');
        expect(state.wipe).toEqual(['split-rc', 'ddgi']);
        expect(state.splitRc).toEqual({ spacing: 0.125, maxProbes: 8192, levelDistance: 8, levels: 12, rayStride: 2, secondBounce: true, bounceSource: 'cascades', reactToChanges: true, changeKeptRays: 2, decay: 0.94, heldRays: 0, skipRepeatedRequests: true, adaptiveLevels: false, bounceFromScreenProbes: false, blendingRadius: 2, hitSamples: 0, hitGridCellSize: 0.25, hitGridMaxSamples: 64, hitGridChangeKeptSamples: 1, directionFrame: 'world', secondaryLevelsCoarser: 2, lightStorage: 'float32' });
        expect(state.sceneSettings).toEqual({});
        expect(parseUrlState(`?${serializeUrlState(state)}`)).toEqual(state);
        // The defaults write nothing; values outside the panel's choices fall back to them.
        expect(serializeUrlState({ ...DEFAULT_URL_STATE })).toBe('');
        expect(parseUrlState('?splitspacing=0.07&splitprobes=-1&splitstride=5&splitbounce=yes&splitchanges=on&splitkept=7&splitdecay=0.95&splitheld=3&splitblend=3').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
        expect(parseUrlState('?splitdecay=1&splitheld=-1').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
        // Reacting to scene changes is on by default, and the link turns it off alone.
        expect(DEFAULT_URL_STATE.splitRc.reactToChanges).toBe(true);
        expect(parseUrlState('?splitchanges=0').splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, reactToChanges: false });
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, reactToChanges: false } })).toBe('splitchanges=0');
        // Skipping a pixel's repeated probe requests is on by default, and the link turns it off alone.
        expect(DEFAULT_URL_STATE.splitRc.skipRepeatedRequests).toBe(true);
        expect(parseUrlState('?splitskip=0').splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, skipRepeatedRequests: false });
        expect(parseUrlState('?splitskip=0').sceneSettings).toEqual({});
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, skipRepeatedRequests: false } })).toBe('splitskip=0');
    });

    it("keeps Split RC's bounce from its own cascades unless the link picks the radiance cache's hash grid", () => {
        expect(DEFAULT_URL_STATE.splitRc.bounceSource).toBe('cascades');
        const worldCache = parseUrlState('?technique=split-rc&splitsource=world-cache');
        expect(worldCache.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, bounceSource: 'world-cache' });
        expect(worldCache.sceneSettings).toEqual({});
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, bounceSource: 'world-cache' } })).toBe('splitsource=world-cache');
        // Anything else is the default, and the default writes nothing.
        expect(parseUrlState('?splitsource=hash-grid').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
        expect(parseUrlState('?splitsource=cascades').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
    });

    it('reads the hash grid with cache feedback as the solver\'s world cache with the cache\'s feedback on', () => {
        const feedback = parseUrlState('?technique=split-rc&splitsource=world-cache-feedback');
        expect(feedback.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, bounceSource: 'world-cache-feedback' });
        expect(feedback.sceneSettings).toEqual({});
        expect(serializeUrlState(feedback)).toBe('technique=split-rc&splitsource=world-cache-feedback');
        // Both hash grid choices are the solver's 'world-cache'; only the feedback choice turns the cache's feedback on.
        expect(solverBounceSource('cascades')).toBe('cascades');
        expect(solverBounceSource('world-cache')).toBe('world-cache');
        expect(solverBounceSource('world-cache-feedback')).toBe('world-cache');
        expect(bounceCacheFeedback('world-cache')).toBe(false);
        expect(bounceCacheFeedback('world-cache-feedback')).toBe(true);
        // The network and the cascades are the solver's own sources, with no cache under them.
        expect(solverBounceSource('network')).toBe('network');
        expect(bounceCacheFeedback('network')).toBe(false);
        expect(bounceCacheFeedback('cascades')).toBe(false);
    });

    it("reads and writes Split RC's bounce from the network (splitsource=network)", () => {
        const network = parseUrlState('?technique=split-rc&splitsource=network');
        expect(network.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, bounceSource: 'network' });
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, bounceSource: 'network' } })).toBe('splitsource=network');
    });

    it("reads and writes the network's training rays from hits (splithits), none by default", () => {
        expect(DEFAULT_URL_STATE.splitRc.hitSamples).toBe(0);
        const hits = parseUrlState('?technique=split-rc&splitsource=network&splithits=4096');
        expect(hits.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, bounceSource: 'network', hitSamples: 4096 });
        expect(serializeUrlState(hits)).toBe('technique=split-rc&splitsource=network&splithits=4096');
        // A count outside the choices falls back to none; the network's whole batch is not a choice (no screen records would be left).
        expect(parseUrlState('?splithits=1000').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
        expect(parseUrlState('?splithits=16384').splitRc.hitSamples).toBe(0);
        expect(Math.max(...SPLIT_RC_HIT_SAMPLES_CHOICES)).toBeLessThanOrEqual(SPLIT_RC_NETWORK_SETTINGS.batch / 2);
    });

    it("offers five bounce sources, and each survives a link's round trip", () => {
        expect([...SPLIT_RC_BOUNCE_SOURCE_CHOICES]).toEqual(['cascades', 'world-cache', 'world-cache-feedback', 'network', 'hit-grid']);
        for (const bounceSource of SPLIT_RC_BOUNCE_SOURCE_CHOICES) {
            const state = { ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, bounceSource } };
            expect(parseUrlState(`?${serializeUrlState(state)}`).splitRc.bounceSource).toBe(bounceSource);
        }
    });

    it("reads and writes Split RC's direction frame (splitframe) and bounce probes' level (splitbouncelevel)", () => {
        const both = parseUrlState('?technique=split-rc&splitframe=diagonal&splitbouncelevel=1');
        expect(both.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, directionFrame: 'diagonal', secondaryLevelsCoarser: 1 });
        expect(serializeUrlState(both)).toBe('technique=split-rc&splitframe=diagonal&splitbouncelevel=1');
        // The defaults write nothing, and values outside the choices fall back to them.
        expect(serializeUrlState(parseUrlState('?technique=split-rc&splitframe=world&splitbouncelevel=2'))).toBe('technique=split-rc');
        expect(parseUrlState('?splitframe=sideways').splitRc.directionFrame).toBe('world');
        expect(parseUrlState('?splitbouncelevel=3').splitRc.secondaryLevelsCoarser).toBe(2);
        expect(parseUrlState('?splitbouncelevel=0').splitRc.secondaryLevelsCoarser).toBe(0);
        // With the light storage in the same link, all three round-trip.
        const all = parseUrlState('?technique=split-rc&splitframe=diagonal&splitbouncelevel=1&splitlight=float16');
        expect(all.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, directionFrame: 'diagonal', secondaryLevelsCoarser: 1, lightStorage: 'float16' });
        expect(parseUrlState(`?${serializeUrlState(all)}`)).toEqual(all);
    });

    it("reads and writes Split RC's own hit grid (splitsource=hit-grid), with its training rays from hits (splithits)", () => {
        const grid = parseUrlState('?technique=split-rc&splitsource=hit-grid&splithits=4096');
        expect(grid.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, bounceSource: 'hit-grid', hitSamples: 4096 });
        expect(serializeUrlState(grid)).toBe('technique=split-rc&splitsource=hit-grid&splithits=4096');
        // Its cell size near the camera, by a link alone.
        const coarse = parseUrlState('?technique=split-rc&splitsource=hit-grid&splitgridcell=0.5');
        expect(coarse.splitRc.hitGridCellSize).toBe(0.5);
        expect(serializeUrlState(coarse)).toBe('technique=split-rc&splitsource=hit-grid&splitgridcell=0.5');
        expect(parseUrlState('?splitgridcell=0.3').splitRc.hitGridCellSize).toBe(DEFAULT_URL_STATE.splitRc.hitGridCellSize);
        // Its sample cap, the same way.
        expect(parseUrlState('?splitsource=hit-grid&splitgridcap=16').splitRc.hitGridMaxSamples).toBe(16);
        expect(serializeUrlState(parseUrlState('?technique=split-rc&splitsource=hit-grid&splitgridcap=16'))).toBe('technique=split-rc&splitsource=hit-grid&splitgridcap=16');
        expect(parseUrlState('?splitgridcap=20').splitRc.hitGridMaxSamples).toBe(64);
        // Its response to changes: on by default keeping one sample, so the default writes nothing; another
        // count or 'off' by a link alone, and 'off' writes off.
        expect(DEFAULT_URL_STATE.splitRc.hitGridChangeKeptSamples).toBe(1);
        const defaultReacting = parseUrlState('?technique=split-rc&splitsource=hit-grid&splitgridkept=1');
        expect(defaultReacting.splitRc.hitGridChangeKeptSamples).toBe(1);
        expect(serializeUrlState(defaultReacting)).toBe('technique=split-rc&splitsource=hit-grid');
        const keepingTwo = parseUrlState('?technique=split-rc&splitsource=hit-grid&splitgridkept=2');
        expect(keepingTwo.splitRc.hitGridChangeKeptSamples).toBe(2);
        expect(serializeUrlState(keepingTwo)).toBe('technique=split-rc&splitsource=hit-grid&splitgridkept=2');
        const notReacting = parseUrlState('?technique=split-rc&splitsource=hit-grid&splitgridkept=off');
        expect(notReacting.splitRc.hitGridChangeKeptSamples).toBeNull();
        expect(serializeUrlState(notReacting)).toBe('technique=split-rc&splitsource=hit-grid&splitgridkept=off');
        expect(parseUrlState(`?${serializeUrlState(notReacting)}`).splitRc).toEqual(notReacting.splitRc);
        expect(parseUrlState('?splitgridkept=3').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
        // The solver's own source, with no cache under it.
        expect(solverBounceSource('hit-grid')).toBe('hit-grid');
        expect(bounceCacheFeedback('hit-grid')).toBe(false);
    });

    it("reads and writes Split RC's light storage (splitlight), by a link alone", () => {
        expect(DEFAULT_URL_STATE.splitRc.lightStorage).toBe('float32');
        const half = parseUrlState('?technique=split-rc&splitlight=float16');
        expect(half.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, lightStorage: 'float16' });
        expect(serializeUrlState(half)).toBe('technique=split-rc&splitlight=float16');
        expect(parseUrlState('?splitlight=half').splitRc.lightStorage).toBe('float32');
        expect(parseUrlState('?splitlight=float16').sceneSettings).toEqual({});
    });

    it("reads and writes Split RC's low-memory preset (splitpreset=low-memory) as one name, the library's values", () => {
        const preset = parseUrlState('?technique=split-rc&splitpreset=low-memory');
        // The library's preset, field for field; the other settings stay the viewer's defaults.
        expect(preset.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, ...SPLIT_RC_LOW_MEMORY });
        expect(preset.sceneSettings).toEqual({});
        expect(serializeUrlState(preset)).toBe('technique=split-rc&splitpreset=low-memory');
        // The same four settings written one by one read as the preset and are written back by its name.
        expect(serializeUrlState(parseUrlState('?splitspacing=0.125&splitprobes=8192&splitlight=float16'))).toBe('splitpreset=low-memory');
        // A setting the link also names wins over the preset, and the link then says each setting.
        const moreProbes = parseUrlState('?splitpreset=low-memory&splitprobes=16384');
        expect(moreProbes.splitRc).toEqual({ ...DEFAULT_URL_STATE.splitRc, ...SPLIT_RC_LOW_MEMORY, maxProbes: 16384 });
        expect(serializeUrlState(moreProbes)).toBe('splitspacing=0.125&splitprobes=16384&splitlight=float16');
        // An unknown preset is ignored, and the defaults' link stays empty.
        expect(parseUrlState('?splitpreset=tiny').splitRc).toEqual(DEFAULT_URL_STATE.splitRc);
        expect(serializeUrlState(DEFAULT_URL_STATE)).toBe('');
    });

    it("keeps Split RC's history settings at the solver's defaults unless the link sets them", () => {
        // The viewer's defaults are the solver's, so a link without them makes the same solver.
        expect(DEFAULT_URL_STATE.splitRc.decay).toBe(DEFAULT_SPLIT_RC_HISTORY.decay);
        expect(DEFAULT_URL_STATE.splitRc.heldRays).toBe(DEFAULT_SPLIT_RC_HISTORY.heldRays);
        // Every choice survives a round trip, and only the one that differs is written.
        for (const decay of SPLIT_RC_DECAY_CHOICES) {
            const state = { ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, decay } };
            const link = serializeUrlState(state);
            expect(link).toBe(decay === DEFAULT_SPLIT_RC_HISTORY.decay ? '' : `splitdecay=${decay}`);
            expect(parseUrlState(`?${link}`).splitRc).toEqual(state.splitRc);
        }
        for (const heldRays of SPLIT_RC_HELD_RAYS_CHOICES) {
            const state = { ...DEFAULT_URL_STATE, splitRc: { ...DEFAULT_URL_STATE.splitRc, heldRays } };
            const link = serializeUrlState(state);
            expect(link).toBe(heldRays === DEFAULT_SPLIT_RC_HISTORY.heldRays ? '' : `splitheld=${heldRays}`);
            expect(parseUrlState(`?${link}`).splitRc).toEqual(state.splitRc);
        }
        // Neither is taken for a scene setting.
        expect(parseUrlState('?splitdecay=0.99&splitheld=8').sceneSettings).toEqual({});
    });

    it('names the frames each Split RC decay averages over', () => {
        expect(SPLIT_RC_DECAY_CHOICES.map(framesAveraged)).toEqual([10, 17, 33, 67, 100]);
    });

    it('reads the documented parameters', () => {
        const state = parseUrlState('?scene=sponza&camera=2&technique=vxgi&gi=only&wipe=lpg,vxgi&split=0.25&ev=-1.5&tone=agx&nav=fly&upscale=quality');
        expect(state).toMatchObject({
            scene: 'sponza',
            camera: '2',
            technique: 'vxgi',
            gi: 'only',
            wipe: ['lpg', 'vxgi'],
            split: 0.25,
            ev: -1.5,
            tone: 'agx',
            nav: 'fly',
            upscale: 'quality',
        });
    });

    it('reads the quality preset, whose budget is the default budget', () => {
        expect(parseUrlState('').preset).toBe('high');
        const low = parseUrlState('?preset=low');
        expect(low).toMatchObject({ preset: 'low', budgetMs: 1 });
        expect(serializeUrlState(low)).toBe('preset=low');
        // A budget of its own wins, and is written only when it isn't the preset's.
        const lowFaster = parseUrlState('?preset=low&budget=3');
        expect(lowFaster.budgetMs).toBe(3);
        expect(parseUrlState(serializeUrlState(lowFaster))).toEqual(lowFaster);
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, budgetMs: 2 })).toBe('');
        expect(parseUrlState('?preset=ultra').preset).toBe('high');
    });

    it('falls back to defaults for nonsense', () => {
        const state = parseUrlState('?technique=banana&gi=maybe&wipe=lpg,lpg&split=abc&ev=999&upscale=ludicrous&cam=1,2,3&budget=-4&debug=nope&probes=yes');
        expect(state.technique).toBe('ddgi');
        expect(state.gi).toBe('on');
        expect(state.wipe).toBeNull();
        expect(state.split).toBe(0.5);
        expect(state.ev).toBe(8);
        expect(state.upscale).toBeNull();
        expect(state.freeCamera).toBeNull();
        expect(state.budgetMs).toBe(0.25);
        expect(state.debug).toBeNull();
        expect(state.probes).toBe(false);
    });

    it('reads the DDGI settings and the reference in a wipe, and leaves the exposure to the scene unless given', () => {
        const state = parseUrlState('?technique=ddgi&wipe=ddgi,cycles&budget=1.5&probes=1&debug=coverage');
        expect(state).toMatchObject({ technique: 'ddgi', wipe: ['ddgi', 'cycles'], budgetMs: 1.5, probes: true, debug: 'coverage', ev: null });
        // The reference image is never the technique itself, only one side of a wipe.
        expect(parseUrlState('?technique=cycles').technique).toBe('ddgi');
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, ev: 0 })).toBe('ev=0');
    });

    it('reads warmup=0 (DDGI starts without its warm-up) and round-trips it', () => {
        expect(parseUrlState('').warmUp).toBe(true);
        const state = parseUrlState('?scene=sponza&warmup=0');
        expect(state.warmUp).toBe(false);
        expect(serializeUrlState(state)).toBe('scene=sponza&warmup=0');
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
    });

    it("reads DDGI's debug views and round-trips them", () => {
        const state = parseUrlState('?probes=1&probecolor=history&atlas=irradiance&atlasfill=1&atlasev=2.5&change=0.25&gi=only');
        expect(state).toMatchObject({ probes: true, probeColor: 'history', atlas: 'irradiance', atlasFill: true, atlasEv: 2.5, change: 0.25, gi: 'only' });
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        // The screen-input views (RC1.1) are debug views too.
        expect(parseUrlState('?debug=screen-instance').debug).toBe('screen-instance');
        // The probes by their own light (DV-03, RTXGI's probe view).
        const ownLight = parseUrlState('?probes=1&probecolor=irradiance');
        expect(ownLight.probeColor).toBe('irradiance');
        expect(serializeUrlState(ownLight)).toContain('probecolor=irradiance');
        // Only the offered scales; anything else is off. The atlas exposure is clamped to the slider.
        const nonsense = parseUrlState('?probecolor=rainbow&atlas=normals&atlasfill=yes&atlasev=99&change=3');
        expect(nonsense).toMatchObject({ probeColor: 'state', atlas: null, atlasFill: false, atlasEv: 10, change: null });
        // The atlas exposure lands on the slider's half-stop steps.
        expect(parseUrlState('?atlasev=1.3').atlasEv).toBe(1.5);
        expect(parseUrlState('?atlasev=-2.2').atlasEv).toBe(-2);
    });

    it("reads the GI albedo view and the textures switch (T4.4), and round-trips them", () => {
        const state = parseUrlState('?debug=gi-albedo&gitextures=0');
        expect(state).toMatchObject({ debug: 'gi-albedo', giTextures: false });
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        // Textures are on unless a link says 0, and on is not written.
        expect(parseUrlState('?gitextures=1').giTextures).toBe(true);
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, giTextures: true })).toBe('');
    });

    it('reads the resting-probes switch and hidden scene changes (DV-02), and round-trips them', () => {
        const state = parseUrlState('?resting=off&changes=hidden');
        expect(state).toMatchObject({ probeResting: false, hideSceneChanges: true });
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        // Resting is on and changes are reported unless a link says otherwise; the defaults are not written.
        expect(parseUrlState('').probeResting).toBe(true);
        expect(parseUrlState('?resting=on').probeResting).toBe(true);
        expect(parseUrlState('').hideSceneChanges).toBe(false);
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, probeResting: true, hideSceneChanges: false })).toBe('');
    });

    it('round-trips a state and keeps the default link empty', () => {
        expect(serializeUrlState(DEFAULT_URL_STATE)).toBe('');
        const state = parseUrlState('?scene=sponza&camera=1&wipe=lpg,vxgi&split=0.4');
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
    });

    it("keeps other names as scene settings and writes them back (sponza-candles' candles=4096)", () => {
        const state = parseUrlState('?scene=sponza-candles&candles=4096&gi=only');
        expect(state.sceneSettings).toEqual({ candles: '4096' });
        expect(state.gi).toBe('only');
        expect(serializeUrlState(state)).toContain('candles=4096');
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
    });

    it('reads and writes the texture compression (T3.12): all-compressed by default since M4, the other modes by name', () => {
        expect(parseUrlState('?scene=bistro-exterior').textures).toBe('all-compressed');
        expect(parseUrlState('?textures=uncompressed').textures).toBe('uncompressed');
        expect(parseUrlState('?textures=compressed').textures).toBe('compressed');
        expect(parseUrlState('?textures=zip').textures).toBe('all-compressed');
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, scene: 'sponza' })).toBe('scene=sponza');
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, textures: 'uncompressed' })).toBe('textures=uncompressed');
        // Not taken for a scene setting.
        expect(parseUrlState('?textures=uncompressed').sceneSettings).toEqual({});
    });

    it('reads the light settings (T2.8): light groups, time of day, a motion, the reach of many candles', () => {
        const state = parseUrlState('?scene=sponza&groups=4&tod=14.50,172&motion=light-sweep&reach=6');
        expect(state).toMatchObject({ lightGroups: 4, timeOfDay: { hour: 14.5, dayOfYear: 172 }, motion: 'light-sweep', lightReach: 6 });
        expect(state.sceneSettings).toEqual({});
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        const nonsense = parseUrlState('?groups=3&tod=25,400,1&motion=../x&reach=-1');
        expect(nonsense).toMatchObject({ lightGroups: 0, timeOfDay: null, motion: null, lightReach: null });
        expect(parseUrlState('?tod=30,0').timeOfDay).toEqual({ hour: 24, dayOfYear: 1 });
    });

    it('keeps the downloads host (assets=, issue #181) in the link as written, and not as a scene setting', () => {
        const state = parseUrlState(`?scene=sponza&assets=${encodeURIComponent('http://localhost:8080/downloads/')}`);
        expect(state.assets).toBe('http://localhost:8080/downloads/');
        expect(state.sceneSettings).toEqual({});
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        expect(parseUrlState('?assets=').assets).toBeNull();
        expect(serializeUrlState({ ...DEFAULT_URL_STATE, scene: 'cornell-box' })).not.toContain('assets');
    });

    it('prefers a free camera over a bookmark in the link', () => {
        const state = { ...DEFAULT_URL_STATE, scene: 'cornell-box', camera: '2', freeCamera: [1, 2, 3, 4, 5, 6, 60] as [number, number, number, number, number, number, number] };
        const link = serializeUrlState(state);
        expect(link).toContain('cam=1%2C2%2C3%2C4%2C5%2C6%2C60');
        expect(link).not.toContain('camera=');
    });

    it('reads and writes the moving-geometry scenario, the camera-following volume and the wind (T3.8)', () => {
        const state = parseUrlState('?scenario=fly-through&follow=camera&wind=80&motion=fly-through');
        expect(state).toMatchObject({ scenario: 'fly-through', followCamera: true, windStrength: 0.8, motion: 'fly-through' });
        // Scenario names aren't scene settings.
        expect(state.sceneSettings).toEqual({});
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        // Defaults stay out of the link; nonsense falls back.
        expect(serializeUrlState(DEFAULT_URL_STATE)).toBe('');
        expect(parseUrlState('?follow=yes&wind=500&scenario=Not%20One')).toMatchObject({ followCamera: false, windStrength: 1, scenario: null });
    });

    it("reads and writes DDGI's atlas packing: packing=pool is the tile pool, anything else the default", () => {
        const state = parseUrlState('?scene=bistro-exterior&follow=camera&packing=pool');
        expect(state).toMatchObject({ followCamera: true, atlasTilePool: true, sceneSettings: {} });
        expect(serializeUrlState(state)).toContain('packing=pool');
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        // The default stays out of the link; an unknown value is the default.
        expect(DEFAULT_URL_STATE.atlasTilePool).toBe(false);
        expect(serializeUrlState(DEFAULT_URL_STATE)).not.toContain('packing');
        expect(parseUrlState('?packing=rows').atlasTilePool).toBe(false);
    });

    it("keeps M3's scenario keys and M4's texture keys side by side (the m34 merge)", () => {
        const state = parseUrlState('?scenario=fly-through&follow=camera&wind=30&gitextures=0&textures=uncompressed');
        expect(state).toMatchObject({ scenario: 'fly-through', followCamera: true, windStrength: 0.3, giTextures: false, textures: 'uncompressed', sceneSettings: {} });
        expect(parseUrlState(serializeUrlState(state))).toEqual(state);
        // A scenario link alone keeps M4's defaults: GI reads textures, every texture compressed.
        expect(parseUrlState('?scenario=wind-tree')).toMatchObject({ giTextures: true, textures: 'all-compressed' });
    });
});
