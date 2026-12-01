import { describe, expect, it } from 'vitest';
import { RADIANCE_CACHE_COMPARE_TOGGLES } from './compare-toggles.ts';
import { depthMotionWanted, screenMotionSource } from './depth-motion.ts';
import { MOTION_FROM_DEPTH_HELP, RadianceCacheTechnique } from './radiance-cache-technique.ts';
import { DEFAULT_RADIANCE_CACHE_SETTINGS, PREPARE_SETTINGS } from './settings.ts';

describe('camera motion from depth (step F, pmndrs/gi#100)', () => {
    it('is off by default: the cache needs the host velocity, makes no depth motion and reads the host velocity', () => {
        expect(DEFAULT_RADIANCE_CACHE_SETTINGS.motionFromDepth).toBe(false);
        expect(DEFAULT_RADIANCE_CACHE_SETTINGS.motionFromDepthAlways).toBe(false);
        const technique = new RadianceCacheTechnique();
        // Needed, as before: a screen without velocity is refused by the platform, whose error names the setting.
        expect(technique.requirements.screen).toEqual({ velocity: true, albedo: false, lighting: false });
        expect(technique.requirements.missingScreenChannelHelp).toBe(MOTION_FROM_DEPTH_HELP);
        expect(MOTION_FROM_DEPTH_HELP).toContain('motionFromDepth: true');
        // prepare makes no MotionFromDepth (no pass, no texture, no pipeline), and every frame reads the host's velocity.
        expect(depthMotionWanted(DEFAULT_RADIANCE_CACHE_SETTINGS)).toBe(false);
        expect(screenMotionSource(DEFAULT_RADIANCE_CACHE_SETTINGS, true)).toBe('host');
        // Cut detection on its own makes it (it always did, inside the detector) and still reads the host's velocity.
        expect(depthMotionWanted({ ...DEFAULT_RADIANCE_CACHE_SETTINGS, cutDetection: true })).toBe(true);
        expect(screenMotionSource({ ...DEFAULT_RADIANCE_CACHE_SETTINGS, cutDetection: true }, true)).toBe('host');
    });

    it('on, only prefers the velocity, and uses depth motion only where the host has none', () => {
        const settings = { ...DEFAULT_RADIANCE_CACHE_SETTINGS, motionFromDepth: true };
        const technique = new RadianceCacheTechnique(settings);
        expect(technique.requirements.screen).toEqual({ velocity: 'preferred', albedo: false, lighting: false });
        expect(technique.requirements.missingScreenChannelHelp).toBeUndefined();
        expect(depthMotionWanted(settings)).toBe(true);
        // A host with velocity never moves by depth, whatever the setting says.
        expect(screenMotionSource(settings, true)).toBe('host');
        expect(screenMotionSource(settings, false)).toBe('depth');
    });

    it('the compare toggle moves by depth even with velocity, and asks for the velocity so three keeps drawing it', () => {
        const settings = { ...DEFAULT_RADIANCE_CACHE_SETTINGS, motionFromDepthAlways: true };
        expect(new RadianceCacheTechnique(settings).requirements.screen).toEqual({ velocity: 'preferred', albedo: false, lighting: false });
        expect(screenMotionSource(settings, true)).toBe('depth');
        expect(screenMotionSource(settings, false)).toBe('depth');
        const toggle = RADIANCE_CACHE_COMPARE_TOGGLES.find((entry) => entry.setting === 'motionFromDepthAlways');
        expect(toggle).toMatchObject({ urlName: 'rcdepthmotion', register: 'E14', defaultValue: false, capsaicin: false, restartsTechnique: true });
        // Both are read when the technique is made: the viewer makes it again when one changes.
        expect(PREPARE_SETTINGS).toContain('motionFromDepth');
        expect(PREPARE_SETTINGS).toContain('motionFromDepthAlways');
    });
});
