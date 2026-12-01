/**
 * Which screen channels the attached techniques read (RC1.1): the union of
 * their `requirements.screen`, for `GIPlatform.screenNeeds`, and the check
 * `encodeScreen` makes before handing a screen to them.
 */

import type { FrameScreen, OptionalScreenChannel } from '../contract/frame.ts';
import type { ScreenNeeds } from '../contract/platform.ts';
import type { ScreenChannelNeed, TechniqueRequirements } from '../contract/technique.ts';

/** The optional channels, in the order messages list them. */
export const OPTIONAL_SCREEN_CHANNELS: readonly OptionalScreenChannel[] = ['velocity', 'albedo', 'instance', 'lighting'];

export const NO_SCREEN_NEEDS: ScreenNeeds = { screen: false, velocity: false, albedo: false, instance: false, lighting: false };

/** A request's value as a need: anything but `true` and `'preferred'` is no need. */
function channelNeed(requested: ScreenChannelNeed | undefined): ScreenChannelNeed {
    return requested === true || requested === 'preferred' ? requested : false;
}

/** The stronger of two needs: `true` over `'preferred'` over `false`. */
function strongerNeed(a: ScreenChannelNeed, b: ScreenChannelNeed): ScreenChannelNeed {
    if (a === true || b === true) return true;
    return a === 'preferred' || b === 'preferred' ? 'preferred' : false;
}

/** One technique's screen requirement as a `ScreenNeeds`. */
export function screenNeedsOf(requirements: TechniqueRequirements): ScreenNeeds {
    const screen = requirements.screen;
    if (screen === undefined || screen === false) return NO_SCREEN_NEEDS;
    if (screen === true) return { ...NO_SCREEN_NEEDS, screen: true };
    return {
        screen: true,
        velocity: channelNeed(screen.velocity),
        albedo: channelNeed(screen.albedo),
        instance: channelNeed(screen.instance),
        lighting: channelNeed(screen.lighting),
    };
}

/** The union of several techniques' screen requirements: each channel at the strongest need for it. */
export function mergeScreenNeeds(all: readonly TechniqueRequirements[]): ScreenNeeds {
    let merged = NO_SCREEN_NEEDS;
    for (const requirements of all) {
        const needs = screenNeedsOf(requirements);
        merged = {
            screen: merged.screen || needs.screen,
            velocity: strongerNeed(merged.velocity, needs.velocity),
            albedo: strongerNeed(merged.albedo, needs.albedo),
            instance: strongerNeed(merged.instance, needs.instance),
            lighting: strongerNeed(merged.lighting, needs.lighting),
        };
    }
    return merged;
}

/**
 * The channels `needs` can't do without (`true`) that `screen` doesn't have,
 * in a fixed order. A `'preferred'` channel may be missing.
 */
export function missingScreenChannels(needs: ScreenNeeds, screen: FrameScreen): OptionalScreenChannel[] {
    return OPTIONAL_SCREEN_CHANNELS.filter((channel) => needs[channel] === true && screen[channel] === undefined);
}
