/** What C4 shows and how it works: the page's explainer panel (shared/explainer.ts). Plain data; main.ts holds the example. */

import { API_PAGES, docsLink, showExplainer } from '../../shared/explainer.ts';

const E9 = docsLink('internal/design/radiance-cache.md#experiment-e9-per-hit-change-reset-p62b', 'design/radiance-cache.md, "Experiment E9"');
const TASKS_P62B = { label: 'TASKS.md, P6.2b', href: 'https://github.com/pmndrs/gi/blob/main/TASKS.md' };
const DEFAULTS = docsLink('api/radiance-cache.md#the-defaults-that-matter', 'radiance-cache.md, "The defaults that matter"');
const MEMORY = docsLink('api/radiance-cache.md#memory', 'radiance-cache.md, "Memory"');
const NOTES = docsLink('NOTES.md#radiance-cache-measured-lessons', 'NOTES.md, "Radiance cache (measured lessons)"');
const LIMITS = docsLink('api/radiance-cache.md#known-limits', 'radiance-cache.md, "Known limits"');
const P65B = docsLink('internal/design/radiance-cache.md#p65b-the-switch-off-lag', 'design/radiance-cache.md, "P6.5b: the switch-off lag"');

// One cell's light after a lamp is switched off at the marker: without the reset the old light fades over frames; with it, it drops at once.
const DIAGRAM = `<svg viewBox="0 0 260 112" width="260" height="112" role="img" aria-label="A cell's light after a switch, with and without the change reset" fill="none" stroke="currentColor" font-size="10" font-family="system-ui, sans-serif">
  <line x1="20" y1="90" x2="250" y2="90" opacity="0.5"/>
  <line x1="20" y1="10" x2="20" y2="90" opacity="0.5"/>
  <line x1="80" y1="10" x2="80" y2="90" stroke-dasharray="3 3" opacity="0.6"/>
  <text x="84" y="18" fill="currentColor" stroke="none">light off</text>
  <path d="M20 28 H80 C110 72 150 86 245 88" stroke-width="2" opacity="0.5"/>
  <path d="M80 28 V86 C90 88 110 88 245 88" stroke-width="2"/>
  <text x="140" y="66" fill="currentColor" stroke="none" opacity="0.7">no reset: old light fades</text>
  <text x="90" y="106" fill="currentColor" stroke="none">reset: follows at once</text>
</svg>`;

showExplainer({
    seeing: [
        'A closed room with no sky, lit only by a ceiling lamp and a flashlight on the camera. A red box stands on the floor. The radiance cache runs on its default settings.',
        'The chart, bottom right, is the mean GI light on screen over the last 120 frames, with a marker at each change. "Settled in N frames" is this page\'s own reading: the frames until the mean stays within 5% of where it ends up, for 10 frames.',
        'The ghost view shows how far the GI light is from its average over about the last 8 frames, as a share of it. Where GI has settled it is black: differences under 4%, the noise, stay black, and a quarter is white. Light still fading out, or still filling in, shows.',
    ],
    how: [
        "Each frame's rays are noisy, so every cache keeps history: it blends this frame's light into what it saw before. That keeps the picture calm.",
        'History is also lag. A world-cache cell blends each frame into up to 16 samples of history, so after a change the old light leaves a little at a time. "Frames to settle" is how long the picture takes to stop moving after a change.',
        'Ghosting is old light left behind. Drag the box, and its shadow and its red bounce light stay where it was for a while, then fade.',
        'The change resets work from what the adapter sees change: a light switched, an object moved. Near a change, history is dropped once and the new light is taken whole, so it follows at once. There are three, all on by default, under `Change resets` in the panel. Untick one to see the lag it removes.',
        "`world cache cells` (`cellChangeReset`): a world-cache cell hit near a change drops its 16 samples of history and takes that frame's light.",
        "`second bounce` (`cellChangeResetIndirect: 'replace'`): part of the cells' reset. A reset cell's second-bounce light is replaced by the next frame's. Off, it is cut to one sample of the old light, which then fades out over about 46 frames.",
        '`all screen probes` (`probeChangeResetAll`): the screen probes keep history too, and each frame only about one probe tile in four takes new rays; the rest are carried over from the frame before. This reset reaches those, and the probes kept from off screen. Off, they hold the old light for longer after a change.',
        'The denoiser keeps history of its own, with a reset of its own, so even with all three the picture follows a little slower than the cells.',
    ],
    diagram: DIAGRAM,
    diagramCaption: "One world-cache cell after a light is switched off. A sketch, not this page's data.",
    tryThis: [
        'Untick `room light`. The chart falls after the marker. Read the settle count under it.',
        "Switch `room light` off and on with all three resets, then with `all screen probes` and `second bounce` unticked (the defaults before 29 November 2026), then with `world cache cells` unticked too. This page's own reading on an RTX 3060 laptop, three runs each: switching the light on settles in 41 to 44 frames with all three, 91 to 93 with the cells' reset alone, and 142 to 146 with none. Switching it off: 144 to 166, 248 to 256 and 333 to 348.",
        "The switch-off reads longer because the flashlight leaves only about 7% of the light, so 5% of where it ends up is about 0.3% of the step, and the last of the old light takes a while to go. As a share of the step, the same runs were within 5% after 31 to 41 frames with all three, 74 to 91 with the cells' reset alone, and 131 to 137 with none.",
        'Untick `world cache cells` alone and the picture follows as slowly as with none: the screen probes then reset onto cells that still hold the old light.',
        'Tick `ghost view`, then drag the red box somewhere else. Its old shadow and bounce light show for a moment. With the change resets off they show for longer.',
        'Orbit the camera with `flashlight` on. The light it bounces follows the beam a few frames behind.',
    ],
    tradeOffs: {
        pros: [
            { text: 'A world-cache cell follows a doubled sun in 2 frames with the reset, against 37 without it.', source: TASKS_P62B },
            { text: 'A light switched off: 20 frames against 42, to within 5%.', source: E9 },
            { text: 'The picture follows sooner too: on two-room it is within 5% of settled after 60 frames with the reset, 108 without.', source: E9 },
            { text: "A light switched off in dark-room: the denoised GI within 5% of the step after 35 frames with all three resets, 87 with the cells' reset alone.", source: P65B },
        ],
        cons: [
            { text: 'Noise rises for a short while after a change: on Sponza from 3.40% to 4.08% frame to frame.', source: DEFAULTS },
            { text: "The screen probes' and second-bounce resets add more: in the 16 frames after Sponza's sun doubles, noise 0.070 against 0.041 with the cells' reset alone.", source: P65B },
            { text: "32 MiB for each cell's last-reset frame.", source: MEMORY },
            { text: 'The picture follows slower than the cells. With the reset, the cells follow a doubled sun in 2 frames, but 16 frames after a change the picture reaches only 0.86 to 0.90 of settled on Sponza, and 0.79 to 0.83 on two-room.', source: NOTES },
            { text: 'No cache entry moves with its object yet: the light near a moved object is learnt again where it lands.', source: LIMITS },
        ],
    },
    api: API_PAGES.radianceCache,
    more: [E9, P65B],
});
