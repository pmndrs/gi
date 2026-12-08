/** What X1 shows and how it works: the page's explainer panel (shared/explainer.ts). Plain data; main.ts holds the example. */

import { API_PAGES, docsLink, showExplainer } from '../../shared/explainer.ts';

const FAST_PATH = docsLink('internal/design/three-composite.md#the-fast-path-a-composite-node-on-threes-pipeline', 'three-composite.md, "The fast path"');
const RENDER_TIME = docsLink('api/three.md#the-render-time-update', 'three.md, "The render-time update"');
const COUNTED_TWICE = docsLink('api/three.md#environment-light-counted-twice', 'three.md, "Environment light counted twice"');
const NO_RADIANCE = docsLink('api/platform.md#the-shading-module-the-engine-seam', 'platform.md, "The shading module"');
const D8 = docsLink('internal/design/radiance-cache.md#divergence-register', 'radiance-cache.md, D8');
const REFLECTIONS = { label: '@pmndrs/reflections: which source to use', href: 'https://github.com/pmndrs/reflections#which-source-to-use' };

// One point on the floor: its light splits into a diffuse share, which GI fills, and a specular share, which the reflections fill.
const DIAGRAM = `<svg viewBox="0 0 300 130" width="300" height="130" role="img" aria-label="Light leaving a point on a polished floor splits in two. The diffuse share, the colour times one minus F, takes GI's light. The specular share, F, takes the reflection. Each path is in one share only." fill="none" stroke="currentColor" font-size="10" font-family="system-ui, sans-serif">
  <line x1="10" y1="104" x2="290" y2="104" opacity="0.5"/>
  <circle cx="150" cy="104" r="3" fill="currentColor" stroke="none"/>
  <path d="M150 104 C120 60 90 50 60 44" stroke="#ffc878"/>
  <path d="M150 104 C140 70 130 62 118 56" stroke="#ffc878" opacity="0.6"/>
  <path d="M150 104 C160 70 170 62 182 56" stroke="#ffc878" opacity="0.6"/>
  <path d="M150 104 L240 30" stroke="#7cc4ff" stroke-width="2"/>
  <path d="M232 30 L240 30 L238 38" stroke="#7cc4ff" stroke-width="2"/>
  <text x="14" y="24" fill="#ffc878" stroke="none">diffuse: GI</text>
  <text x="14" y="36" fill="currentColor" stroke="none" opacity="0.75">colour × (1 − F) × E / π</text>
  <text x="196" y="18" fill="#7cc4ff" stroke="none">specular: reflection</text>
  <text x="222" y="50" fill="currentColor" stroke="none" opacity="0.75">F × L</text>
  <text x="40" y="122" fill="currentColor" stroke="none" opacity="0.8">polished floor: F is the specular lobe's share</text>
</svg>`;

showExplainer({
    seeing: [
        'A closed room lit by one hanging lamp. The floor is polished, a mirror hangs on the far wall, and the right-hand wall is a matte terracotta. GI is DDGI (`DDGIVolume`). The reflections come from `@pmndrs/reflections`: a box-projected probe, screen-space reflections and a ray-traced fallback, steadied by the `denoiser/ffx` denoiser.',
        'The line splits the view: GI only on the left, GI and reflections on the right. `show` also gives each one alone, and the reflections by themselves.',
        "The stats line has GI's numbers (probes, GPU time, memory, the light in the probes). After them comes the reflections' trace time: this page's own reading of their GPU timestamps, which leaves out their G-buffer and composite.",
    ],
    how: [
        'GI here is diffuse light: light that bounces off matte surfaces. It gives no glossy reflections. DDGI has no glossy lookup yet ([issue #31](https://github.com/pmndrs/gi/issues/31)), and the radiance cache has none either (D8). The reflections are a separate layer.',
        "One call draws a frame: `reflections.render(camera)`, in place of `renderer.render(scene, camera)`. It draws the scene into the reflections' G-buffer, lit by three. GI is a light on every lit material, so GI's frame runs inside that render, once per frame, and the lit image already holds GI. Then come the trace, the denoiser and the composite. gi's own composite, `ddgi()`, isn't used: it needs a scene pass of its own.",
        "Each light path is counted once. three splits a surface's light into a diffuse share and a specular share. GI's light goes into the diffuse share, which three weights by the colour × (1 − F): what the specular lobe reflects can't also be diffused. The specular share is three's environment term, which here reads the probe. The reflections' composite takes that term out (the weight three wrote to the G-buffer, times the probe looked up again) and adds the reflection back with the same weight. So `GI only` plus `reflections only` is exactly `GI + reflections`. The lamp's direct light, its highlight on the mirror included, is three's own and stays in `GI only`.",
        "The probe also holds diffuse light, which three would add on top of GI. The GI light fades it out where GI covers the surface (`replaceEnvironmentDiffuse`), so the room's bounce light is GI's alone. three's multi-scatter part of the specular reads the same input, so inside GI's volume the GI light gives that part GI's light instead. It matters on rough metals; this room has none.",
        "Screen-space reflections march the depth buffer, so they only find what is on screen and facing the camera. The green box behind the camera and the lamp over the room aren't on screen. Where a ray misses, the probe fills in: one capture of the room from its middle, projected onto the walls, so it is right for the walls and wrong for things in the room. The traced fallback sends the misses through a BVH of the scene and finds the real surface.",
        'GI-lit surfaces show lit in the reflections. A screen-space hit takes its colour from the lit image, GI included. The probe was baked after GI had warmed up, so its capture holds GI too. A traced hit on screen takes the screen\'s colour. One off screen is lit by the probe at that point, and by directional lights (this room has none), so its GI comes through the probe.',
    ],
    diagram: DIAGRAM,
    diagramCaption: "One point on the polished floor. GI's light E fills the diffuse share; the reflection's light L fills the specular share. F comes from three's own material, so the shares add up and no path is in both. A sketch.",
    tryThis: [
        'Drag the line across the mirror. On the left it is black: a metal has no diffuse share, so GI gives it nothing. On the right it shows the room.',
        'Set `show` to `reflections only` and `reflections from` to `probes + screen space`. The green box in the mirror is a smear on the back wall: it is behind the camera, so the screen has no hit and the probe fills in. Then pick `probes + screen space + traced`: the box shows where it really is.',
        "Drag `floor roughness` up. Past the tracer's roughness threshold the floor takes only the probe, and its reflection goes soft and loses the yellow box.",
        "Untick `denoiser (temporal)`: the glossy floor turns noisy. The denoiser blends over frames, so with it on, orbit quickly and watch the floor's reflection for trails.",
    ],
    tradeOffs: {
        pros: [
            { text: "Counting once costs no extra pass: GI is already in the lit image the reflections draw, since GI's frame runs inside the first lit render.", source: RENDER_TIME },
            { text: "The diffuse weight is three's own (1 − F). The plain diffuse colour, without it, reads about 4% too bright at normal incidence, and more at grazing angles.", source: FAST_PATH },
            { text: "The environment's diffuse light isn't added on top of GI: the GI light fades it out where GI covers.", source: COUNTED_TWICE },
        ],
        cons: [
            { text: "GI runs per fragment here, because gi's composite needs its own scene pass. On dense scenes that is slower: on Sponza at 1440p (low clocks), +12.0 ms per fragment against +3.9 ms for the composite's pass.", source: FAST_PATH },
            { text: 'GI gives no glossy light of its own: DDGI has no glossy lookup yet (issue #31).', source: NO_RADIANCE },
            { text: "The radiance cache has no glossy reflections either, until the platform's materials carry roughness and metalness.", source: D8 },
            {
                text: "The term taken out is the probe looked up again, not the one three added. Where the probe holds something small and bright over a dark glossy floor (the bulb's reflection here), the two differ slightly, and a few pixels go black or white. This page's own finding, for pmndrs/reflections.",
            },
            { text: "The probe is a snapshot, baked once here. It doesn't follow a moved object or lamp; screen-space and traced hits do.", source: REFLECTIONS },
        ],
    },
    api: API_PAGES.three,
    more: [REFLECTIONS, COUNTED_TWICE],
});
