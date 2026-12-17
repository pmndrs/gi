/**
 * Which files of the `@pmndrs/sponza` package X3 loads, and where the site
 * serves them. Kept apart from place.ts so the examples' vite config
 * (tools/examples/sponza-package.ts) can read it without loading three.
 */

/**
 * The package's `standard` base and its curtains add-on, paths inside the
 * package. `standard` is the tier closest to X3's earlier copy: Intel's
 * geometry as it is (3.75 M triangles), textures at 1024, repaired tangents.
 * The package's `ultra-light` base simplifies the geometry and bakes parts
 * into normal maps, which X3's earlier copy avoided because it changed how
 * surfaces reflect (issue #92).
 */
export const SPONZA_PARTS = ['standard/sponza.gltf', 'curtains/curtains.gltf'] as const;

/** Where the examples site serves the package's files, under its base. */
export const SPONZA_SITE_FOLDER = 'assets/sponza';
