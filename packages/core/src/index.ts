// The engine-free GI platform on a bare GPUDevice: `@pmndrs/gi/core`. Techniques are
// their own workspace packages (packages/ddgi, packages/cache, packages/radiance-cascades)
// and build on it.
// This package must never import three.js or any other engine, or a technique package
// (lint enforces it).
export * from './platform';
