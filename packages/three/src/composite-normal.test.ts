import { MeshStandardMaterial, NormalBlending, PerspectiveCamera, Scene } from 'three';
import { describe, expect, it } from 'vitest';
import { mrt, normalView, output, packNormalToRGB, pass } from 'three/tsl';
import type { Material, Node, NodeBuilder } from 'three/webgpu';
import type { ShadingModule } from '@pmndrs/gi-core';
import { ddgi, giAlbedo, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, GINormalOutputNode } from './composite.ts';
import { GILight } from './gi-light.ts';

function fakeSource() {
    const shading: ShadingModule = { techniqueId: 'fake', code: '', entryPoints: { irradiance: 'fakeIrradiance', coverage: 'fakeCoverage', debugColor: 'fakeDebugColor' }, parameters: [], provides: { radiance: false }, globalsCode: () => '', writeUniforms: () => {}, version: 1 };
    return { light: new GILight(shading) };
}

/** The alpha a material writes to the normal target: the last value of the node's `vec4(normal, alpha)`. */
function normalAlpha(material: Material | null): number {
    const built = new GINormalOutputNode(packNormalToRGB(normalView) as unknown as Node).setup({ material } as unknown as NodeBuilder);
    // `vec4(vec3 node, number)` is a join of its two parts; the number is the second.
    const parts = (built as unknown as { nodes: { value?: number }[] }).nodes;
    return parts[parts.length - 1].value as number;
}

describe("the composite pass's normal output follows its depth (issue #38)", () => {
    it('lets a material that writes depth write its normal, transparent or not', () => {
        expect(normalAlpha(new MeshStandardMaterial())).toBe(1);
        expect(normalAlpha(new MeshStandardMaterial({ transparent: true, opacity: 0.5 }))).toBe(1);
        expect(normalAlpha(new MeshStandardMaterial({ alphaTest: 0.5 }))).toBe(1);
        // An opaque material with depthWrite off still covers what is behind it in the colour.
        expect(normalAlpha(new MeshStandardMaterial({ depthWrite: false }))).toBe(1);
    });

    it('keeps the normal behind a transparent material that writes no depth (a glTF BLEND material from GLTFLoader)', () => {
        expect(normalAlpha(new MeshStandardMaterial({ transparent: true, depthWrite: false }))).toBe(0);
    });

    it("wraps the pass's normal output once and blends its target by that alpha", () => {
        const scenePass = pass(new Scene(), new PerspectiveCamera());
        const outputs = mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView) });
        const hostNormal = outputs.get(GI_NORMAL_OUTPUT);
        scenePass.setMRT(outputs);
        ddgi(scenePass, fakeSource());
        const wrapped = outputs.get(GI_NORMAL_OUTPUT) as unknown as GINormalOutputNode;
        expect(wrapped.isGINormalOutputNode).toBe(true);
        expect(wrapped.normalNode).toBe(hostNormal);
        expect(outputs.getBlendMode(GI_NORMAL_OUTPUT).blending).toBe(NormalBlending);
        // Not premultiplied: three then blends src × alpha + dst × (1 − alpha).
        expect((outputs.getBlendMode(GI_NORMAL_OUTPUT) as { premultipliedAlpha?: boolean }).premultipliedAlpha).toBeFalsy();
        // A second composite on the same pass (or the node's own setup) wraps nothing again.
        ddgi(scenePass, fakeSource());
        expect(outputs.get(GI_NORMAL_OUTPUT)).toBe(wrapped);
    });
});
