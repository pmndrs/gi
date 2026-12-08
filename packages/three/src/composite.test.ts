import { DepthTexture, FloatType, PerspectiveCamera, Scene, Texture } from 'three';
import { describe, expect, it } from 'vitest';
import { context, mrt, normalView, output, packNormalToRGB, pass, vec3 } from 'three/tsl';
import type { Node } from 'three/webgpu';
import type { ShadingModule } from '@pmndrs/gi-core';
import { ddgi, giAlbedo, giCompositeContext, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, prepareGICompositeOutputs, type CompositeGISource, type GICompositeTextures } from './composite.ts';
import { flowContextData, hasCompositeMark } from './composite-mark.ts';
import { GILight } from './gi-light.ts';

function fakeSource(): CompositeGISource {
    const shading: ShadingModule = { techniqueId: 'fake', code: '', entryPoints: { irradiance: 'fakeIrradiance', coverage: 'fakeCoverage', debugColor: 'fakeDebugColor' }, parameters: [], provides: { radiance: false }, globalsCode: () => '', writeUniforms: () => {}, version: 1 };
    return { light: new GILight(shading) };
}

function hostTextures(): GICompositeTextures {
    return { output: new Texture(), giAlbedo: new Texture(), normal: new Texture(), depth: new DepthTexture(4, 4), camera: new PerspectiveCamera() };
}

describe('ddgi() on textures a host drew itself (issue #95)', () => {
    it('takes four textures and a camera in place of a scene pass, and marks nothing itself', () => {
        const textures = hostTextures();
        const composite = ddgi(textures, fakeSource());
        expect(composite.scenePass).toBeNull();
        expect(composite.textures).toBe(textures);
        expect(composite.occlusionNode).toBeNull();
    });

    it('still takes a scene pass, and marks it', () => {
        const scenePass = pass(new Scene(), new PerspectiveCamera());
        scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView) }));
        const composite = ddgi(scenePass, fakeSource());
        expect(composite.scenePass).toBe(scenePass);
        expect(composite.textures).toBeNull();
        expect(hasCompositeMark(flowContextData(scenePass.contextNode!))).toBe(true);
    });

    it("refuses the composite's own GTAO, which sizes itself from a pass, and takes an AO source", () => {
        expect(() => ddgi(hostTextures(), fakeSource(), { occlusion: { radius: 1 } })).toThrow(/occlusion: false or \{ source \}/);
        const source = { getTextureNode: () => vec3(1) as never };
        expect(() => ddgi(hostTextures(), fakeSource(), { occlusion: { source } })).not.toThrow();
        expect(() => ddgi(hostTextures(), fakeSource(), { occlusion: false })).not.toThrow();
    });

    it("gives the host the mark as a context node, keeping the host's own context", () => {
        expect(hasCompositeMark(flowContextData(giCompositeContext()))).toBe(true);
        const own = context({ hostKey: 7 });
        const marked = giCompositeContext(own);
        const data = flowContextData(marked);
        expect(hasCompositeMark(data)).toBe(true);
        expect(data.hostKey).toBe(7);
        // Marking twice makes no second node.
        expect(giCompositeContext(marked)).toBe(marked);
    });

    it("prepares a host's MRT as a pass's: giAlbedo blends with the material, and normal is wrapped to follow depth (#38)", () => {
        const outputs = mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView) });
        expect(prepareGICompositeOutputs(outputs)).toBe(outputs);
        const blendModes = (outputs as unknown as { blendModes: Record<string, unknown> }).blendModes;
        expect(blendModes[GI_ALBEDO_OUTPUT]).toBeDefined();
        expect(blendModes[GI_NORMAL_OUTPUT]).toBeDefined();
        expect((outputs.get(GI_NORMAL_OUTPUT) as unknown as { isGINormalOutputNode?: boolean }).isGINormalOutputNode).toBe(true);
        expect(() => prepareGICompositeOutputs(mrt({ output: output as unknown as Node }))).toThrow(/giAlbedo/);
    });
});

describe('GI behind glass (giBehindGlass, issue #12)', () => {
    function compositePass(options?: { samples: number }) {
        const scenePass = pass(new Scene(), new PerspectiveCamera(), options);
        scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView) }));
        return scenePass;
    }

    it("defaults to 'split-pass' on a scene pass, and leaves the pass's depth as three made it", () => {
        const scenePass = compositePass();
        const depthType = scenePass.renderTarget.depthTexture!.type;
        expect(ddgi(scenePass, fakeSource()).giBehindGlass).toBe('split-pass');
        expect(scenePass.renderTarget.depthTexture!.type).toBe(depthType);
        // The pass keeps drawing its transparent objects until glass shows up in it.
        expect(scenePass.transparent).toBe(true);
    });

    it("takes only 'off' on textures a host drew itself, and defaults to it", () => {
        expect(ddgi(hostTextures(), fakeSource()).giBehindGlass).toBe('off');
        expect(() => ddgi(hostTextures(), fakeSource(), { giBehindGlass: 'split-pass' })).toThrow(/giBehindGlass: 'off' only/);
        expect(() => ddgi(hostTextures(), fakeSource(), { giBehindGlass: 'same-pass' })).toThrow(/giBehindGlass: 'off' only/);
    });

    it("'same-pass' makes the pass's depth 32-bit float, so it can be copied, and refuses MSAA", () => {
        const scenePass = compositePass();
        expect(ddgi(scenePass, fakeSource(), { giBehindGlass: 'same-pass' }).giBehindGlass).toBe('same-pass');
        expect(scenePass.renderTarget.depthTexture!.type).toBe(FloatType);
        expect(() => ddgi(compositePass({ samples: 4 }), fakeSource(), { giBehindGlass: 'same-pass' })).toThrow(/without MSAA/);
    });
});
