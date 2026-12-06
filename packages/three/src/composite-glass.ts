/**
 * GI behind glass in the composite (issue #12). The two ways `ddgi()` can
 * light the surfaces seen through glass, chosen by its `giBehindGlass`
 * option (composite.ts; docs/api/three.md; the decision files of
 * 2026-12-06 for issue #12).
 *
 * **The problem.** three draws glass (a material with `transmission`) after
 * the opaque surfaces, in the same scene pass. Just before the first glass
 * draw it copies the pass's colour into its viewport texture, and the glass
 * shows that copy, refracted, tinted and blurred. In a composited pass the
 * opaque surfaces leave their GI to the composite, which runs after the pass,
 * so the copy has no GI in it, and the glass then overwrites the pixel's
 * `giAlbedo`, normal and depth with its own. Whatever is behind the glass
 * gets no GI: the room seen through `glass-wall`'s pane reads black in the
 * GI term (-27% and -31% against Cycles on the dark views).
 *
 * **'split-pass', the default** ({@link GlassSplitPass}): three's public
 * API only, in the way three's own `OITPassNode` splits a pass. Only once
 * the pass is seen to hold glass, the scene pass draws the opaque surfaces
 * alone (`scenePass.transparent = false`), the composite adds GI to them
 * into a target of its own (and copies the opaque depth there), and then the
 * see-through materials are drawn on top of that, depth-tested against the
 * opaque surfaces (`renderer.opaque = false`). three's viewport copy now
 * holds the composited image, so the glass refracts, tints and blurs a scene
 * with GI in it, exactly as it does per fragment. A pass without glass keeps
 * the single-pass composite unchanged.
 *
 * **'same-pass', opt-in, three r187 only** ({@link GlassSnapshot}): no
 * second pass. When three copies the colour for the glass, the composite
 * copies the pass's `giAlbedo`, normal and depth at the same moment (a
 * backend step in three-gpu-texture.ts, the D13 kind). The glass writes its
 * transmittance into `giAlbedo` with alpha 0, and on those pixels the
 * composite adds the GI of the surface behind, from the copies, times that
 * transmittance. That treats the glass as thin: GI behind it is taken at the
 * same pixel, so it isn't refracted (glass with `thickness` bends the view)
 * or blurred (rough glass), and only the first glass layer counts.
 */

import { REVISION } from 'three';
import { DepthStencilFormat, DepthTexture, FloatType, NodeMaterial, QuadMesh, RenderTarget, RendererUtils, type Material, type Node, type NodeFrame, type Object3D, type PassNode, type Renderer, type Texture } from 'three/webgpu';
import {
    DFGLUT,
    attenuationColor,
    attenuationDistance,
    context,
    diffuseContribution,
    exp,
    log,
    mrt,
    modelScale,
    normalView,
    output,
    positionViewDirection,
    roughness,
    select,
    specularColorBlended,
    specularF90,
    texture,
    thickness,
    transmission,
    uniform,
    vec3,
} from 'three/tsl';
import { flowContextData } from './composite-mark.ts';
import { checkThreeRevision, SAME_PASS_GLASS_READER, threeGpuTexture, watchFramebufferCopies } from './three-gpu-texture.ts';

type ContextNode = ReturnType<typeof context>;
type TslNode = ReturnType<typeof vec3>;

/**
 * How `ddgi()` lights what is seen through glass (file comment):
 * - `'split-pass'` (default): opaque surfaces, then the composite, then the
 *   glass on top, once the pass is seen to hold glass. Public three API.
 * - `'same-pass'`: one pass; GI behind glass from copies taken when three
 *   copies the colour for the glass. Thin glass only; three r187 only.
 * - `'off'`: neither, the composite as before issue #12 (no GI behind glass).
 */
export type GIBehindGlass = 'split-pass' | 'same-pass' | 'off';

/** The pass's MRT names the copies follow (composite.ts exports the same names). */
const WEIGHT_OUTPUT = 'giAlbedo';
const NORMAL_OUTPUT = 'normal';

/** Whether anything in `scene` uses a material that samples the scene behind it (composite-mark.ts `samplesSceneBehind`). */
export function sceneHasGlass(scene: Object3D, samplesBehind: (material: Material) => boolean): boolean {
    let found = false;
    scene.traverse((object) => {
        if (found) return;
        const material = (object as Object3D & { material?: Material | Material[] }).material;
        if (material === undefined) return;
        found = Array.isArray(material) ? material.some(samplesBehind) : samplesBehind(material);
    });
    return found;
}

// -- 'split-pass' -------------------------------------------------------------------------------

/**
 * The split-pass mode's second half (file comment): a target holding the
 * composited colour and the opaque depth, and the see-through materials
 * drawn into it. The composite node owns one and calls {@link render} in
 * its `updateBefore`.
 */
export class GlassSplitPass {
    /** Colour: the composited scene, then the glass on top. Depth: the opaque surfaces', then the glass's. */
    readonly target: RenderTarget;
    private readonly compositeMaterial = new NodeMaterial();
    private readonly compositeQuad: QuadMesh;
    private rendererState: ReturnType<typeof RendererUtils.saveRendererState> | undefined = undefined;
    /** The pass context the second half draws with, kept while its inputs are the same (a new node would recompile every material each frame). */
    private drawContext: { node: ContextNode; rendererContext: ContextNode; rendererVersion: number; passContext: ContextNode | null; passVersion: number } | null = null;
    /**
     * The see-through materials' outputs: just `output`, with the material's
     * own blending (MRTNode's default for `output`). Not for the outputs, but
     * so this draw gets a render context of its own. three r187 shares render
     * objects between renders whose targets look alike and have no MRT
     * (`RenderContexts.get` keys on the attachment formats and the MRT node's
     * id), and rebuilds a shared object's shader whenever the renderer's
     * context node changes (`RenderObject.getDynamicCacheKey`). Without its
     * own MRT, this draw (marked context) and any other plain half-float pass
     * drawing the same glass (a per-fragment pass, a second split-pass
     * composite) would rebuild the glass's shaders every time they alternate:
     * about 9 ms of CPU per frame on glass-wall (issue #12).
     */
    private readonly drawOutputs = mrt({ output });

    constructor(private readonly scenePass: PassNode) {
        const passOutput = scenePass.getTexture('output');
        this.target = new RenderTarget(1, 1, { type: passOutput.type, depthBuffer: true });
        // MRT matches outputs to the target's textures by name ({@link drawOutputs}).
        this.target.texture.name = 'output';
        const depth = new DepthTexture(1, 1);
        const passDepth = scenePass.renderTarget.depthTexture;
        // The same depth format as the pass (three's depth24plus, or depth32float under a reversed depth buffer), so the copy is exact.
        if (passDepth) {
            depth.type = passDepth.type;
            depth.format = passDepth.format;
        }
        this.target.depthTexture = depth;
        this.compositeMaterial.name = 'GI composite under glass';
        // The quad writes every pixel's colour and depth: no depth test (compare 'always'), depth written.
        this.compositeMaterial.depthTest = false;
        this.compositeMaterial.depthWrite = true;
        this.compositeQuad = new QuadMesh(this.compositeMaterial);
        this.compositeQuad.name = 'GI composite under glass';
    }

    /**
     * What the quad draws: the composite's colour, and the opaque pass's
     * depth as the quad's own depth, so the glass drawn next is tested
     * against the opaque surfaces. Sampling the pass's depth and writing
     * another target's depth keeps the pass's depth texture out of the
     * target (a texture can't be sampled and attached in one pass).
     */
    setComposite(colour: Node, opaqueDepth: Node): void {
        this.compositeMaterial.fragmentNode = colour;
        this.compositeMaterial.depthNode = opaqueDepth;
        this.compositeMaterial.needsUpdate = true;
    }

    /** The finished image, for the pipeline: the composited scene with the glass on top. */
    outputNode(): Node {
        return texture(this.target.texture) as unknown as Node;
    }

    /**
     * Draws the second half, once per frame, from the composite's
     * `updateBefore`: the opaque pass first (three skips it if something
     * drew it already this frame), the composite into the target, then
     * every see-through material over it.
     */
    render(frame: NodeFrame): void {
        const renderer = frame.renderer as unknown as Renderer;
        const scenePass = this.scenePass;
        (frame as unknown as { updateBeforeNode(node: Node): void }).updateBeforeNode(scenePass as unknown as Node);
        this.followPass();

        const state = RendererUtils.saveRendererState(renderer, this.rendererState);
        this.rendererState = state;
        const previousContext = renderer.contextNode;
        const camera = scenePass.camera;
        const previousMask = camera.layers.mask;
        try {
            renderer.setMRT(null);
            renderer.setRenderTarget(this.target);
            renderer.autoClear = true;
            renderer.autoClearColor = true;
            renderer.autoClearDepth = true;
            renderer.opaque = true;
            renderer.transparent = true;
            this.compositeQuad.render(renderer);

            // The see-through materials: three's transparent list, glass included. Its viewport copy is now this target's colour, GI and all.
            // Nothing may be cleared: a colour background clears even without autoClear (r187 `Background.update`, `forceClear`),
            // but only the buffers whose autoClear flag is set. A background mesh is in the opaque list, which isn't drawn.
            renderer.autoClear = false;
            renderer.autoClearColor = false;
            renderer.autoClearDepth = false;
            renderer.autoClearStencil = false;
            renderer.opaque = false;
            renderer.transparent = true;
            renderer.contextNode = this.contextFor(renderer.contextNode);
            renderer.setMRT(this.drawOutputs);
            const layers = scenePass.getLayers();
            if (layers) camera.layers.mask = layers.mask;
            renderer.render(scenePass.scene, camera);
        } finally {
            camera.layers.mask = previousMask;
            renderer.contextNode = previousContext;
            RendererUtils.restoreRendererState(renderer, state);
        }
    }

    /**
     * Keeps the target the pass's size, colour type and depth format. three
     * sets the pass's colour type when it builds the pass
     * (`PassNode.setup`), so it is followed here rather than taken once.
     */
    private followPass(): void {
        const passTarget = this.scenePass.renderTarget;
        const colour = this.target.texture;
        const passColour = passTarget.texture;
        const depth = this.target.depthTexture!;
        const passDepth = passTarget.depthTexture;
        let formatChanged = false;
        if (colour.type !== passColour.type) {
            colour.type = passColour.type;
            formatChanged = true;
        }
        if (passDepth && (depth.type !== passDepth.type || depth.format !== passDepth.format)) {
            depth.type = passDepth.type;
            depth.format = passDepth.format;
            formatChanged = true;
        }
        if (this.target.width !== passTarget.width || this.target.height !== passTarget.height) this.target.setSize(passTarget.width, passTarget.height);
        else if (formatChanged) this.target.dispose();
    }

    /**
     * The pass's context (the composite's mark and the host's own keys)
     * over the renderer's, as `PassNode` merges them for its own render, so
     * the see-through materials see the same context as in the pass.
     */
    private contextFor(rendererContext: ContextNode): ContextNode {
        const passContext = this.scenePass.contextNode;
        const rendererVersion = (rendererContext as unknown as Node).version;
        const passVersion = passContext ? (passContext as unknown as Node).version : -1;
        const cached = this.drawContext;
        if (cached && cached.rendererContext === rendererContext && cached.rendererVersion === rendererVersion && cached.passContext === passContext && cached.passVersion === passVersion) return cached.node;
        const node = passContext ? context(rendererContext as unknown as Node, flowContextData(passContext)) : rendererContext;
        this.drawContext = { node, rendererContext, rendererVersion, passContext, passVersion };
        return node;
    }

    dispose(): void {
        this.target.dispose();
        this.compositeMaterial.dispose();
    }
}

// -- 'same-pass' --------------------------------------------------------------------------------

/**
 * The glass's transmittance in the same-pass mode: the share of the light
 * behind it that three's transmission passes through, as r187's
 * `PhysicalLightingModel` computes it for the viewport sample
 * (`getIBLVolumeRefraction`, then `mix(diffuse, backdrop, transmission)`):
 * `transmission × (1 − F) × diffuseContribution × attenuation`, with
 * F = `EnvironmentBRDF` (three's DFG fit) and Beer–Lambert attenuation over
 * the material's `thickness` in world units. Thin glass: the length through
 * the glass is taken as the thickness itself, not along the refracted ray.
 * Written by `giAlbedo` for glass in a same-pass composite's pass.
 */
export function thinGlassTransmittance(): TslNode {
    const dotNV = normalView.dot(positionViewDirection).clamp();
    const scale = DFGLUT({ roughness, dotNV }) as unknown as ReturnType<typeof vec3>;
    const fresnel = specularColorBlended.mul(scale.x).add(specularF90.mul(scale.y));
    // Three's model scale stretches the path through the glass; thin glass takes the mean of its axes.
    const distance = thickness.mul(modelScale.x.add(modelScale.y).add(modelScale.z).div(3));
    // three's volumeAttenuation: exp(−(−ln c / d) × distance), and none at all when d is 0 (Infinity, its default, gives exp(0)).
    const attenuation = select(attenuationDistance.notEqual(0), exp(log(attenuationColor).div(attenuationDistance).mul(distance)), vec3(1));
    return transmission.mul(fresnel.oneMinus()).mul(diffuseContribution).mul(attenuation) as unknown as TslNode;
}

/**
 * The same-pass mode's copies (file comment): the pass's `giAlbedo`,
 * normal and depth as they were when three copied the colour for the glass.
 * The composite node owns one, calls {@link update} on every render, and
 * reads the three textures and {@link valid}.
 *
 * What it changes on the pass: its depth texture becomes depth32float
 * (`FloatType`), because WebGPU can copy that format and not three's
 * default depth24plus. It refuses a multisampled pass (three's mid-pass copy
 * reads the resolve target, which isn't resolved yet) and a pass with
 * stencil (depth24plus-stencil8 can't be copied either).
 */
export class GlassSnapshot {
    /** textures[0]: `giAlbedo`; textures[1]: the normal; depthTexture: the depth. Same formats and size as the pass's. */
    readonly target: RenderTarget;
    /** 1 when this frame's pass made the copies, so the glass pixels' `giAlbedo` alpha means "take the copy"; else 0. */
    readonly valid = uniform(0);
    /** `renderer.info.frame` of the last copy. */
    private copiedFrame = -1;
    private stopWatching: (() => void) | null = null;
    private warnedFormats = false;
    private warnedSamples = false;

    constructor(
        private readonly scenePass: PassNode,
        revision: string = REVISION,
    ) {
        checkThreeRevision(revision, SAME_PASS_GLASS_READER);
        const passTarget = scenePass.renderTarget;
        const passSamples = (scenePass as unknown as { options: { samples?: number } }).options.samples ?? passTarget.samples;
        if (passSamples > 1) {
            throw new Error("@pmndrs/gi/three: giBehindGlass 'same-pass' needs a scene pass without MSAA (three's mid-pass colour copy reads a resolve target that isn't resolved yet). Use 'split-pass'.");
        }
        const passDepth = passTarget.depthTexture;
        if (!passDepth) throw new Error("@pmndrs/gi/three: giBehindGlass 'same-pass' needs the scene pass's depth texture.");
        if (passDepth.format === DepthStencilFormat) {
            throw new Error("@pmndrs/gi/three: giBehindGlass 'same-pass' can't copy a depth-stencil pass depth (WebGPU can't copy depth24plus-stencil8). Use 'split-pass'.");
        }
        // WebGPU copies depth32float, not depth24plus: the pass's depth becomes 32-bit float (D13 extension, issue #12).
        passDepth.type = FloatType;
        this.target = new RenderTarget(1, 1, { count: 2, depthBuffer: true });
        this.target.textures[0].name = 'giAlbedo under glass';
        this.target.textures[1].name = 'normal under glass';
        const depth = new DepthTexture(1, 1);
        depth.type = FloatType;
        depth.name = 'depth under glass';
        this.target.depthTexture = depth;
        this.followPassFormats();
    }

    /** The copied weight, normal and depth. */
    get weightTexture(): Texture {
        return this.target.textures[0];
    }

    get normalTexture(): Texture {
        return this.target.textures[1];
    }

    get depthTexture(): Texture {
        return this.target.depthTexture!;
    }

    /**
     * On each composite render, after the pass drew: watches three's copies
     * (the first time), keeps the copies' size and formats the pass's, and
     * sets {@link valid} for this frame.
     */
    update(renderer: Renderer): void {
        if (!this.stopWatching) this.stopWatching = watchFramebufferCopies(renderer, (encoder, copied) => this.copy(renderer, encoder, copied));
        const passTarget = this.scenePass.renderTarget;
        // three gives the pass the renderer's MSAA when it builds the pass (`PassNode.setup`), after the constructor's check.
        if (passTarget.samples > 1) {
            if (!this.warnedSamples) {
                this.warnedSamples = true;
                console.warn("@pmndrs/gi/three: giBehindGlass 'same-pass' needs a scene pass without MSAA (pass({ samples: 0 }) or a renderer without antialias); no GI behind glass. Use 'split-pass'.");
            }
            this.valid.value = 0;
            return;
        }
        const formatsChanged = this.followPassFormats();
        const sizeChanged = this.target.width !== passTarget.width || this.target.height !== passTarget.height;
        if (sizeChanged) this.target.setSize(passTarget.width, passTarget.height);
        else if (formatsChanged) this.target.dispose();
        // Allocated here, outside the scene pass, so the copy never has to make textures mid-pass.
        if (sizeChanged || formatsChanged || threeGpuTexture(renderer, this.target.textures[0]) === null) renderer.initRenderTarget(this.target);
        this.valid.value = this.copiedFrame === renderer.info.frame ? 1 : 0;
    }

    /** Copies the weight and normal targets' type and format from the pass's; true if any changed. */
    private followPassFormats(): boolean {
        let changed = false;
        const names = [WEIGHT_OUTPUT, NORMAL_OUTPUT];
        names.forEach((name, index) => {
            const source = this.scenePass.getTexture(name);
            const copy = this.target.textures[index];
            if (copy.type !== source.type || copy.format !== source.format) {
                copy.type = source.type;
                copy.format = source.format;
                changed = true;
            }
        });
        return changed;
    }

    /** Runs right after three copies a colour target mid-pass (three-gpu-texture.ts): if it was this pass's colour, copy the rest. */
    private copy(renderer: Renderer, encoder: GPUCommandEncoder, copied: GPUTexture): void {
        const scenePass = this.scenePass;
        // Only the frame's first copy is the scene without glass. three copies again for each later glass draw that
        // samples a different viewport texture: double-sided glass draws its back faces first (r187 `needsDoublePass`),
        // and its front faces then sample a copy that holds the back faces.
        if (this.copiedFrame === renderer.info.frame) return;
        if (copied !== threeGpuTexture(renderer, scenePass.getTexture('output'))) return;
        const pairs: Array<[Texture | null, Texture]> = [
            [scenePass.getTexture(WEIGHT_OUTPUT), this.target.textures[0]],
            [scenePass.getTexture(NORMAL_OUTPUT), this.target.textures[1]],
            [scenePass.renderTarget.depthTexture, this.depthTexture],
        ];
        const gpuPairs: Array<[GPUTexture, GPUTexture]> = [];
        for (const [source, destination] of pairs) {
            const sourceGpu = source ? threeGpuTexture(renderer, source) : null;
            const destinationGpu = threeGpuTexture(renderer, destination);
            // Not allocated yet (the first frame, or a resize this frame): no copy, and the composite treats glass as before.
            if (!sourceGpu || !destinationGpu || sourceGpu.width !== destinationGpu.width || sourceGpu.height !== destinationGpu.height) return;
            if (sourceGpu.format !== destinationGpu.format) {
                if (!this.warnedFormats) {
                    this.warnedFormats = true;
                    console.warn(`@pmndrs/gi/three: giBehindGlass 'same-pass' can't copy '${source!.name}' (${sourceGpu.format}) into its copy (${destinationGpu.format}); no GI behind glass this frame.`);
                }
                return;
            }
            gpuPairs.push([sourceGpu, destinationGpu]);
        }
        for (const [sourceGpu, destinationGpu] of gpuPairs) {
            encoder.copyTextureToTexture({ texture: sourceGpu }, { texture: destinationGpu }, [sourceGpu.width, sourceGpu.height, 1]);
        }
        this.copiedFrame = renderer.info.frame;
    }

    dispose(): void {
        this.stopWatching?.();
        this.stopWatching = null;
        this.target.dispose();
    }
}
