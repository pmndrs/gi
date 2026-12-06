/**
 * GI as an additive composite on three's post-processing pipeline (T1.14,
 * `docs/internal/design/three-composite.md`): the fast path for dense scenes, where
 * GI shaded per fragment runs many times per pixel (Sponza's sub-pixel
 * triangles: +12 ms at 1440p). Built like three r187's SSGI example:
 *
 * ```ts
 * await volume.start(renderer, scene);                 // the simple path (ddgi-volume.ts)
 * const pipeline = new RenderPipeline(renderer);
 * const scenePass = pass(scene, camera);
 * scenePass.setMRT(mrt({ output, giAlbedo, normal: packNormalToRGB(normalView) }));
 * pipeline.outputNode = ddgi(scenePass, volume);
 * ```
 *
 * `ddgi` and `giAlbedo` are the names Dennis confirmed (DECISIONS, 607c1f0).
 *
 * **A host that draws the scene itself** (issue #95: a G-buffer of its own,
 * such as `@pmndrs/reflections`' `FrameGBuffer`, instead of three's `pass()`)
 * gives `ddgi()` the same four images as textures, with the camera they were
 * drawn with, and does by hand the two things `ddgi(scenePass)` does to a
 * pass:
 *
 * ```ts
 * const outputs = mrt({ output, giAlbedo, normal: packNormalToRGB(normalView) });
 * prepareGICompositeOutputs(outputs);                // giAlbedo's blending and clear, and normal following depth
 * renderer.setMRT(outputs);
 * renderer.contextNode = giCompositeContext(renderer.contextNode);   // the mark, while this render draws
 * renderer.setRenderTarget(target);                  // three colour textures named as the outputs, and a depth texture
 * renderer.render(scene, camera);
 * const lit = ddgi({ output: target.textures[0], giAlbedo: target.textures[1], normal: target.textures[2], depth: target.depthTexture, camera }, volume);
 * ```
 *
 * The mark must be on that render only (composite-mark.ts): a render with
 * the mark and no composite after it has no GI on its opaque surfaces.
 *
 * **Why it equals per-fragment GI.** three's materials take indirect diffuse
 * light as `E × weight / π`, linear in E (r187
 * `PhysicalLightingModel.indirectDiffuse`, then `ambientOcclusion`). The
 * scene pass writes `weight` per pixel (`giAlbedo`), the GI light adds no
 * indirect diffuse on those surfaces (gi-light.ts, the composite mark), and
 * the composite evaluates E once per pixel at the same point with the same
 * normal and adds `weight × E / π` to the pass's linear HDR colour, before
 * the pipeline's tone mapping. What differs: the position comes back from
 * the depth buffer, the normal and the weight go through the pass's
 * render-target format, and at an edge a pixel holds one surface's normal
 * (no MSAA in the pass) where per-fragment shading has one per sample.
 *
 * **Which surfaces** (composite-mark.ts, `compositeTakesGI`): opaque
 * surfaces whose lighting model `giAlbedo` reproduces. Transparent and other
 * surfaces keep GI per fragment and write a weight of 0.
 *
 * **Transparent surfaces in front of composited ones.** A transparent
 * surface writes weight 0 with its own alpha, and the composite gives the
 * `giAlbedo` target the material's blending, so what's behind keeps the
 * share of its weight that its colour keeps (`1 − α` for normal blending).
 * Where that share is lit depends on whether the transparent surface writes
 * depth, and the normal target follows the depth target:
 * - *It writes depth* (three's default for a transparent material): the
 *   depth and normal targets hold the transparent surface's own, so that
 *   share of GI is evaluated at the transparent surface rather than behind
 *   it. Measured in the three-composite page.
 * - *It writes none* (`depthWrite: false`, which GLTFLoader gives every glTF
 *   BLEND material: foliage cards, decals): the depth target keeps the
 *   surface behind, so the normal target must too, or the surface behind is
 *   lit at its own position with the card's normal (issue #38). The composite
 *   wraps the pass's `normal` output for this (`GINormalOutputNode`): such a
 *   material writes it with alpha 0 and the target blends by that alpha, so
 *   the normal behind stays. Every other material writes alpha 1.
 *
 * Fog: the composite adds GI after the material's fog, so a fogged scene
 * gets un-fogged GI. Neither test scene has fog.
 *
 * **Short-range occlusion on GI, opt-in** (DECISIONS 2026-11-18, which
 * supersedes 2026-11-06's default): probes 1 m apart can't follow light that
 * changes inside small folds (Sponza's curtains read +23% against Cycles
 * without it). The composite can run three's own GTAO (`ao()`, GTAONode) on
 * the pass's depth and normal, with a 1 m radius, and multiply the GI term
 * by it, and only the GI term: direct light and the environment's light are
 * untouched. Its size follows the pass, and its `resolutionScale` is
 * relative to the pass.
 *
 * **The intended pipeline is `@pmndrs/upscaler`** (DECISIONS 2026-11-06,
 * the T1.14 default path): the scene pass and the composite at the
 * upscaler's render resolution, the upscaler bringing the result to the
 * display.
 *
 * **By default there is no occlusion, on any pass.** Until 2026-11-18 a
 * reduced (upscaled) pass got GTAO at half its resolution by default. With
 * M4's textures that darkened the scenes with little to occlude (against
 * Cycles: the textured furnace about 9% dark, −0.9% without; the furnished
 * room 14-17% dark, 5-6% without) to help the one it was made for (Sponza
 * +8-12% with it, +22-26% without, now a tuning-pass item). Hosts with
 * fold-heavy scenes opt in. Under the upscaler the measured setting is
 * `occlusion: { resolutionScale: 0.5 }`: 0.73 ms for showing GI on Sponza
 * at 2560 × 1440 (Performance), against 0.41 ms without (RTX 3060 laptop,
 * T1.14). On a full-resolution pass GTAO costs several times the
 * composite's 1.3 ms (8.0 ms at full resolution, 3.2 ms at half).
 *
 * The option `occlusion`: settings for the composite's GTAO, `false` (the
 * same as leaving it out), or an AO texture the pipeline already makes
 * (`{ source }`, a GTAONode on this pass's depth and normal) instead of
 * running a second GTAO. If the pass already applies AO to its materials (a
 * context with `getAO`, three's `builtinAOContext`), `giAlbedo` carries that
 * AO already, so adding the composite's occlusion as well darkens GI twice.
 * The same holds for the radiance cache, whose E already carries its own
 * SSGI occlusion when its `ssgi` setting is on (RC4.2; off by default):
 * leave `occlusion` off with it, or turn its SSGI off. The node warns.
 */

import { BlendMode, MaterialBlending, Node, NodeUpdateType, NormalBlending, type Camera, type MRTNode, type NodeBuilder, type PassNode, type Texture, type TextureNode } from 'three/webgpu';
import GTAONode from 'three/addons/tsl/display/GTAONode.js';
import {
    Fn,
    If,
    ambientOcclusion,
    diffuseColor,
    diffuseContribution,
    getViewPosition,
    isBackgroundDepth,
    nodeObject,
    normalView,
    positionViewDirection,
    roughness,
    sample,
    texture,
    uniform,
    unpackRGBToNormal,
    uv,
    vec3,
    vec4,
} from 'three/tsl';
import { compositeMarkContext, compositeTakesGI, compositedModel, flowContextData, hasCompositeMark, markCompositePass, type MarkablePass } from './composite-mark.ts';
import { GI_COMPOSITE_WON, ShadingModuleNodes, physicalMultiScatterWeight, sharedEntry, type GILight } from './gi-light.ts';

/** The MRT output name the composite reads the GI weight from. */
export const GI_ALBEDO_OUTPUT = 'giAlbedo';
/** The MRT output name the composite reads the normal from: `packNormalToRGB(normalView)`, as three's SSGI and GTAO examples write it. */
export const GI_NORMAL_OUTPUT = 'normal';

type TslNode = ReturnType<typeof vec3>;

/**
 * `PhysicalLightingModel`'s weights on `E / π` for GI's irradiance E, with
 * three's own scattering terms ({@link physicalMultiScatterWeight}: without
 * iridescence, which routes a material away from the composite,
 * composite-mark.ts):
 * - `diffuse`: `diffuseContribution × (1 − F_ss − F_ms)`, the share the
 *   specular lobe leaves to the diffuse layer (r187 `indirectDiffuse`, with
 *   the dielectric scattering terms `start` computes);
 * - `multiScatter`: the specular lobe's multi-scatter term, which three takes
 *   from the environment's irradiance and the GI light gives back from GI's
 *   where it replaces the environment's diffuse light (gi-light.ts, issue
 *   #96). Zero when the light doesn't replace it.
 */
function physicalIndirectWeights(replacesEnvironmentDiffuse: boolean): { diffuse: TslNode; multiScatter: TslNode | null } {
    const scattering = physicalMultiScatterWeight();
    const diffuse = diffuseContribution.mul((scattering.singleScatterDielectric as unknown as TslNode).add(scattering.multiScatterDielectric as unknown as TslNode).oneMinus()) as unknown as TslNode;
    return { diffuse, multiScatter: replacesEnvironmentDiffuse ? (scattering.multiScatter as unknown as TslNode) : null };
}

/**
 * three's occlusion of indirect specular light from the material's ambient
 * occlusion (r187 `PhysicalLightingModel.ambientOcclusion`), which the
 * multi-scatter part of the weight gets, as it does per fragment.
 */
function specularOcclusion(occlusion: TslNode): TslNode {
    const dotNV = normalView.dot(positionViewDirection).clamp();
    const exponent = roughness.mul(-16.0).oneMinus().negate().exp2();
    return occlusion.sub(dotNV.add(occlusion).pow(exponent).oneMinus()).clamp() as unknown as TslNode;
}

/** The GI light this render lights the material with, if any (camera layers and visibility decide, in `LightsNode`). */
function renderedGILight(builder: NodeBuilder): { readonly replaceEnvironmentDiffuse?: boolean } | null {
    const lightsNode = (builder as unknown as { lightsNode: { getLights(): ReadonlyArray<{ isGILight?: boolean; replaceEnvironmentDiffuse?: boolean }> } | null }).lightsNode;
    return lightsNode?.getLights().find((light) => light.isGILight === true) ?? null;
}

/**
 * The `giAlbedo` MRT node: per pixel, the weight three's lighting puts on
 * indirect diffuse light (rgb), for the composite to multiply by E / π.
 *
 * - Composited surfaces (composite-mark.ts): `diffuseContribution ×
 *   (1 − F_ss − F_ms)` for Standard and Physical materials, `diffuseColor`
 *   for Lambert and Phong, times the material's ambient occlusion (its AO
 *   map, and a pass context's AO such as GTAO's `builtinAOContext`) as three
 *   applies it to indirect diffuse. For Standard and Physical materials,
 *   plus the specular lobe's multi-scatter weight (with three's specular
 *   occlusion) when the GI light replaces the environment's diffuse light:
 *   that term is also `weight × E / π`, so the composite adds it with the
 *   diffuse (issue #96). Alpha 1.
 * - Every other surface: 0, because it shades GI itself or gets none. A
 *   transparent surface writes its alpha, so the material's blending dims
 *   what's behind it (file comment).
 *
 * Use one instance, {@link giAlbedo}, like three's `diffuseColor`.
 */
export class GIAlbedoNode extends Node {
    static get type(): string {
        return 'GIAlbedoNode';
    }

    readonly isGIAlbedoNode = true;

    constructor() {
        super('vec4');
    }

    setup(builder: NodeBuilder): Node {
        const material = builder.material;
        const light = renderedGILight(builder);
        if (!compositeTakesGI(builder) || !light) {
            const alpha = material?.transparent ? diffuseColor.a : 1;
            return vec4(0, 0, 0, alpha) as unknown as Node;
        }
        // `ambientOcclusion` holds the material's AO only when `setupAmbientOcclusion` found some; otherwise it's never written.
        const hasAmbientOcclusion = (builder.context as { ambientOcclusion?: unknown }).ambientOcclusion !== undefined;
        const materialOcclusion = ambientOcclusion as unknown as TslNode;
        let lightingWeight: TslNode;
        if (compositedModel(material) === 'physical') {
            const weights = physicalIndirectWeights(light.replaceEnvironmentDiffuse === true);
            lightingWeight = hasAmbientOcclusion ? (weights.diffuse.mul(materialOcclusion) as unknown as TslNode) : weights.diffuse;
            // The multi-scatter part is indirect specular: three occludes it its specular way (issue #96).
            if (weights.multiScatter) lightingWeight = lightingWeight.add(hasAmbientOcclusion ? weights.multiScatter.mul(specularOcclusion(materialOcclusion)) : weights.multiScatter) as unknown as TslNode;
        } else {
            const diffuse = diffuseColor.rgb as unknown as TslNode;
            lightingWeight = hasAmbientOcclusion ? (diffuse.mul(materialOcclusion) as unknown as TslNode) : diffuse;
        }
        // Zero where another probe light won the slot: that light is shaded per fragment (gi-light.ts, GI_COMPOSITE_WON).
        return vec4(lightingWeight.mul(GI_COMPOSITE_WON), 1) as unknown as Node;
    }
}

/** The weight of indirect diffuse light per pixel, for `mrt({ ..., giAlbedo })`. */
export const giAlbedo = new GIAlbedoNode();

/**
 * Where the composite finds the GI light: a started `DDGIVolume`, or a
 * `ThreeGI` (its light changes when the shading module changes shape, so
 * it's read each render).
 */
export interface CompositeGISource {
    readonly light: GILight;
}

/**
 * The pass's `normal` output with an alpha that says whether this material
 * may write it (file comment, issue #38): 0 for a transparent material that
 * writes no depth, so the target keeps the normal of the surface whose depth
 * it keeps; 1 for every other material. The composite puts it around the
 * host's own node (`packNormalToRGB(normalView)`) and gives the target
 * alpha blending ({@link configureWeightOutput}).
 */
export class GINormalOutputNode extends Node {
    static get type(): string {
        return 'GINormalOutputNode';
    }

    readonly isGINormalOutputNode = true;

    constructor(
        /** The host's normal output: the packed view-space normal in rgb. */
        readonly normalNode: Node,
    ) {
        super('vec4');
    }

    setup(builder: NodeBuilder): Node {
        const material = builder.material;
        const keepsWhatIsBehind = material !== null && material.transparent === true && material.depthWrite === false;
        return vec4(vec3(this.normalNode as unknown as TslNode), keepsWhatIsBehind ? 0 : 1) as unknown as Node;
    }
}

/**
 * Prepares a composite pass's MRT:
 * - **`giAlbedo`'s blending and clear:** a transparent surface dims the
 *   weight behind it as its blending dims the colour (file comment), and
 *   pixels with no surface keep weight 0 whatever the background colour
 *   (three clears every MRT target to the scene background otherwise).
 * - **`normal` follows depth** ({@link GINormalOutputNode}): the output is
 *   wrapped once, and its target blends by the output's own alpha
 *   (`src × α + dst × (1 − α)`, whatever the material's blending is), so a
 *   material that writes no depth leaves the normal behind it in place.
 */
function configureWeightOutput(outputs: MRTNode): void {
    outputs.setBlendMode(GI_ALBEDO_OUTPUT, new BlendMode(MaterialBlending));
    outputs.setClearColor(GI_ALBEDO_OUTPUT, 0x000000, 0);
    if (!outputs.has(GI_NORMAL_OUTPUT)) return;
    const normalOutput = outputs.get(GI_NORMAL_OUTPUT) as unknown as Node & { isGINormalOutputNode?: boolean };
    if (normalOutput.isGINormalOutputNode !== true) {
        (outputs as unknown as { outputNodes: Record<string, Node> }).outputNodes[GI_NORMAL_OUTPUT] = new GINormalOutputNode(normalOutput);
    }
    outputs.setBlendMode(GI_NORMAL_OUTPUT, new BlendMode(NormalBlending));
}

/**
 * Prepares a host's own MRT node (`mrt({ output, giAlbedo, normal })` given
 * to `renderer.setMRT`) as `ddgi(scenePass)` prepares a pass's: the
 * `giAlbedo` output's blending and clear colour, and the `normal` output
 * following depth behind materials that write none (issue #38,
 * {@link GINormalOutputNode}). For the texture form of `ddgi()` (file
 * comment). Returns the node.
 */
export function prepareGICompositeOutputs<Outputs extends MRTNode>(outputs: Outputs): Outputs {
    if (!outputs.has(GI_ALBEDO_OUTPUT)) throw new Error(`@pmndrs/gi/three: prepareGICompositeOutputs needs an MRT with a '${GI_ALBEDO_OUTPUT}' output: mrt({ output, ${GI_ALBEDO_OUTPUT}: giAlbedo, ... }).`);
    configureWeightOutput(outputs);
    return outputs;
}

/**
 * The composite's mark as a context node, for a render the host draws itself
 * (the texture form of `ddgi()`, file comment): set it as the context of that
 * render, `renderer.contextNode = giCompositeContext(renderer.contextNode)`,
 * or as the context of a pass-like object the host owns. `existing` is kept:
 * its keys reach the materials too. Materials drawn with the mark leave
 * their opaque surfaces' GI to the composite, so only the render the
 * composite reads may carry it.
 */
export function giCompositeContext(existing: Parameters<typeof compositeMarkContext>[0] = null): ReturnType<typeof compositeMarkContext> {
    return compositeMarkContext(existing);
}

/**
 * The scene as a host drew it, for the texture form of `ddgi()` (issue #95):
 * the images `ddgi(scenePass)` reads from a pass, each a three `Texture` or a
 * texture node, all the same size, and the camera they were drawn with.
 */
export interface GICompositeTextures {
    /** The scene's lit colour, linear HDR (the `output` MRT output), drawn with the composite's mark (`giCompositeContext`). */
    readonly output: Texture | TextureNode;
    /** The `giAlbedo` output, with its blending and clear (`prepareGICompositeOutputs`). */
    readonly giAlbedo: Texture | TextureNode;
    /** The packed view-space normal, `packNormalToRGB(normalView)`, prepared the same way so it follows depth. */
    readonly normal: Texture | TextureNode;
    /** The render's depth texture. */
    readonly depth: Texture | TextureNode;
    /** The camera of that render: its world matrix and inverse projection turn depth into positions. */
    readonly camera: Camera;
}

/** Whether `ddgi()`'s first argument is three's `PassNode` (the other form is {@link GICompositeTextures}). */
function isScenePass(scene: PassNode | GICompositeTextures): scene is PassNode {
    return (scene as { isPassNode?: boolean }).isPassNode === true;
}

/** A texture input as a node: a texture node as it is, a three `Texture` wrapped. */
function textureInput(input: Texture | TextureNode): TextureNode {
    return (input as { isTextureNode?: boolean }).isTextureNode === true ? (input as TextureNode) : (texture(input as Texture) as unknown as TextureNode);
}

/** The GTAO radius on the GI term, metres (view space): DECISIONS 2026-11-05, curtained Sponza option A. */
export const DEFAULT_GI_OCCLUSION_RADIUS = 1;

/** The composite's own GTAO on the GI term. Anything left out keeps three's GTAO default, except the radius. */
export interface GIOcclusionSettings {
    /** Metres, in view space. Default {@link DEFAULT_GI_OCCLUSION_RADIUS}. */
    readonly radius?: number;
    /** GTAO's resolution against the scene pass's (0.5 is half the pass's pixels, whatever the pass's own scale). Default 1. */
    readonly resolutionScale?: number;
    /** Samples per pixel (three's default 16). */
    readonly samples?: number;
}

/**
 * An AO texture the pipeline already makes, one value per pass pixel in red,
 * from this pass's depth and normal: three's GTAONode fits.
 */
export interface GIOcclusionSource {
    getTextureNode(): TextureNode;
}

export interface DDGICompositeOptions {
    /**
     * Short-range occlusion on the GI term (file comment). None by default
     * (DECISIONS 2026-11-18). Settings for the composite's own GTAO (a 1 m
     * radius unless set), `false` for none, or `{ source }` to use an AO
     * texture the pipeline already makes. The texture form of `ddgi()` takes
     * `false` or `{ source }` only: the composite's own GTAO sizes itself
     * from a pass.
     */
    readonly occlusion?: false | GIOcclusionSettings | { readonly source: GIOcclusionSource };
}

/** 1 / π: three's Lambert BRDF factor (`BRDF_Lambert`), which turns irradiance into reflected radiance. */
const RECIPROCAL_PI = 1 / Math.PI;

/**
 * Adds GI to a scene pass's colour: `output + giAlbedo × E / π` per pixel,
 * E from the GI light's shading module at the pixel's world position (from
 * depth) and normal. Shaped like three's SSGI and GTAO nodes, but it needs
 * no render target of its own: it's a pure function of the pass textures,
 * so the pipeline's own full-screen quad evaluates it.
 *
 * Marks the pass at construction (composite-mark.ts), keeping any context
 * the pass already has. If `scenePass.contextNode` is replaced later, the
 * mark would be lost and GI counted twice (per fragment and composited), so
 * the node checks at build time and on every render, merges the mark into
 * the new context, and warns once. A replacement made after the pipeline's
 * first frame still shows for one frame: the pass draws before the
 * composite's update sees it. Set the pass's context before `ddgi()`. The pass's MRT must have `giAlbedo` and `normal`
 * outputs (file comment); `setup` says so if it doesn't.
 *
 * The shader is built for the shading module of the light at build time. If
 * the module changes shape (`ThreeGI` then swaps its light), set
 * `pipeline.needsUpdate = true` to rebuild it; until then the composite
 * keeps the old module's last values and warns once.
 */
export class DDGICompositeNode extends Node {
    static get type(): string {
        return 'DDGICompositeNode';
    }

    /** The pass the composite reads, or null in the texture form (`textures`). */
    readonly scenePass: PassNode | null;
    /** The host's own images, or null in the pass form (`scenePass`). */
    readonly textures: GICompositeTextures | null;
    readonly source: CompositeGISource;
    /**
     * The composite's own GTAO on the GI term, when it makes one: change its
     * `radius.value` or `samples.value` live. Null when occlusion is off
     * (the default) or comes from the pipeline (`occlusion: { source }`).
     */
    get occlusionNode(): GTAONode | null {
        return this.ownOcclusion;
    }

    private readonly ownOcclusion: GTAONode | null = null;
    /** Where the occlusion is read from, or null for none. */
    private readonly occlusionSource: GIOcclusionSource | null = null;
    private moduleNodes: ShadingModuleNodes | null = null;
    private warnedStale = false;
    /** Warned once that the technique's own occlusion and the composite's would both apply. */
    private warnedDoubleOcclusion = false;
    /** The pass context the mark was last checked on. */
    private markedContext: PassNode['contextNode'] = null;
    private warnedLostMark = false;
    private readonly intensity = uniform(1);
    private readonly computeCoverage = uniform(1);

    constructor(scene: PassNode | GICompositeTextures, source: CompositeGISource, options: DDGICompositeOptions = {}) {
        super('vec4');
        this.source = source;
        // Each render of the pipeline's quad: the module's values and the light's settings.
        this.updateType = NodeUpdateType.RENDER;
        // Leaving `occlusion` out is the same as `false` (the file comment).
        const occlusion = options.occlusion ?? false;
        if (!isScenePass(scene)) {
            // The texture form: the host marks its render and prepares its MRT itself (file comment).
            this.scenePass = null;
            this.textures = scene;
            if (occlusion !== false) {
                if (!('source' in occlusion)) {
                    throw new Error(
                        "@pmndrs/gi/three: ddgi() with textures takes occlusion: false or { source } (an AO node made from the same depth and normal). The composite's own GTAO needs a scene pass to size itself from.",
                    );
                }
                this.occlusionSource = occlusion.source;
            }
            return;
        }
        const scenePass = scene;
        this.scenePass = scenePass;
        this.textures = null;
        if (occlusion !== false) {
            if ('source' in occlusion) {
                this.occlusionSource = occlusion.source;
            } else {
                this.ownOcclusion = makeOcclusion(scenePass, occlusion);
                this.occlusionSource = this.ownOcclusion;
            }
        }
        markCompositePass(scenePass as unknown as MarkablePass);
        this.markedContext = scenePass.contextNode;
        if (occlusion !== false && 'source' in occlusion && passAppliesAO(scenePass)) {
            console.warn(
                '@pmndrs/gi/three: ddgi() got an occlusion source, and its pass already applies AO to its materials (builtinAOContext), which giAlbedo carries: GI gets AO twice. Use one of them.',
            );
        }
        // Before the pass compiles, if its MRT is already set (the usual order); `setup` checks again.
        const outputs = scenePass.getMRT();
        if (outputs?.has(GI_ALBEDO_OUTPUT)) configureWeightOutput(outputs);
    }

    /** Merges the mark back into the pass's context if the context was replaced (the class comment). */
    private keepMark(): void {
        const scenePass = this.scenePass;
        // The texture form's render is the host's, and so is its mark.
        if (!scenePass) return;
        if (scenePass.contextNode === this.markedContext) return;
        if (!scenePass.contextNode || !hasCompositeMark(flowContextData(scenePass.contextNode))) {
            markCompositePass(scenePass as unknown as MarkablePass);
            if (!this.warnedLostMark) {
                this.warnedLostMark = true;
                console.warn('@pmndrs/gi/three: the scene pass got a new contextNode after ddgi(); the GI composite merged its mark into it again. Set the pass context before calling ddgi().');
            }
        }
        this.markedContext = scenePass.contextNode;
    }

    update(): boolean | undefined {
        this.keepMark();
        const light = this.source.light;
        this.intensity.value = light.intensity;
        this.computeCoverage.value = light.computeCoverage ? 1 : 0;
        const nodes = this.moduleNodes;
        if (!nodes) return undefined;
        if (nodes.fits(light.shading)) {
            nodes.refresh();
        } else if (!this.warnedStale) {
            this.warnedStale = true;
            console.warn('@pmndrs/gi/three: the GI shading module changed shape; set pipeline.needsUpdate = true to rebuild the GI composite.');
        }
        return undefined;
    }

    setup(builder: NodeBuilder): Node {
        void builder;
        this.keepMark();
        const scenePass = this.scenePass;
        if (scenePass) {
            const outputs = scenePass.getMRT();
            if (!outputs || !outputs.has(GI_ALBEDO_OUTPUT) || !outputs.has(GI_NORMAL_OUTPUT)) {
                throw new Error(
                    `@pmndrs/gi/three: the GI composite needs the scene pass to write '${GI_ALBEDO_OUTPUT}' and '${GI_NORMAL_OUTPUT}': ` +
                        `scenePass.setMRT(mrt({ output, ${GI_ALBEDO_OUTPUT}: giAlbedo, ${GI_NORMAL_OUTPUT}: packNormalToRGB(normalView) })).`,
                );
            }
            configureWeightOutput(outputs);
        }

        const light = this.source.light;
        this.intensity.value = light.intensity;
        this.computeCoverage.value = light.computeCoverage ? 1 : 0;
        if (this.occlusionSource && light.shading.occludesIrradiance && !this.warnedDoubleOcclusion) {
            this.warnedDoubleOcclusion = true;
            console.warn(
                `@pmndrs/gi/three: the GI technique (${light.shading.techniqueId}) already occludes its irradiance (the radiance cache's SSGI), and ddgi() was given occlusion as well: GI gets occluded twice. Leave occlusion off, or turn the technique's SSGI off.`,
            );
        }
        const moduleNodes = new ShadingModuleNodes(light.shading);
        this.moduleNodes = moduleNodes;
        this.warnedStale = false;
        const entry = sharedEntry(light.shading);

        // The four images and their camera: from the pass, or the host's own (the texture form).
        const textures = this.textures;
        const camera = scenePass ? scenePass.camera : textures!.camera;
        // By reference: three's uniforms read the matrices each render, after the pass has updated them.
        const projectionMatrixInverse = uniform(camera.projectionMatrixInverse);
        const cameraWorldMatrix = uniform(camera.matrixWorld);
        const colorTexture = scenePass ? scenePass.getTextureNode('output') : textureInput(textures!.output);
        const weightTexture = scenePass ? scenePass.getTextureNode(GI_ALBEDO_OUTPUT) : textureInput(textures!.giAlbedo);
        const normalTexture = scenePass ? scenePass.getTextureNode(GI_NORMAL_OUTPUT) : textureInput(textures!.normal);
        const depthTexture = scenePass ? scenePass.getTextureNode('depth') : textureInput(textures!.depth);
        const occlusionTexture = this.occlusionSource?.getTextureNode() ?? null;

        const composite = Fn(() => {
            const screen = uv();
            // Unnamed variables: three numbers them, so two composites in one node graph don't meet (issue #108).
            const sceneColor = colorTexture.sample(screen).toVar();
            const result = vec4(sceneColor).toVar();
            const weight = weightTexture.sample(screen).rgb.toVar();
            const depth = depthTexture.sample(screen).r;
            // Background pixels and surfaces that shade GI themselves (weight 0) skip the probe lookup.
            const lit = isBackgroundDepth(depth).not().and(weight.r.add(weight.g).add(weight.b).greaterThan(0));
            If(lit, () => {
                const viewPosition = getViewPosition(screen, depth, projectionMatrixInverse);
                const worldPosition = cameraWorldMatrix.mul(vec4(viewPosition, 1)).xyz.toVar();
                // The pass stores the view-space shading normal; the camera's world matrix turns it into world space.
                const viewNormal = unpackRGBToNormal(normalTexture.sample(screen).rgb);
                const worldNormal = cameraWorldMatrix.mul(vec4(viewNormal, 0)).xyz.normalize();
                const eye = cameraWorldMatrix.mul(vec4(0, 0, 0, 1)).xyz;
                // From the eye towards the point, as the shading module expects (gi-light.ts does the same).
                const viewDirection = worldPosition.sub(eye).normalize();
                const lighting = (
                    entry({
                        position: worldPosition,
                        normal: worldNormal,
                        viewDirection,
                        screenUV: screen,
                        computeCoverage: this.computeCoverage,
                        ...moduleNodes.resources(),
                    }) as unknown as ReturnType<typeof vec4>
                ).toVar();
                // The per-fragment path adds GI only where its coverage claims the probe slot.
                If(lighting.w.greaterThan(0), () => {
                    let irradiance = lighting.xyz.mul(this.intensity);
                    // Short-range occlusion on the GI term only (file comment).
                    if (occlusionTexture) irradiance = irradiance.mul(occlusionTexture.sample(screen).r);
                    const indirectDiffuse = weight.mul(irradiance).mul(RECIPROCAL_PI);
                    result.assign(vec4(sceneColor.rgb.add(indirectDiffuse), sceneColor.a));
                });
            });
            return result;
        });
        return composite() as unknown as Node;
    }
}

/** Whether the pass's context applies AO to its materials (three's `builtinAOContext`), which `giAlbedo` then carries. */
function passAppliesAO(scenePass: PassNode): boolean {
    const context = scenePass.contextNode;
    return context !== null && typeof flowContextData(context).getAO === 'function';
}

/**
 * three's GTAO, sized from the scene pass instead of the drawing buffer.
 * GTAONode sizes itself each frame from `renderer.getDrawingBufferSize()`
 * (its `updateBefore`), times its own `resolutionScale`. A pass drawn at a
 * reduced size (`scenePass.setResolutionScale`, as under an upscaler) would
 * then get AO at display resolution, for depth and normals that only have
 * the pass's. Here the size is the pass's (drawing buffer × the pass's scale),
 * and GTAO's own `resolutionScale` is relative to that: 0.5 is always half the
 * pass's pixels, whatever the pass's scale.
 */
class PassSizedGTAONode extends GTAONode {
    constructor(
        depthNode: Node,
        normalNode: Node,
        camera: Camera,
        private readonly scenePass: PassNode,
    ) {
        super(depthNode, normalNode, camera);
    }

    setSize(width: number, height: number): void {
        const passScale = this.scenePass.getResolutionScale();
        super.setSize(Math.max(1, Math.round(width * passScale)), Math.max(1, Math.round(height * passScale)));
    }
}

/** three's GTAO on the pass's depth and its packed view-space normal (the `normal` output), sized from the pass. */
function makeOcclusion(scenePass: PassNode, settings: GIOcclusionSettings): GTAONode {
    const normalTexture = scenePass.getTextureNode(GI_NORMAL_OUTPUT);
    const viewNormal = sample((coordinate) => unpackRGBToNormal(normalTexture.sample(coordinate).rgb));
    const node = new PassSizedGTAONode(nodeObject(scenePass.getTextureNode('depth')) as unknown as Node, nodeObject(viewNormal) as unknown as Node, scenePass.camera, scenePass);
    node.radius.value = settings.radius ?? DEFAULT_GI_OCCLUSION_RADIUS;
    if (settings.resolutionScale !== undefined) node.resolutionScale = settings.resolutionScale;
    if (settings.samples !== undefined) node.samples.value = settings.samples;
    return node;
}

/**
 * GI on a scene pass, as a node for `pipeline.outputNode`, like three's
 * `ssgi(...)` and `ao(...)`: the pass's colour plus `giAlbedo × E / π`
 * (file comment). `source` is the started `DDGIVolume` (or a `ThreeGI`): the
 * composite reads its GI light. Options: `occlusion` (GTAO on the GI term,
 * off by default, a 1 m radius when on).
 *
 * `scene` is three's `pass(scene, camera)`, or, for a host that draws the
 * scene itself, the same images as textures with their camera
 * ({@link GICompositeTextures}; the file comment says what that host sets up).
 */
export function ddgi(scene: PassNode | GICompositeTextures, source: CompositeGISource, options: DDGICompositeOptions = {}): DDGICompositeNode {
    return new DDGICompositeNode(scene, source, options);
}
