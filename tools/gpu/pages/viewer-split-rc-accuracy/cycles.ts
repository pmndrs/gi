/**
 * A Cycles reference for one view of `viewer-split-rc-accuracy`, read at the
 * page's samples, beside the page's own path tracer (`reference.ts`).
 *
 * The references are the ones every Cycles accuracy page reads
 * (`bench/references/<scene>/<bookmark>/`, gitignored; tools/reference/README.md),
 * found and loaded with the radiance-cache accuracy page's code
 * (`radiance-cache-accuracy/references.ts`): the textured render where there
 * is one, else the plain one.
 *
 * **What is compared.** A Cycles render holds no irradiance image. Its GI
 * composite (`<prefix>-gi.exr`) is radiance: Cycles' diffuse passes (the
 * light the visible surface receives, less the manifest lights' direct light)
 * times Diffuse Colour, i.e. `albedo × E / π` with Cycles' own albedo. So at
 * each sample the page turns E into the same quantity with the same albedo
 * (`weightByAlbedo`): a technique's (or the page's path tracer's) E times
 * Cycles' Diffuse Colour (`<prefix>-albedo.exr`) over π, against the GI
 * composite. The albedo is then the same on both sides and only E differs;
 * bright materials weigh more, as they do on screen (the radiance-cache page's
 * GI term is the same quantity with three's albedo). References rendered
 * before the albedo file existed (2026-12-02) fall back to GI's albedo at the
 * sample, which also counts any difference between GI's and Cycles' albedo;
 * the data says which (`albedoFrom`).
 *
 * **The view must be the page's.** The page reads the reference pixel under
 * each sample's centre, so the render's stored camera must be the bookmark's
 * and its picture the page's shape (`shotProblems`); its size may differ.
 * Otherwise the view is skipped and the reason recorded.
 *
 * **Noise.** Where the reference was combined from seed parts and the first
 * two parts' GI composites are there (`<prefix>-gi-part0.exr`, `-part1`),
 * they are read too: their difference at the samples is the reference's own
 * noise at the samples, as the path tracer's even and odd halves are.
 */

import type { CameraBookmark } from '../../../../scenes/src/manifest.ts';
import { findReferenceView, listReferenceFiles, loadReferenceImage, loadReferencePart, type ReferenceView, type SceneReferenceFiles } from '../radiance-cache-accuracy/references.ts';
import { sampleAtGrid, type SampleGrid } from './numbers.ts';
import { shotProblems } from './views.ts';

/** The albedo the reference's quantity is weighted with at the samples. */
export type AlbedoSource = 'cycles' | 'gi';

/** A Cycles reference read at a view's samples. */
export interface CyclesSamples {
    readonly view: ReferenceView;
    /** The GI composite under each sample, interleaved RGB (radiance: albedo × E / π). */
    readonly gi: Float32Array;
    /** The albedo to weight E with, per sample, interleaved RGB. */
    readonly albedo: Float32Array;
    readonly albedoFrom: AlbedoSource;
    /** The GI composites of the first two seed parts at the samples, when the folder has them. */
    readonly parts: readonly [Float32Array, Float32Array] | null;
}

/** A view the page measures without Cycles, and why. */
export interface CyclesSkipped {
    readonly reason: string;
}

/** The scenes' reference listings, read once a scene. */
const listings = new Map<string, Promise<SceneReferenceFiles>>();

/** Whether the scene has a Cycles reference for any of these bookmarks (so its lights are set up as Cycles lights them). */
export async function sceneHasCyclesReference(sceneId: string, bookmarks: readonly CameraBookmark[]): Promise<boolean> {
    const files = await listing(sceneId);
    for (const bookmark of bookmarks) if (await findReferenceView(files, sceneId, bookmark.name)) return true;
    return false;
}

function listing(sceneId: string): Promise<SceneReferenceFiles> {
    let files = listings.get(sceneId);
    if (!files) {
        files = listReferenceFiles(sceneId);
        listings.set(sceneId, files);
    }
    return files;
}

/**
 * The view's Cycles reference at the samples, or why there is none to use.
 * `giAlbedo` (GI's albedo at the samples) is the fallback albedo for
 * references without an albedo file.
 */
export async function cyclesAtSamples(
    sceneId: string,
    bookmark: CameraBookmark,
    grid: SampleGrid,
    screen: { readonly width: number; readonly height: number },
    giAlbedo: Float32Array,
): Promise<CyclesSamples | CyclesSkipped> {
    const files = await listing(sceneId);
    const view = await findReferenceView(files, sceneId, bookmark.name);
    if (!view) return { reason: `no Cycles reference in bench/references/${sceneId}/${bookmark.name}/` };
    const problems = shotProblems(view.shot.camera, bookmark, screen);
    if (problems.length > 0) return { reason: `${view.prefix}: ${problems.join('; ')}` };

    const has = (suffix: string): boolean => files.paths.has(`${bookmark.name}/${view.prefix}-${suffix}.exr`);
    const gi = sampleAtGrid(await loadReferencePart(view, 'gi'), grid, screen);
    const albedoFrom: AlbedoSource = has('albedo') ? 'cycles' : 'gi';
    const albedo = albedoFrom === 'cycles' ? sampleAtGrid(await loadReferenceImage(view, 'albedo'), grid, screen) : giAlbedo;
    const parts: [Float32Array, Float32Array] | null =
        has('gi-part0') && has('gi-part1')
            ? [sampleAtGrid(await loadReferenceImage(view, 'gi-part0'), grid, screen), sampleAtGrid(await loadReferenceImage(view, 'gi-part1'), grid, screen)]
            : null;
    return { view, gi, albedo, albedoFrom, parts };
}
