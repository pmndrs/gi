/**
 * Picks which of a glTF's textures to halve, by the materials that use them
 * (issue #192, the "resolution per material" lead).
 *
 * The choice is made per material, because what decides whether a texture's
 * full resolution ever shows is where its surface sits and how densely its
 * texture is laid on it, and both belong to the material. A texture is only
 * halved when every material that uses it is on the list: halving a texture
 * that a kept material shares would take detail from that material too.
 *
 * The result is a glob of the textures' URIs, for `@gltf-transform/cli`'s
 * `resize --pattern`, which matches a texture by its name or URI. Run it on
 * the source `.gltf`, whose textures still have their file names as URIs (a
 * `.glb` written by the CLI keeps neither names nor URIs for Sponza's).
 */

import { type Document, type Material, PropertyType, type Texture } from '@gltf-transform/core';

export interface TextureChoice {
    /** The textures to halve: used only by the listed materials. */
    readonly halved: Texture[];
    /** Textures that a listed material uses but that a material not on the list shares, so they keep their resolution. */
    readonly sharedWithKept: Texture[];
    /** Listed material names that the document doesn't have (a typo, or a source that changed). */
    readonly missingMaterials: string[];
}

/** The materials (by name) that use `texture`, in any slot. */
function materialsUsing(texture: Texture): Material[] {
    return texture
        .listParents()
        .filter((parent): parent is Material => parent.propertyType === PropertyType.MATERIAL);
}

/** Sorts the document's textures by whether every material that uses them is in `materialNames`. */
export function chooseTexturesToHalve(document: Document, materialNames: readonly string[]): TextureChoice {
    const listed = new Set(materialNames);
    const present = new Set(document.getRoot().listMaterials().map((material) => material.getName()));
    const halved: Texture[] = [];
    const sharedWithKept: Texture[] = [];
    for (const texture of document.getRoot().listTextures()) {
        const users = materialsUsing(texture);
        const listedUsers = users.filter((material) => listed.has(material.getName()));
        if (listedUsers.length === 0) continue;
        if (listedUsers.length === users.length) halved.push(texture);
        else sharedWithKept.push(texture);
    }
    return { halved, sharedWithKept, missingMaterials: materialNames.filter((name) => !present.has(name)) };
}

/**
 * A glob matching exactly these textures' URIs, for `resize --pattern`, or
 * null when there are none. Throws on a texture without a URI, which the
 * pattern couldn't name.
 */
export function uriPattern(textures: readonly Texture[]): string | null {
    if (textures.length === 0) return null;
    const uris = textures.map((texture) => {
        const uri = texture.getURI();
        if (!uri) throw new Error(`texture "${texture.getName()}" has no URI, so resize --pattern can't name it`);
        if (/[{}*?[\],]/.test(uri)) throw new Error(`texture URI "${uri}" has glob characters in it`);
        return uri;
    });
    // A one-element brace list isn't expanded, so one URI stands alone.
    return uris.length === 1 ? uris[0] : `{${uris.join(',')}}`;
}
