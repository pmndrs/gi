import { Document } from '@gltf-transform/core';
import { describe, expect, it } from 'vitest';
import { chooseTexturesToHalve, uriPattern } from './texture-resolution.ts';

/** Three materials: `roof` and `ceiling` share a normal map, and `floor` shares its base colour with `ceiling`. */
function threeMaterials() {
    const document = new Document();
    const texture = (uri: string) => document.createTexture().setURI(uri).setMimeType('image/png');
    const roofColour = texture('textures/roof_BaseColor.png');
    const sharedNormal = texture('textures/plaster_Normal.png');
    const sharedColour = texture('textures/stone_BaseColor.png');
    const floorNormal = texture('textures/floor_Normal.png');
    document.createMaterial('roof').setBaseColorTexture(roofColour).setNormalTexture(sharedNormal);
    document.createMaterial('ceiling').setBaseColorTexture(sharedColour).setNormalTexture(sharedNormal);
    document.createMaterial('floor').setBaseColorTexture(sharedColour).setNormalTexture(floorNormal);
    return { document, roofColour, sharedNormal, sharedColour, floorNormal };
}

describe('chooseTexturesToHalve', () => {
    it('halves every texture that only listed materials use, in any slot', () => {
        const { document, roofColour, sharedNormal } = threeMaterials();
        const choice = chooseTexturesToHalve(document, ['roof', 'ceiling']);
        expect(choice.halved).toEqual([roofColour, sharedNormal]);
    });

    it('keeps a texture that a material not on the list shares, and says so', () => {
        const { document, sharedColour, floorNormal } = threeMaterials();
        const choice = chooseTexturesToHalve(document, ['roof', 'ceiling']);
        expect(choice.sharedWithKept).toEqual([sharedColour]);
        expect(choice.halved).not.toContain(floorNormal);
    });

    it('reports listed materials the document lacks', () => {
        const { document } = threeMaterials();
        expect(chooseTexturesToHalve(document, ['roof', 'lion']).missingMaterials).toEqual(['lion']);
    });
});

describe('uriPattern', () => {
    it('lists the URIs in a brace glob, or gives one URI alone, or null for none', () => {
        const { roofColour, sharedNormal } = threeMaterials();
        expect(uriPattern([roofColour, sharedNormal])).toBe('{textures/roof_BaseColor.png,textures/plaster_Normal.png}');
        expect(uriPattern([roofColour])).toBe('textures/roof_BaseColor.png');
        expect(uriPattern([])).toBeNull();
    });

    it('refuses a texture it could not name', () => {
        const document = new Document();
        expect(() => uriPattern([document.createTexture('embedded')])).toThrow(/no URI/);
        expect(() => uriPattern([document.createTexture().setURI('textures/a,b.png')])).toThrow(/glob characters/);
    });
});
