import { describe, expect, it } from 'vitest';
import { assetsBaseFromLink, findModelUrl, modelFilesAvailable } from './model-url';

const PAGE = 'https://pmndrs.github.io/gi/viewer/?scene=sponza';

describe('assetsBaseFromLink', () => {
    it('reads an absolute address and ends it with a slash, so asset folders go under it', () => {
        expect(assetsBaseFromLink('?scene=sponza&assets=http://localhost:8080/downloads', PAGE)).toBe('http://localhost:8080/downloads/');
        expect(assetsBaseFromLink('?assets=https://example.com/gi-assets/', PAGE)).toBe('https://example.com/gi-assets/');
    });

    it('reads a relative address against the page', () => {
        expect(assetsBaseFromLink('?assets=/downloads/', PAGE)).toBe('https://pmndrs.github.io/downloads/');
    });

    it('drops the address query and fragment', () => {
        expect(assetsBaseFromLink(`?assets=${encodeURIComponent('https://example.com/a/?x=1#y')}`, PAGE)).toBe('https://example.com/a/');
    });

    it('is null without one, or for anything but http(s)', () => {
        expect(assetsBaseFromLink('?scene=sponza', PAGE)).toBeNull();
        expect(assetsBaseFromLink('?assets=', PAGE)).toBeNull();
        expect(assetsBaseFromLink('?assets=javascript:alert(1)', PAGE)).toBeNull();
        expect(assetsBaseFromLink('?assets=file:///C:/assets/downloads', PAGE)).toBeNull();
    });
});

describe('findModelUrl without anywhere to load from (a built viewer without ?assets=)', () => {
    it('says so, and how to give it a host', async () => {
        expect(modelFilesAvailable()).toBe(false);
        await expect(findModelUrl('sponza-intel', 'main_sponza_1k/NewSponza_Main_1k.gltf')).rejects.toThrow(/doesn't host.*\?assets=/);
    });
});
