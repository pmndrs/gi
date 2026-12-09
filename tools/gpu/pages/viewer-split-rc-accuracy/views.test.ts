import { describe, expect, it } from 'vitest';
import { parseCappedBounces, parseViewChoice, pickViews, shotProblems, viewChoiceProblems } from './views';

const cornell = { id: 'cornell-box', bookmarks: [{ name: 'front' }, { name: 'inside-from-red-wall' }] };
const twoRoom = { id: 'two-room', bookmarks: [{ name: 'lit-room' }, { name: 'through-the-doorway' }, { name: 'dark-room-leak-view' }] };

describe('the accuracy page’s views', () => {
    it('reads first and all as before', () => {
        expect(pickViews(parseViewChoice('first'), twoRoom.id, twoRoom.bookmarks)).toEqual([{ name: 'lit-room' }]);
        expect(pickViews(parseViewChoice('all'), twoRoom.id, twoRoom.bookmarks)).toEqual(twoRoom.bookmarks);
        expect(viewChoiceProblems(parseViewChoice('all'), [cornell, twoRoom])).toEqual([]);
    });

    it('picks named views, bare names in any scene and scene/view in that scene alone, in the scene’s order', () => {
        const choice = parseViewChoice('dark-room-leak-view, lit-room,cornell-box/front');
        expect(pickViews(choice, twoRoom.id, twoRoom.bookmarks)).toEqual([{ name: 'lit-room' }, { name: 'dark-room-leak-view' }]);
        expect(pickViews(choice, cornell.id, cornell.bookmarks)).toEqual([{ name: 'front' }]);
        // A scene/view entry names nothing in another scene with the same view name.
        expect(pickViews(parseViewChoice('cornell-box/front'), 'cornell-box-point', cornell.bookmarks)).toEqual([]);
        expect(viewChoiceProblems(choice, [cornell, twoRoom])).toEqual([]);
    });

    it('says when a name matches nothing and when a scene gets no view', () => {
        const problems = viewChoiceProblems(parseViewChoice('lit-rom,cornell-box/front'), [cornell, twoRoom]);
        expect(problems).toHaveLength(2);
        expect(problems[0]).toContain("'lit-rom'");
        expect(problems[1]).toContain('no view of two-room');
        expect(() => parseViewChoice(' , ')).toThrow();
    });

    it('reads the capped references as whole numbers below the full path, once each, rising', () => {
        expect(parseCappedBounces(null, 12)).toEqual([]);
        expect(parseCappedBounces('', 12)).toEqual([]);
        expect(parseCappedBounces('3, 1,2,3', 12)).toEqual([1, 2, 3]);
        expect(() => parseCappedBounces('12', 12)).toThrow();
        expect(() => parseCappedBounces('0', 12)).toThrow();
        expect(() => parseCappedBounces('1.5', 12)).toThrow();
    });
});

describe('a Cycles reference’s shot against the page’s view', () => {
    const bookmark = { position: [1, 2, 3] as const, target: [0, 1, 0] as const, fovYDeg: 50 };
    const shot = { ...bookmark, width: 1920, height: 1080 };
    const screen = { width: 1280, height: 720 };

    it('takes the bookmark’s camera at another size of the same shape', () => {
        expect(shotProblems(shot, bookmark, screen)).toEqual([]);
        expect(shotProblems({ ...shot, width: 1280, height: 720 }, bookmark, screen)).toEqual([]);
    });

    it('names a moved camera, another field of view and another shape', () => {
        expect(shotProblems({ ...shot, position: [1, 2, 3.1] }, bookmark, screen)[0]).toContain('0.100 m from the bookmark');
        expect(shotProblems({ ...shot, target: [0, 1.5, 0] }, bookmark, screen)[0]).toContain('looks at a point');
        expect(shotProblems({ ...shot, fovYDeg: 45 }, bookmark, screen)[0]).toContain('field of view');
        expect(shotProblems({ ...shot, width: 512, height: 512 }, bookmark, screen)[0]).toContain('not the page’s shape'.replace('’', "'"));
    });
});
