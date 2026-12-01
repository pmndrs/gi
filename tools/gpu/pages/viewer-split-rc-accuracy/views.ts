/**
 * Which views of each scene the accuracy page measures, from
 * `VITE_SPLIT_RC_ACCURACY_VIEWS`, and which shorter reference paths it traces
 * besides the full one, from `VITE_SPLIT_RC_ACCURACY_CAPPED_BOUNCES`. Plain
 * functions, so the parsing is unit-tested (views.test.ts).
 */

/**
 * `first` (each scene's first bookmark), `all` (every bookmark), or a comma
 * list of views: a bare bookmark name picks that view in every scene that has
 * one; `scene/bookmark` picks it in that scene alone.
 */
export type ViewChoice = { readonly kind: 'first' } | { readonly kind: 'all' } | { readonly kind: 'named'; readonly entries: readonly string[] };

export function parseViewChoice(text: string): ViewChoice {
    const trimmed = text.trim();
    if (trimmed === 'first') return { kind: 'first' };
    if (trimmed === 'all') return { kind: 'all' };
    const entries = trimmed
        .split(',')
        .map((entry) => entry.trim())
        .filter(Boolean);
    if (entries.length === 0) throw new Error(`VITE_SPLIT_RC_ACCURACY_VIEWS: '${text}' is not 'first', 'all' or a list of views`);
    return { kind: 'named', entries };
}

/** Whether `entry` (a bare bookmark name or `scene/bookmark`) names `bookmark` of `sceneId`. */
function entryNames(entry: string, sceneId: string, bookmark: string): boolean {
    const slash = entry.indexOf('/');
    if (slash < 0) return entry === bookmark;
    return entry.slice(0, slash) === sceneId && entry.slice(slash + 1) === bookmark;
}

/** The bookmarks of one scene the choice picks, in the scene's order. */
export function pickViews<T extends { readonly name: string }>(choice: ViewChoice, sceneId: string, bookmarks: readonly T[]): T[] {
    switch (choice.kind) {
        case 'first':
            return bookmarks.slice(0, 1);
        case 'all':
            return [...bookmarks];
        case 'named':
            return bookmarks.filter((bookmark) => choice.entries.some((entry) => entryNames(entry, sceneId, bookmark.name)));
    }
}

/**
 * Problems with a named choice over the scenes to be run, in plain words: an
 * entry that names no view of any of them (a typo would otherwise drop the
 * view silently), and a scene of which it names no view. Empty for `first`
 * and `all`.
 */
export function viewChoiceProblems(choice: ViewChoice, scenes: readonly { readonly id: string; readonly bookmarks: readonly { readonly name: string }[] }[]): string[] {
    if (choice.kind !== 'named') return [];
    const problems: string[] = [];
    for (const entry of choice.entries) {
        const named = scenes.some((scene) => scene.bookmarks.some((bookmark) => entryNames(entry, scene.id, bookmark.name)));
        if (!named) problems.push(`'${entry}' names no view of ${scenes.map((scene) => scene.id).join(', ')}`);
    }
    for (const scene of scenes) {
        if (pickViews(choice, scene.id, scene.bookmarks).length === 0) {
            problems.push(`no view of ${scene.id} is listed (its views: ${scene.bookmarks.map((bookmark) => bookmark.name).join(', ')})`);
        }
    }
    return problems;
}

/**
 * The shorter reference paths to trace besides the full one: whole numbers
 * of rays from 1 to `bounces − 1`, in rising order, each once. A path capped
 * at n rays holds the light that reached the sample after at most n − 1
 * reflections at other surfaces (n = 1: the sky, emitters and the lights'
 * light at the surfaces the sample sees), so comparing a technique with
 * each shows which bounce count its light matches. Empty text is none.
 */
export function parseCappedBounces(text: string | null, bounces: number): number[] {
    if (text === null || text.trim() === '') return [];
    const caps = text.split(',').map((entry) => Number(entry.trim()));
    for (const cap of caps) {
        if (!Number.isInteger(cap) || cap < 1 || cap >= bounces) {
            throw new Error(`VITE_SPLIT_RC_ACCURACY_CAPPED_BOUNCES: '${text}' must list whole numbers from 1 to ${bounces - 1} (below the full reference's ${bounces} rays)`);
        }
    }
    return [...new Set(caps)].sort((a, b) => a - b);
}
