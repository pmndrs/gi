/**
 * The user-facing docs pages keep one shape (docs-pages.ts, pmndrs/gi#121):
 * the same frontmatter, the same section order, and links that resolve,
 * from the pages, the README and the examples. Run
 * `node tools/docs/docs-pages.ts` to list every problem at once.
 */

import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
    brokenLink,
    checkDocsPages,
    checkLinksIntoDocs,
    docsPages,
    exampleLinkTargets,
    frontmatterProblems,
    headings,
    markdownLinkTargets,
    pageAnchors,
    parseFrontmatter,
    SECTIONS_WAITING_TO_MOVE,
    sectionsOutOfOrder,
    structureProblems,
} from './docs-pages.ts';
import { repositoryPath } from './public-exports.ts';

describe('the docs pages', () => {
    it('are found in docs/api and docs/guides', () => {
        const paths = docsPages().map((page) => page.path);
        expect(paths).toContain('docs/api/three.md');
        expect(paths).toContain('docs/guides/adapter.md');
    });

    for (const report of checkDocsPages()) {
        it(`${report.path} has the frontmatter, the sections and the links (node tools/docs/docs-pages.ts)`, () => {
            expect(report.problems).toEqual([]);
        });
    }

    for (const report of checkLinksIntoDocs()) {
        it(`${report.path}'s links into the repository resolve`, () => {
            expect(report.problems).toEqual([]);
        });
    }

    it('list as waiting to move only sections that are still out of place', () => {
        for (const { page, heading } of SECTIONS_WAITING_TO_MOVE) {
            const kind = docsPages().find((candidate) => candidate.path === page)?.kind;
            expect(kind, page).toBeDefined();
            const { body } = parseFrontmatter(readFileSync(repositoryPath(page), 'utf8').replaceAll('\r\n', '\n'));
            const sections = headings(body)
                .filter((found) => found.level === 2)
                .map((found) => found.text);
            const outOfOrder = sectionsOutOfOrder(kind!, sections).map((entry) => entry.heading);
            expect(outOfOrder, `"${heading}" in ${page} is in its place now: delete it from SECTIONS_WAITING_TO_MOVE`).toContain(heading);
        }
    });
});

describe('the frontmatter', () => {
    const page = { path: 'docs/api/test.md', kind: 'api' } as const;

    it('reads plain and double-quoted values', () => {
        const markdown = ['---', 'title: A page', 'description: "Says `what`: this."', 'nav: 3', '---', '', '# A page'].join('\n');
        const { fields, body, bodyStartLine } = parseFrontmatter(markdown);
        expect(fields).toEqual({ title: 'A page', description: 'Says `what`: this.', nav: '3' });
        expect(body.split('\n')[bodyStartLine - 6 + 1]).toBe('# A page');
    });

    it('refuses a missing block, an unknown field and a plain value YAML would misread', () => {
        expect(() => parseFrontmatter('# A page')).toThrow(/frontmatter block/);
        expect(() => parseFrontmatter(['---', 'order: 1', '---'].join('\n'))).toThrow(/`order`/);
        expect(() => parseFrontmatter(['---', 'title: `code` first', '---'].join('\n'))).toThrow(/double quotes/);
        expect(() => parseFrontmatter(['---', 'description: a: b.', '---'].join('\n'))).toThrow(/double quotes/);
    });

    it('needs a title, a one-sentence description, a whole-number nav, and an API page its source', () => {
        expect(frontmatterProblems(page, { title: 'T', description: 'One sentence.', nav: '1', sourcecode: 'packages/three/src' })).toEqual([]);
        const problems = frontmatterProblems(page, { description: 'x'.repeat(200), nav: 'first', sourcecode: 'packages/nowhere' });
        expect(problems.join('\n')).toMatch(/`title` is missing/);
        expect(problems.join('\n')).toMatch(/200 characters/);
        expect(problems.join('\n')).toMatch(/full stop/);
        expect(problems.join('\n')).toMatch(/whole number/);
        expect(problems.join('\n')).toMatch(/`sourcecode` must be a path/);
        expect(frontmatterProblems({ path: 'docs/guides/test.md', kind: 'guide' }, { title: 'T', description: 'D.', nav: '1' })).toEqual([]);
        expect(frontmatterProblems(page, { title: 'T', description: 'D.', nav: '1' })).toEqual(['frontmatter: `sourcecode` is missing (required on API pages)']);
    });
});

describe('the sections', () => {
    it('come in order on an API page: getting started, topics, known limits, the reference, design notes, revisions', () => {
        const ordered = ['Getting started', 'Settings', 'Memory', 'Known limits', 'Every export of `@pmndrs/gi/core`', 'Every export of `@pmndrs/gi/ddgi`', 'Design notes', 'Revisions'];
        expect(sectionsOutOfOrder('api', ordered)).toEqual([]);
        expect(sectionsOutOfOrder('api', ['The picture', 'Getting started', 'Every export of `x`', 'Saved bakes', 'Revisions']).map((entry) => entry.heading)).toEqual([
            'The picture',
            'Saved bakes',
        ]);
        expect(sectionsOutOfOrder('api', ['Settings'])[0].why).toMatch(/missing/);
    });

    it('end with "Next steps" on a guide, if anywhere', () => {
        expect(sectionsOutOfOrder('guide', ['What it does', 'Step 1', 'Next steps'])).toEqual([]);
        expect(sectionsOutOfOrder('guide', ['Next steps', 'Step 1']).map((entry) => entry.heading)).toEqual(['Step 1']);
    });

    it('start with the title, then an intro, and skip no heading level', () => {
        const page = { path: 'docs/guides/test.md', kind: 'guide' } as const;
        const good = ['', '# Title', '', 'What it is.', '', '## Step', '', '### Detail', '```ts', '# not a heading', '```'].join('\n');
        expect(structureProblems(page, { title: 'Title' }, good, 6)).toEqual([]);
        const bad = ['', '# Other', '', '## Step', '', '#### Detail'].join('\n');
        const problems = structureProblems(page, { title: 'Title' }, bad, 6).join('\n');
        expect(problems).toMatch(/repeat `title`/);
        expect(problems).toMatch(/needs an intro/);
        expect(problems).toMatch(/skips a heading level/);
    });
});

describe('the links', () => {
    it("are read from Markdown outside code, and from the examples' docsLink calls and GitHub URLs", () => {
        const markdown = ['See [`ThreeGI`](three.md#threegi) and ![a](a.png "title").', '```md', '[not](here.md)', '```', 'Inline `[no](link.md)`.'].join('\n');
        expect(markdownLinkTargets(markdown).map((link) => link.target)).toEqual(['three.md#threegi', 'a.png']);
        const source = "const A = docsLink('api/three.md#ddgivolume', 'x'); // https://github.com/pmndrs/gi/blob/main/docs/api/platform.md#quality-presets";
        expect(exampleLinkTargets(source).map((link) => link.path)).toEqual(['docs/api/three.md#ddgivolume', 'docs/api/platform.md#quality-presets']);
    });

    it("use GitHub's anchors, with -1 for a repeated heading", () => {
        const anchors = pageAnchors(['# Title', '## Every export of `@pmndrs/gi/core`', '### Saved bakes', '## Saved bakes', '<a id="custom"></a>'].join('\n'));
        expect([...anchors]).toEqual(['title', 'every-export-of-pmndrsgicore', 'saved-bakes', 'saved-bakes-1', 'custom']);
    });

    it('resolve to a file, and to a heading for an anchor', () => {
        expect(brokenLink('docs/guides/adapter.md', '../api/platform.md#quality-presets')).toBeNull();
        expect(brokenLink('docs/guides/adapter.md', '../api/platform.md#no-such-heading')).toMatch(/no heading with the anchor/);
        expect(brokenLink('docs/guides/adapter.md', '../api/nowhere.md')).toMatch(/no file/);
        expect(brokenLink('docs/guides/adapter.md', 'https://threejs.org')).toBeNull();
    });
});
