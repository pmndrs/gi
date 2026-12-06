/**
 * The shape of the user-facing docs pages, checked (pmndrs/gi#121): every
 * page in docs/api/ and docs/guides/ has the same frontmatter and the same
 * section order, and every link into them resolves, anchors included. The
 * shape and why it is this one: docs/decisions/2026-12-06-issue-121-docs-page-shape.md.
 *
 * The frontmatter is the one docs.pmnd.rs reads (pmndrs/docs, "Authoring",
 * "Frontmatter"), written as one `key: value` line per field:
 *
 *   ---
 *   title: "The three.js adapter (`@pmndrs/gi/three`)"
 *   description: One sentence that says what the page is for.
 *   nav: 1
 *   sourcecode: packages/three/src
 *   ---
 *
 * - `title` (required): the page's name. The page's one `# ` heading repeats
 *   it word for word, so GitHub shows it too and a site build can drop that
 *   heading without losing anything.
 * - `description` (required): one sentence, ending in a full stop, of at most
 *   DESCRIPTION_MAX_LENGTH characters (it becomes the page's meta description).
 * - `nav` (required): the page's place in its folder's navigation, a whole
 *   number, different for each page of a folder.
 * - `sourcecode` (required on API pages, optional on guides): the code the
 *   page describes, a path from the repository root that exists.
 *
 * No other field. A value that starts with a backtick, or holds `: ` or ` #`,
 * goes in double quotes, so the block stays valid YAML.
 *
 * After the frontmatter, the sections, in this order:
 *
 *   API page (docs/api/)                  Guide (docs/guides/)
 *   # <title>                             # <title>
 *   intro: what it is, no heading         intro: what it is for, no heading
 *   ## Getting started                    ## <the guide's sections>
 *   ## <topics: an example, options>      ## Next steps (optional)
 *   ## Known limits (optional)
 *   ## Every export of `<subpath>`
 *   ## Design notes (optional)
 *   ## Revisions (optional)
 *
 * Headings go down one level at a time (no `####` straight under a `##`).
 *
 * Run by `pnpm test` (docs-pages.test.ts), or on its own:
 *
 *   node tools/docs/docs-pages.ts      # lists every problem, exits 1 if there is one
 */

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, posix, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { headingAnchor } from '../release/package-files.ts';
import { repositoryPath } from './public-exports.ts';

/** The folders of user-facing pages, and which shape each folder's pages take. */
export const PAGE_FOLDERS = [
    { folder: 'docs/api', kind: 'api' },
    { folder: 'docs/guides', kind: 'guide' },
] as const;

export type PageKind = (typeof PAGE_FOLDERS)[number]['kind'];

/** Long enough for one plain sentence; search engines cut meta descriptions at about this length. */
export const DESCRIPTION_MAX_LENGTH = 160;

const FRONTMATTER_FIELDS = ['title', 'description', 'nav', 'sourcecode'] as const;
type FrontmatterField = (typeof FRONTMATTER_FIELDS)[number];
export type Frontmatter = Partial<Record<FrontmatterField, string>>;

/**
 * The `##` sections an API page or a guide may have by name, each with its
 * rank: a page's sections come in rising rank, and any other `##` heading is
 * a topic, ranked TOPIC_RANK. The reference sections are found by their
 * prefix, since there is one per subpath.
 */
const TOPIC_RANK = 1;
const REFERENCE_HEADING = /^Every export of `[^`]+`$/;
const API_SECTIONS: readonly { readonly heading: string | RegExp; readonly rank: number }[] = [
    { heading: 'Getting started', rank: 0 },
    { heading: 'Known limits', rank: 2 },
    { heading: REFERENCE_HEADING, rank: 3 },
    { heading: 'Design notes', rank: 4 },
    { heading: 'Revisions', rank: 5 },
];
const GUIDE_SECTIONS: readonly { readonly heading: string | RegExp; readonly rank: number }[] = [{ heading: 'Next steps', rank: 2 }];

/**
 * Sections out of the order above that are waiting to move, so the check
 * can pass in the meantime. Each says why it hasn't moved yet. The test
 * fails when a listed section is no longer out of place, so the list only
 * shrinks: delete the entry when its section moves.
 */
export const SECTIONS_WAITING_TO_MOVE: readonly { readonly page: string; readonly heading: string; readonly reason: string }[] = [
    // pmndrs/gi#216 (rotated volumes) edits these two sections' text; moving them in the same
    // change would put that pull request in conflict. They go above the reference after it merges.
    { page: 'docs/api/platform.md', heading: 'Saved bakes (DDGI)', reason: 'a topic: moves above the reference once #216 has merged' },
    { page: 'docs/api/platform.md', heading: 'Resetting offsets and states (DDGI)', reason: 'a topic: moves above the reference once #216 has merged' },
    // The platform's architecture, which belongs under "Design notes". Moved by the same follow-up,
    // so platform.md changes only in its frontmatter and headings while #216 is open.
    { page: 'docs/api/platform.md', heading: 'The picture', reason: 'design notes: moves under "Design notes" once #216 has merged' },
    { page: 'docs/api/platform.md', heading: 'The files', reason: 'design notes: moves under "Design notes" once #216 has merged' },
];

export interface DocsPage {
    /** Path from the repository root, with forward slashes. */
    readonly path: string;
    readonly kind: PageKind;
}

/** Every user-facing page, found by folder, so a new page is checked without being listed. */
export function docsPages(): DocsPage[] {
    return PAGE_FOLDERS.flatMap(({ folder, kind }) =>
        readdirSync(repositoryPath(folder))
            .filter((name) => name.endsWith('.md'))
            .sort()
            .map((name) => ({ path: `${folder}/${name}`, kind })),
    );
}

function readMarkdown(path: string): string {
    return readFileSync(repositoryPath(path), 'utf8').replaceAll('\r\n', '\n');
}

// ---------------------------------------------------------------------------
// Frontmatter

/**
 * Splits a page into its frontmatter fields and the rest. Throws when the
 * page doesn't start with a frontmatter block, or a line in it isn't one
 * `key: value` field.
 */
export function parseFrontmatter(markdown: string): { fields: Frontmatter; body: string; bodyStartLine: number } {
    const lines = markdown.split('\n');
    if (lines[0] !== '---') throw new Error('the page must start with a frontmatter block (a line `---`)');
    const end = lines.indexOf('---', 1);
    if (end < 0) throw new Error('the frontmatter block never closes (a second line `---`)');
    const fields: Frontmatter = {};
    for (const [offset, line] of lines.slice(1, end).entries()) {
        const field = /^([a-z]+): (.+)$/.exec(line);
        if (!field) throw new Error(`frontmatter line ${offset + 2} isn't one \`key: value\` field: ${line}`);
        const [, key, raw] = field;
        if (!(FRONTMATTER_FIELDS as readonly string[]).includes(key)) throw new Error(`frontmatter has \`${key}\`; the fields are ${FRONTMATTER_FIELDS.join(', ')}`);
        if (key in fields) throw new Error(`frontmatter has \`${key}\` twice`);
        fields[key as FrontmatterField] = frontmatterValue(raw.trim());
    }
    return { fields, body: lines.slice(end + 1).join('\n'), bodyStartLine: end + 2 };
}

/** A double-quoted value (JSON's string rules, which YAML's double quotes accept), or a plain one that YAML reads as the same text. */
function frontmatterValue(raw: string): string {
    if (raw.startsWith('"')) {
        if (!raw.endsWith('"') || raw.length < 2) throw new Error(`a quoted frontmatter value never closes: ${raw}`);
        return JSON.parse(raw) as string;
    }
    // YAML would read these plain values as something other than the text (a quoted string, a
    // flow list, an alias, a comment...), or not at all: they need quotes.
    if (/^[`'[\]{}&*!|>%@#,?:-]/.test(raw) || raw.includes(': ') || raw.includes(' #')) {
        throw new Error(`put this frontmatter value in double quotes: ${raw}`);
    }
    return raw;
}

/** The problems with one page's frontmatter fields. */
export function frontmatterProblems(page: DocsPage, fields: Frontmatter): string[] {
    const problems: string[] = [];
    const { title, description, nav, sourcecode } = fields;
    if (!title) problems.push('frontmatter: `title` is missing');
    if (!description) problems.push('frontmatter: `description` is missing');
    else {
        if (description.length > DESCRIPTION_MAX_LENGTH) problems.push(`frontmatter: \`description\` is ${description.length} characters; keep it to ${DESCRIPTION_MAX_LENGTH}`);
        if (!description.endsWith('.')) problems.push('frontmatter: end `description` with a full stop');
    }
    if (nav === undefined) problems.push('frontmatter: `nav` is missing');
    else if (!/^\d+$/.test(nav)) problems.push(`frontmatter: \`nav\` must be a whole number, not ${nav}`);
    if (sourcecode === undefined) {
        if (page.kind === 'api') problems.push('frontmatter: `sourcecode` is missing (required on API pages)');
    } else if (sourcecode.startsWith('/') || sourcecode.startsWith('.') || !existsSync(repositoryPath(sourcecode))) {
        problems.push(`frontmatter: \`sourcecode\` must be a path from the repository root that exists, not ${sourcecode}`);
    }
    return problems;
}

// ---------------------------------------------------------------------------
// Headings and section order

export interface Heading {
    readonly level: number;
    readonly text: string;
    /** 1-based line in the file. */
    readonly line: number;
}

/** The ATX headings outside code fences, with their lines counted from `firstLine`. */
export function headings(markdown: string, firstLine = 1): Heading[] {
    const found: Heading[] = [];
    let fence: string | null = null;
    for (const [index, line] of markdown.split('\n').entries()) {
        const fenceMarker = /^\s*(```+|~~~+)/.exec(line)?.[1];
        if (fenceMarker) {
            if (fence === null) fence = fenceMarker;
            else if (fenceMarker.startsWith(fence)) fence = null;
            continue;
        }
        if (fence !== null) continue;
        const heading = /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line);
        if (heading) found.push({ level: heading[1].length, text: heading[2], line: firstLine + index });
    }
    return found;
}

function sectionRank(kind: PageKind, heading: string): number {
    const named = (kind === 'api' ? API_SECTIONS : GUIDE_SECTIONS).find((section) =>
        typeof section.heading === 'string' ? section.heading === heading : section.heading.test(heading),
    );
    return named?.rank ?? TOPIC_RANK;
}

/**
 * The `##` sections that are out of order, each with why. For an API page,
 * every section above "Getting started" is out of place. After that, a
 * section is out of place when a section of a higher rank came before it.
 */
export function sectionsOutOfOrder(kind: PageKind, sections: readonly string[]): { heading: string; why: string }[] {
    const outOfOrder: { heading: string; why: string }[] = [];
    let start = 0;
    if (kind === 'api') {
        start = sections.indexOf('Getting started');
        if (start < 0) return [{ heading: 'Getting started', why: 'is missing: it is the first section of an API page' }];
        for (const heading of sections.slice(0, start)) outOfOrder.push({ heading, why: 'is out of order: it comes before "Getting started", which is first' });
    }
    let highest = { rank: -1, heading: '' };
    for (const heading of sections.slice(start)) {
        const rank = sectionRank(kind, heading);
        if (rank < highest.rank) outOfOrder.push({ heading, why: `is out of order: it comes after "${highest.heading}"` });
        else highest = { rank, heading };
    }
    return outOfOrder;
}

/** The problems with one page's headings, after its frontmatter. */
export function structureProblems(page: DocsPage, fields: Frontmatter, body: string, bodyStartLine: number): string[] {
    const problems: string[] = [];
    const found = headings(body, bodyStartLine);
    const titles = found.filter((heading) => heading.level === 1);
    const firstText = body.split('\n').findIndex((line) => line.trim() !== '');
    const firstHeading = found[0];
    if (titles.length !== 1) problems.push(`the page needs exactly one \`# \` heading, not ${titles.length}`);
    if (!firstHeading || firstHeading.level !== 1 || firstHeading.line !== bodyStartLine + firstText) {
        problems.push('the `# ` heading must come first, right after the frontmatter');
    } else if (fields.title !== undefined && firstHeading.text !== fields.title) {
        problems.push(`the \`# \` heading must repeat \`title\` word for word: "${firstHeading.text}" isn't "${fields.title}"`);
    }

    // The intro: some text between the title and the first section.
    const lines = body.split('\n');
    const secondHeading = found[1];
    if (firstHeading?.level === 1) {
        const introEnd = secondHeading ? secondHeading.line - bodyStartLine : lines.length;
        const intro = lines.slice(firstHeading.line - bodyStartLine + 1, introEnd);
        if (!intro.some((line) => line.trim() !== '')) problems.push('the page needs an intro, some text between the `# ` heading and the first section');
        if (secondHeading && secondHeading.level !== 2) problems.push(`line ${secondHeading.line}: the first section must be a \`## \` heading`);
    }

    for (const [index, heading] of found.entries()) {
        const previous = found[index - 1];
        if (previous && heading.level > previous.level + 1) problems.push(`line ${heading.line}: "${heading.text}" skips a heading level (${'#'.repeat(heading.level)} under ${'#'.repeat(previous.level)})`);
    }

    const sections = found.filter((heading) => heading.level === 2).map((heading) => heading.text);
    if (page.kind === 'api' && !sections.some((heading) => REFERENCE_HEADING.test(heading))) {
        problems.push('an API page needs its reference: a "## Every export of `<subpath>`" section');
    }
    const waiting = new Set(SECTIONS_WAITING_TO_MOVE.filter((entry) => entry.page === page.path).map((entry) => entry.heading));
    for (const { heading, why } of sectionsOutOfOrder(page.kind, sections)) {
        if (!waiting.has(heading)) problems.push(`section "${heading}" ${why}`);
    }
    return problems;
}

// ---------------------------------------------------------------------------
// Links

/** The anchors GitHub gives a page's headings (a repeated heading gets `-1`, `-2`...), plus any HTML `id`. */
export function pageAnchors(markdown: string): Set<string> {
    const anchors = new Set<string>();
    const seen = new Map<string, number>();
    for (const heading of headings(markdown)) {
        const base = headingAnchor(heading.text);
        const count = seen.get(base) ?? 0;
        anchors.add(count === 0 ? base : `${base}-${count}`);
        seen.set(base, count + 1);
    }
    for (const match of markdown.matchAll(/\b(?:id|name)="([^"]+)"/g)) anchors.add(match[1]);
    return anchors;
}

/** The targets of a Markdown file's links and images, outside code. */
export function markdownLinkTargets(markdown: string): { target: string; line: number }[] {
    const targets: { target: string; line: number }[] = [];
    let fence: string | null = null;
    for (const [index, line] of markdown.split('\n').entries()) {
        const fenceMarker = /^\s*(```+|~~~+)/.exec(line)?.[1];
        if (fenceMarker) {
            if (fence === null) fence = fenceMarker;
            else if (fenceMarker.startsWith(fence)) fence = null;
            continue;
        }
        if (fence !== null) continue;
        // Inline code can't hold a link, but a link's text can hold inline code: blank the code out.
        const prose = line.replace(/(`+)[\s\S]*?\1/g, 'code');
        for (const match of prose.matchAll(/\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g)) targets.push({ target: match[1], line: index + 1 });
    }
    return targets;
}

const anchorCache = new Map<string, Set<string>>();
function anchorsOf(path: string): Set<string> {
    let anchors = anchorCache.get(path);
    if (!anchors) {
        anchors = pageAnchors(readMarkdown(path));
        anchorCache.set(path, anchors);
    }
    return anchors;
}

/**
 * Why a link from `fromPath` (repository-relative) to `target` is broken, or
 * null when it resolves: the file or folder exists and, for a Markdown
 * file, the anchor is one of its headings. Absolute URLs aren't followed.
 */
export function brokenLink(fromPath: string, target: string): string | null {
    if (/^[a-z][a-z0-9+.-]*:/i.test(target) || target.startsWith('//')) return null;
    const [pathPart, anchor] = target.split('#', 2) as [string, string | undefined];
    const file = pathPart === '' ? fromPath : posix.normalize(posix.join(posix.dirname(fromPath), decodeURIComponent(pathPart)));
    if (file.startsWith('..')) return `${target} leaves the repository`;
    if (!existsSync(repositoryPath(file))) return `${target}: no file ${file}`;
    if (anchor === undefined || anchor === '') return null;
    if (!file.endsWith('.md') || statSync(repositoryPath(file)).isDirectory()) return null;
    return anchorsOf(file).has(anchor) ? null : `${target}: ${file} has no heading with the anchor #${anchor}`;
}

/** Where the examples link into the repository: `docsLink('api/three.md#x', …)` and `github.com/pmndrs/gi/blob/main/…` URLs. */
export function exampleLinkTargets(source: string): { path: string; line: number }[] {
    const found: { path: string; line: number }[] = [];
    for (const [index, line] of source.split('\n').entries()) {
        for (const match of line.matchAll(/\bdocsLink\(\s*'([^']+)'/g)) found.push({ path: `docs/${match[1]}`, line: index + 1 });
        for (const match of line.matchAll(/https:\/\/github\.com\/pmndrs\/gi\/(?:blob|tree)\/main\/([^\s)'"`]+)/g)) found.push({ path: match[1], line: index + 1 });
    }
    return found;
}

function exampleSources(directory = repositoryPath('examples')): string[] {
    return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
        const path = join(directory, entry.name);
        if (entry.isDirectory()) return entry.name === 'node_modules' || entry.name === 'dist' || entry.name === 'public' ? [] : exampleSources(path);
        return /\.(ts|tsx)$/.test(entry.name) ? [path] : [];
    });
}

// ---------------------------------------------------------------------------
// The whole check

export interface PageReport {
    readonly path: string;
    readonly problems: readonly string[];
}

/** Each user-facing page's problems: frontmatter, sections, and its links. */
export function checkDocsPages(): PageReport[] {
    const pages = docsPages();
    const reports = pages.map((page): PageReport => {
        const markdown = readMarkdown(page.path);
        let parsed: ReturnType<typeof parseFrontmatter>;
        try {
            parsed = parseFrontmatter(markdown);
        } catch (error) {
            return { path: page.path, problems: [(error as Error).message] };
        }
        const problems = [...frontmatterProblems(page, parsed.fields), ...structureProblems(page, parsed.fields, parsed.body, parsed.bodyStartLine)];
        for (const { target, line } of markdownLinkTargets(markdown)) {
            const broken = brokenLink(page.path, target);
            if (broken) problems.push(`line ${line}: broken link ${broken}`);
        }
        return { path: page.path, problems };
    });

    // nav: one place per page within a folder.
    for (const { folder } of PAGE_FOLDERS) {
        const byNav = new Map<string, string[]>();
        for (const page of pages.filter((candidate) => candidate.path.startsWith(`${folder}/`))) {
            try {
                const nav = parseFrontmatter(readMarkdown(page.path)).fields.nav;
                if (nav !== undefined) byNav.set(nav, [...(byNav.get(nav) ?? []), page.path]);
            } catch {
                // Reported with the page above.
            }
        }
        const clashes = [...byNav].filter(([, paths]) => paths.length > 1).map(([nav, paths]) => `nav ${nav} is used by ${paths.join(' and ')}`);
        if (clashes.length > 0) reports.push({ path: folder, problems: clashes });
    }
    return reports;
}

/** The README's links, and the examples' links into the repository, that don't resolve. */
export function checkLinksIntoDocs(): PageReport[] {
    const readmeProblems = markdownLinkTargets(readMarkdown('README.md')).flatMap(({ target, line }) => {
        const broken = brokenLink('README.md', target);
        return broken ? [`line ${line}: broken link ${broken}`] : [];
    });
    const reports: PageReport[] = [{ path: 'README.md', problems: readmeProblems }];
    for (const file of exampleSources()) {
        const path = relative(repositoryPath('.'), file).replaceAll('\\', '/');
        const problems = exampleLinkTargets(readFileSync(file, 'utf8')).flatMap(({ path: target, line }) => {
            const broken = brokenLink('', target);
            return broken ? [`line ${line}: broken link ${broken}`] : [];
        });
        if (problems.length > 0) reports.push({ path, problems });
    }
    return reports;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    let failed = false;
    for (const report of [...checkDocsPages(), ...checkLinksIntoDocs()]) {
        if (report.problems.length === 0) continue;
        failed = true;
        console.log(report.path);
        for (const problem of report.problems) console.log(`  ${problem}`);
    }
    if (!failed) console.log(`${docsPages().length} pages in ${PAGE_FOLDERS.map(({ folder }) => folder).join(' and ')}: frontmatter, sections and links all fine`);
    process.exitCode = failed ? 1 : 0;
}
