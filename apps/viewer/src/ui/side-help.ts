/**
 * The help for a control, shown in a box beside the panel.
 *
 * A control's help used to appear twice: as the browser's own tooltip (the
 * `title` attribute), which opens on top of the controls around the mouse,
 * and in a box stuck to the panel's bottom edge, which hid the controls
 * behind it. Both covered the thing being read about. The box now floats
 * over the picture, just outside the panel and level with the control the
 * mouse or the keyboard is on, so the panel itself stays clear.
 *
 * On a screen too narrow to have a "beside" (the panel fills a phone's
 * width) the page's CSS puts the box in a strip along the bottom instead;
 * this module only says where the control is (`--help-top`) and leaves the
 * layout to the stylesheet.
 */

/** Distance kept between the box and the window's top and bottom edges, in CSS pixels. */
const EDGE_GAP_PX = 8;

/**
 * Give `element` help text. It is read by `installSideHelp` and by screen
 * readers (`aria-description`). No `title`: the browser's tooltip would open
 * over the panel.
 */
export function setHelp<T extends HTMLElement>(element: T, text: string): T {
    element.dataset.help = text;
    element.setAttribute('aria-description', text);
    return element;
}

/**
 * Show the help of whichever control inside `panel` the mouse is over or the
 * keyboard focus is on, in `box`. The box is moved to the page's body so the
 * panel's own scrolling never clips it, and is hidden while no control with
 * help is active.
 */
export function installSideHelp(panel: HTMLElement, box: HTMLElement): void {
    box.hidden = true;
    document.body.append(box);

    const show = (target: HTMLElement | null): void => {
        const text = target?.dataset.help;
        if (target === null || text === undefined) {
            box.hidden = true;
            return;
        }
        box.textContent = text;
        box.hidden = false;
        // Level with the control, but never past the window's edges: the box
        // has to be measured after its text is set, since its height follows it.
        const lowest = window.innerHeight - box.offsetHeight - EDGE_GAP_PX;
        const top = Math.max(EDGE_GAP_PX, Math.min(target.getBoundingClientRect().top, lowest));
        box.style.setProperty('--help-top', `${top}px`);
    };
    const helpOf = (event: Event): HTMLElement | null => (event.target as HTMLElement).closest<HTMLElement>('[data-help]');

    panel.addEventListener('mouseover', (event) => show(helpOf(event)));
    panel.addEventListener('mouseleave', () => show(null));
    panel.addEventListener('focusin', (event) => show(helpOf(event)));
    panel.addEventListener('focusout', () => show(null));
    // The control moves under the box when the panel scrolls; hide rather than point at the wrong one.
    panel.addEventListener('scroll', () => show(null), { passive: true });
}
