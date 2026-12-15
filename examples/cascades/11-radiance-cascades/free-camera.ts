import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/** Metres a second the keys move the camera; Shift multiplies it. */
const WALK_SPEED = 3;
const RUN_FACTOR = 3;
/** How far ahead of the camera the point it orbits is put when the free camera takes over. */
const ORBIT_DISTANCE = 3;

const MOVE_KEYS: Record<string, [right: number, up: number, forward: number]> = {
    KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyE: [0, 1, 0], KeyQ: [0, -1, 0],
    ArrowUp: [0, 0, 1], ArrowDown: [0, 0, -1], ArrowLeft: [-1, 0, 0], ArrowRight: [1, 0, 0],
};

/**
 * A camera the viewer moves by hand, for judging both solvers in motion the
 * way a person would move: drag to orbit, wheel to zoom, right-drag to pan
 * (three's `OrbitControls`), and W A S D (or the arrows) to walk, Q and E
 * down and up, Shift to go faster. The keys move the camera and the point it
 * orbits together, so walking does not change where a drag turns about.
 */
export function createFreeCamera(camera: THREE.PerspectiveCamera, canvas: HTMLElement) {
    const controls = new OrbitControls(camera, canvas);
    controls.enabled = false;
    controls.enableDamping = true;
    const held = new Set<string>();
    const forward = new THREE.Vector3(), right = new THREE.Vector3(), step = new THREE.Vector3();

    function typing(target: EventTarget | null): boolean {
        return target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(target.tagName);
    }
    addEventListener('keydown', event => {
        if (!controls.enabled || typing(event.target) || !(event.code in MOVE_KEYS || event.code.startsWith('Shift'))) return;
        held.add(event.code);
        event.preventDefault();
    });
    addEventListener('keyup', event => { held.delete(event.code); });
    addEventListener('blur', () => { held.clear(); });

    return {
        get enabled() { return controls.enabled; },
        /** Takes the camera over from where it is now, or hands it back to the scene's own route. */
        setEnabled(enabled: boolean) {
            if (enabled && !controls.enabled) {
                camera.getWorldDirection(forward);
                controls.target.copy(camera.position).addScaledVector(forward, ORBIT_DISTANCE);
            }
            if (!enabled) held.clear();
            controls.enabled = enabled;
        },
        /** Moves the camera for the keys held over `seconds`, then lets the orbit controls settle. */
        update(seconds: number) {
            if (!controls.enabled) return;
            camera.getWorldDirection(forward);
            right.crossVectors(forward, camera.up).normalize();
            step.set(0, 0, 0);
            for (const code of held) {
                const move = MOVE_KEYS[code];
                if (move) step.addScaledVector(right, move[0]).addScaledVector(camera.up, move[1]).addScaledVector(forward, move[2]);
            }
            if (step.lengthSq() > 0) {
                const run = held.has('ShiftLeft') || held.has('ShiftRight') ? RUN_FACTOR : 1;
                step.normalize().multiplyScalar(WALK_SPEED * run * Math.min(seconds, 0.1));
                camera.position.add(step);
                controls.target.add(step);
            }
            controls.update();
        },
    };
}
