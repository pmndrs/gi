/**
 * A room for GI and reflections together (examples, X1): a floor the page
 * polishes, a mirror on the far wall, one matte terracotta wall, a hanging
 * lamp, and a few boxes, one of them behind the first camera. Scene data has
 * no roughness (the platform models diffuse albedo only), so the X1 page
 * makes the `floor` and `mirror` materials glossy on its three meshes; GI
 * reads them as they are here.
 *
 * What it is for: screen-space reflections only see what is on screen. From
 * the first camera, which looks down at the floor, the ceiling over the
 * middle of the room, the lamp and the green box behind the camera are off
 * screen, yet the floor or the mirror reflects them. The probes and the
 * ray-traced fallback fill those in.
 *
 * Layout (metres; y up, the mirror on the north wall at z = 7):
 * - the room is 6 m wide (x), 3 m high and 7 m deep (z), with 20 cm slabs;
 * - the west wall is a matte terracotta, the others off-white;
 * - the mirror, 2 m by 2 m, its bottom 0.4 m above the floor, reaches into
 *   the north wall;
 * - the lamp hangs left of centre: a dark shade under the ceiling, a small
 *   glowing bulb under it and the point light just below the bulb;
 * - a tall blue bookcase stands against the west wall, a yellow box in the
 *   middle, a low white bench against the east wall and a green box against
 *   the south wall, behind the first camera.
 */

import type { ProceduralScene } from '../scene-data';
import { SceneBuilder } from './geometry';
import { addRoomShell } from './room-shell';

/** The room's inside: x, y, z. */
export const GLOSS_ROOM_SIZE_M: readonly [number, number, number] = [6, 3, 7];
/** Material names the X1 page looks up to make them glossy. */
export const GLOSS_ROOM_MATERIALS = { floor: 'floor', mirror: 'mirror' } as const;
/** Where the lamp's point light is. */
export const GLOSS_ROOM_LAMP: readonly [number, number, number] = [1.8, 2.5, 3.2];

export function buildGlossRoom(): ProceduralScene {
    const [sizeX, sizeY, sizeZ] = GLOSS_ROOM_SIZE_M;
    const builder = new SceneBuilder();
    const wall = builder.addDiffuse('wall', [0.72, 0.7, 0.66]);
    const terracotta = builder.addDiffuse('wall-terracotta', [0.62, 0.24, 0.12]);
    const floor = builder.addDiffuse(GLOSS_ROOM_MATERIALS.floor, [0.1, 0.09, 0.085]);
    const ceiling = builder.addDiffuse('ceiling', [0.8, 0.8, 0.8]);
    const mirror = builder.addMaterial({ name: GLOSS_ROOM_MATERIALS.mirror, albedo: [0.92, 0.92, 0.92], metalness: 1 });
    const shade = builder.addDiffuse('lamp-shade', [0.12, 0.12, 0.12]);
    const bulb = builder.addMaterial({ name: 'bulb', albedo: [0.8, 0.8, 0.8], emissive: [12, 10.5, 8] });
    const blue = builder.addDiffuse('bookcase-blue', [0.1, 0.2, 0.55]);
    const yellow = builder.addDiffuse('box-yellow', [0.8, 0.6, 0.1]);
    const white = builder.addDiffuse('bench-white', [0.8, 0.8, 0.78]);
    const green = builder.addDiffuse('box-green', [0.12, 0.5, 0.18]);

    addRoomShell(builder, 'room', [0, 0, 0], [sizeX, sizeY, sizeZ], 0.2, { wall, floor, ceiling });
    // The terracotta wall: a skin over the west wall's inside face, reaching into the floor, ceiling and end walls.
    builder.addBox('wall-terracotta', terracotta, [-0.01, -0.01, -0.01], [0.02, sizeY + 0.01, sizeZ + 0.01]);
    builder.addBox('mirror', mirror, [2, 0.4, sizeZ - 0.03], [4, 2.4, sizeZ + 0.01]);

    const [lampX, lampY, lampZ] = GLOSS_ROOM_LAMP;
    builder.addBox('lamp-shade', shade, [lampX - 0.3, sizeY - 0.25, lampZ - 0.3], [lampX + 0.3, sizeY + 0.01, lampZ + 0.3]);
    // The bulb reaches 1 cm into the shade; the light hangs 14 cm under it.
    builder.addBoxCentered('lamp-bulb', bulb, [lampX, sizeY - 0.3, lampZ], [0.12, 0.12, 0.12]);
    builder.addLight({ type: 'point', label: 'lamp', color: [1, 0.92, 0.8], intensity: 14, position: [lampX, lampY, lampZ], range: 0 });

    builder.addBox('bookcase', blue, [0.02, 0, 4.4], [0.47, 2.2, 5.9]);
    builder.addBox('box-yellow', yellow, [3.9, 0, 3.6], [4.7, 0.8, 4.4]);
    builder.addBox('bench', white, [5.4, 0, 1.4], [sizeX, 0.5, 3.4]);
    builder.addBox('box-green', green, [2.3, 0, 0], [3.7, 1.1, 0.5]);

    return builder.build();
}
