import { expect, it } from 'vitest';
import { emitterResolve } from './wgsl/emitter-lighting.ts';

it('reads all four ordered corners before weighting and preserves the default shader', () => {
    expect(emitterResolve(0, true)).toBe(emitterResolve(0, true, false));
    const fast = emitterResolve(0, true, true);
    expect(fast.match(/let tap\d\d = textureLoad/g)).toEqual(['00', '10', '01', '11'].map(c => 'let tap' + c + ' = textureLoad'));
    expect(fast.indexOf('let tap11')).toBeLessThan(fast.indexOf('let s = tap00'));
    expect(fast.match(/sum \+= weight \* vec2f\(s.x, 1\)/g)).toHaveLength(4);
});
