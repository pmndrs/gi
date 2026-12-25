import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
async function shaders(dir){
    const load=p=>import(pathToFileURL(resolve(dir,'packages/cache/src',p+'.ts')));
    const screen=await load('wgsl/screen-probes');
    const grid=await load('world-cache/hash-grid-wgsl');
    const pop=await load('world-cache/hash-grid-population-wgsl');
    const cap=await load('world-cache/capacity');
    const out={};
    for(const [scope,obj] of Object.entries({screen,grid,pop}))for(const [k,v] of Object.entries(obj)){
        if(k.endsWith('_WGSL') && typeof v==='string')out[scope+'.'+k]=v;
    }
    for(const multi of [true,false]){
        const layout=cap.hashGridCacheBufferLayout(cap.hashGridCacheCapacity(cap.DEFAULT_HASH_GRID_CACHE_OPTIONS),multi);
        out['grid'+multi]=grid.hashGridCacheWgsl(1,layout);
        for(const name of ['populationHeadWgsl','generateReservoirsWgsl','populateCellsWgsl','generateMultibounceReservoirsWgsl']){
            if(!multi && name.includes('Multibounce'))continue;
            out[name+multi]=pop[name](layout);
        }
    }
    return out;
}
const [left,right]=await Promise.all(process.argv.slice(2).map(shaders));
assert.deepEqual(Object.keys(left),Object.keys(right));
let errors=0;
for(const [name,src] of Object.entries(left)){
    if(src!==right[name]){
        const i=[...src].findIndex((x,i)=>right[name][i]!==x);
        console.error(name,i,JSON.stringify([src.slice(i-30,i+70),right[name].slice(i-30,i+70)]));
        errors++;
    }else console.log(name,Buffer.byteLength(src),createHash('sha256').update(src).digest('hex'));
}
assert.equal(errors,0);
console.log(Object.keys(left).length,'byte-identical generated shader sources and fragments');
