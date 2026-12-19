const fs=require('fs')
const file='tools/gpu/pages/radiance-cache-variants-timing/main.ts'
let s=fs.readFileSync(file,'utf8')
if(s.includes('VITE_ASTRA_QUALITY'))throw Error('already installed')
s=s.replace('const WIDTH = 1280;',`import {readTexture} from '../radiance-cache-probes/readback.ts';
const WIDTH = 1280;`).replace('const samples = timer.takeSamples();',`const samples = timer.takeSamples();
        const tag = import.meta.env.VITE_ASTRA_QUALITY;
        if(tag){
            const out=technique.probes!;
            for(const [k,t,b] of [['irradiance',out.denoisedIrradiance??out.irradiance,8],['albedo',screen.screen.albedo!,8],['normal',screen.screen.normal,8],['depth',screen.screen.depth,4],['direct',screen.screen.lighting!,8]] as const){
                const bytes=await readTexture(device,t,b,WIDTH,HEIGHT);
                const reply=await fetch('http://127.0.0.1:53991/'+tag+'-'+k,{method:'POST',body:bytes});
                if(!reply.ok)throw Error('save failed '+k);
            }
        }`).replace('timedFrames: samples.length,',`timedFrames: samples.length,
            actualCache:technique.settings.worldCache,
            counters:technique.counters,
            denoised:!!technique.probes?.denoisedIrradiance,
            stageSamples:samples.map(f=>f.passes.map(p=>[p.name,p.gpuMs])),`)
fs.writeFileSync(file,s)
