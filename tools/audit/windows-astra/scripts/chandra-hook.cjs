const fs=require('fs'),file='tools/gpu/pages/rc-chandra/main.ts'
let s=fs.readFileSync(file,'utf8')
if(s.includes('ASTRA_CH'))throw Error('already installed')
s=s.replace('const original = new Float32Array',`const tag=import.meta.env.VITE_ASTRA_CH;
    if(tag){
        const restore=new Map();
        scene.traverse(o=>{
            if(!(o instanceof THREE.Mesh))return;
            restore.set(o,o.material);
            const cls=o.name.includes("sponza_328")?2:o.name.includes("sponza_322")?3:1;
            o.material=new THREE.MeshBasicMaterial({color:new THREE.Color(cls,0,0),side:THREE.DoubleSide,toneMapped:false});
        })
        const maskTarget=new THREE.RenderTarget(width,height,{type:THREE.HalfFloatType,depthBuffer:true});
        renderer.setRenderTarget(maskTarget);
        renderer.render(scene,camera);
        renderer.setRenderTarget(null);
        const raw=await renderer.readRenderTargetPixelsAsync(maskTarget,0,0,width,height);
        const half=new Uint16Array(raw.buffer,raw.byteOffset,raw.byteLength/2);
        const primaryMask=Uint8Array.from({length:width*height},(_,i)=>Math.round(THREE.DataUtils.fromHalfFloat(half[4*i])));
        restore.forEach((m,o)=>{o.material.dispose();o.material=m});
        maskTarget.dispose();
        for(const [key,body] of [['primary',primaryMask],['diffuse',native.indirect],['direct',native.direct]] as const){
            const result=await fetch('http://127.0.0.1:53991/'+tag+'-'+key,{method:'POST',body});
            if(!result.ok)throw Error('save failed '+key);
        }
    }
    const original = new Float32Array`)
fs.writeFileSync(file,s)
