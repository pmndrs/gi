from pathlib import Path as P
import hashlib,json,struct,subprocess,os,sys
import numpy as np
base=P('..').resolve()
def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def rev(p):return subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
def glb(p):
 raw=p.read_bytes()
 n=struct.unpack_from('<I',raw,12)[0]
 return json.loads(raw[20:20+n]),hashlib.sha256(raw[20+n:]).hexdigest()
src=base/'chandra-build/chandra'
rig=P('artifacts/native/capsaicin/scenes')
obj=src/'assets/sponza.obj'
objHash=hashlib.sha256(obj.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
assert objHash==sha('../archived/assets/sponza.obj')
wg=P(os.environ['ASTRA_WG'])
cs=P(os.environ['ASTRA_CAP_SOURCE'])
info=dict(gi=rev('.'),capsaicin=rev(cs),chandra=rev(src),sefirot=rev(src.parent/'sefirot'),objSha256LF=objHash,driver='592.00',gpu='RTX 3060 Laptop 6144 MiB',native='D3D12, raster visibility, DXR inline GI (gi1_use_dxr10=false)',web='WebGPU NVIDIA Ampere, @pmndrs/bvh 0.1.3 software SceneTrees',nativeBinaries=json.load(open('../reports/cap-binaries.json')),chandraBuild={p.name:sha(p) for p in (src.parent/'target/release').glob('*.*') if p.suffix in ['.exe','.dll']},chandraArchive=json.load(open('bench/results/chandra-sponza-reference.json')),scenes={})
for name in ['two-room','sponza']:
 file=P('scenes/manifests')/(name+'.json')
 manifest=json.load(open(file))
 other=json.load(open(wg/file))
 diff=[k for k,v in manifest.items() if other.get(k)!=v]
 assert set(diff)<=set(['motions'])
 c=manifest['cameras'][0]
 eye=np.array(c['position'],float)
 forward=np.array(c['target'])-eye;forward/=np.linalg.norm(forward)
 right=np.cross(forward,[0.,1.,0.]);right/=np.linalg.norm(right)
 axes=np.array([right,np.cross(right,forward),-forward])
 view=np.eye(4);view[:3,:3]=axes;view[:3,3]=-axes@eye
 p=rig/('two-room.glb' if name=='two-room' else 'sponza-curtains.gltf')
 if name=='two-room':
  j,b=glb(p);orig,b0=glb(wg/'assets/generated/two-room.glb')
  assert b==b0 and orig['meshes']==j['meshes'] and orig['materials']==j['materials']
  assets={'generatedGLB':sha(wg/'assets/generated/two-room.glb'),'payload':b}
 else:
  j=json.load(open(p))
  assets={str((p.parent/x['uri']).resolve().relative_to(P.cwd())):sha(p.parent/x['uri']) for x in j['buffers']+j['images']}
  for g in P('assets/downloads').rglob('*.gltf'):assets[str(g)]=sha(g)
 info['scenes'][name]=dict(manifest=sha(file),wgManifest=sha(wg/file),changedFields=diff,rigHash=sha(p),geometry=digest([j['meshes'],j['accessors'],j['nodes']]),materials=digest(j['materials']),lights=j['extensions']['KHR_lights_punctual'],lampInput=manifest['lights'],camera=c,viewFromBookmark=view.tolist(),viewHash=digest(view.tolist()),cameraNative=j['cameras'][0],nativeNode=next(x for x in j['nodes'] if x.get('camera')==0),webClip=[.05,2000],blackSky=True,resolution=[1280,720],stationary=True,assets=assets)
info['chandraRuntime']=dict(backend='LuisaCompute CUDA/OptiX',luisaRust='374e0b3d2e936f56ec93ad1a9021911b010ecb74',luisaCpp='cbeea79a7f611ac417b988c23993af05cd789cbb',captureDriver=sha('tools/reference/chandra/capture.rs'),nativeTimestamps=False)
info['inputCode']={f:sha(f) for f in ['tools/gpu/pages/radiance-cache-variants-timing/main.ts','tools/gpu/pages/rc-chandra/main.ts','tools/reference/capsaicin/make_scenes.py','tools/reference/capsaicin/run-capsaicin.ps1','tools/reference/capsaicin/astra-local.ps1','tools/reference/bench-lock.ts','pnpm-lock.yaml','scenes/src/procedural/two-rooms.ts']}
info['localFiles']={str(p.relative_to(base)):sha(p) for root in [base/'scripts',base/'clocks',base/'images',base/'reports',P('artifacts/native/capsaicin/runs').resolve(),rig.resolve()] for p in root.rglob('*') if p.is_file() and p.suffix not in ['.log','.pyc']}
json.dump(info,open('../manifest.json','w'),indent=2)
