import numpy as np,json,sys,hashlib
from pathlib import Path as P
from PIL import Image
sys.path.insert(0,'../pylibs')
import OpenEXR
images=P('../images')
runs=P('artifacts/native/capsaicin/runs')
def exr(n):
 return next(iter(OpenEXR.File(str(next((runs/n).glob('*.exr')))).channels().values())).pixels.astype('f')
def save(n,x):
 np.save(images/(n+'.npy'),x)
 if x.dtype==bool:y=x*255
 else:y=np.power(x.clip(0)/(1+x.clip(0)),1/2.2)*255
 Image.fromarray(y.astype('u1')).save(images/(n+'.png'))
def err(x,y,m):
 x=x[m].astype(float);y=y[m].astype(float)
 assert np.isfinite(x+y).all()
 return dict(count=len(x),nativeMean=x.mean(0).tolist(),webMean=y.mean(0).tolist(),mae=np.abs(y-x).mean(),rmse=np.sqrt(np.mean((x-y)**2)),p95abs=np.percentile(abs(y-x),95))
def read(n,k):
 return np.fromfile(images/(n+'-'+k),'f4' if k=='depth' else 'f2').reshape(720,1280,-1)[:,:,:3].astype('f')
def compare(prefix,webname):
 cap=exr(prefix+'-gi-quality' if prefix=='cap' else prefix+'-quality')
 save(prefix+'-linear',cap)
 normal=2*exr(prefix+'-normals')-1
 albedo=exr(prefix+'-albedo')
 world=exr(prefix+'-world')
 cam=json.load(open('scenes/manifests/'+('two-room' if prefix=='cap' else 'sponza')+'.json'))['cameras'][0]
 eye=np.array(cam['position'])
 f=np.array(cam['target'])-eye;f/=np.linalg.norm(f)
 z=(world-eye)@f
 d=read(webname,'depth')[:,:,0]
 wz=.05/(1-d.astype(float)*(1-.05/2000))
 wnormal=read(webname,'normal');walbedo=read(webname,'albedo')
 valid=(z>0)&(d<1)&(np.linalg.norm(normal,axis=2)<1.1)
 depth=valid&(abs(wz-z)<.02)
 normals=depth&((normal*wnormal).sum(2)>.99)
 matched=normals&(np.max(abs(albedo-walbedo),axis=2)<.005)
 for n,m in [('depth',depth),('normal',normals),('matched',matched)]:save(prefix+'-'+n+'-mask',m)
 print(prefix,normal[360,640],albedo[360,640],np.percentile(abs(wz-z),[50,90,99]))
 result=dict(pixels=int(d.size),valid=int(valid.sum()),depth=int(depth.sum()),normals=int(normals.sum()),matched=int(matched.sum()))
 if prefix=='cap' and list((runs/'cap-aligned').glob('*.exr')):
  alt=exr('cap-aligned');save('cap-aligned-linear',alt)
  result['alignedNativeVsOriginal']=err(cap,alt,matched)
  for n in (webname,'sharc-quality'):result['alignedVs-'+n]=err(alt,read(n,'irradiance')*read(n,'albedo')/np.pi,matched)
 for n in ([webname,'sharc-quality'] if prefix=='cap' else [webname]):
  rgb=read(n,'irradiance')*read(n,'albedo')/np.pi
  save(n+'-linear',rgb)
  if matched.any():
   result[n]=err(cap,rgb,matched)
   save(n+'-abs',np.where(matched[:,:,None],abs(rgb-cap),0))
   if prefix=='cap':
    for k,m in [('throughDoor',world[:,:,0]>4.21),('near',world[:,:,0]<=4.21)]:
     if (m&matched).any():result[n][k]=err(cap,rgb,m&matched)
 return result
def ch(n,folder):
 a=np.fromfile(folder/'primary.u8','u1').reshape(360,640)
 b=np.fromfile(images/(n+'-primary'),'u1').reshape(360,640)
 mask=(a==1)&(b==1)
 matrix=np.bincount((4*a+b).ravel(),minlength=16).reshape(4,4)
 dr=np.fromfile(images/(n+'-direct'),'f4').reshape(360,640,3)
 assert np.all(np.where(dr[:,:,0]>1,2,np.where(dr[:,:,1]>1,3,0))==np.where(b>=2,b,0))
 for k,m in [('native',a),('web',b)]:
  Image.fromarray(np.array([[0,0,0],[120,120,120],[255,0,0],[0,255,255]],'u1')[m]).save(images/(n+'-'+k+'-classes.png'))
 save(n+'-matched',mask)
 x=np.fromfile(folder/'diffuse.rgb32f','f4').reshape(360,640,3)
 y=np.fromfile(images/(n+'-diffuse'),'f4').reshape(x.shape)
 save(n+'-native',x);save(n+'-web',y);save(n+'-abs',abs(x-y))
 return dict(nativeRowsWebCols=matrix.tolist(),ordinary=err(x,y,mask),all=err(x,y,np.ones_like(mask)))
out={}
for n,folder in [('ch-archive',P('../archived')),('ch-live',images/'ch-live-upstream')]:
 if (images/(n+'-primary')).exists():
  if n=='ch-archive':
   for file,ref in json.load(open('bench/results/chandra-sponza-reference.json'))['outputs'].items():
    if (folder/file).exists():assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==ref['sha256']
  out[n]=ch(n,folder)
for p,w in [('cap','web-quality'),('sp-cap','sp-capture')]:
 if list((runs/(p+'-normals')).glob('*.exr')) and (images/(w+'-depth')).exists():out[p]=compare(p,w)
print(str(out)[:1300])
json.dump(out,open('../reports/quality.json','w'),indent=2)
