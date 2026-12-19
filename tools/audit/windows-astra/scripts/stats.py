from pathlib import Path as P
import csv,json,numpy as np,re
ns={}
exec(open('tools/reference/capsaicin/summarize.py').read().split('for run in sys.argv')[0],ns)
r=P('../reports')
out={}
def stats(x):
 return [round(float(i),5) for i in (np.median(x),np.percentile(x,95,method='inverted_cdf'))]
for f in sorted(P('../clocks').glob('*.json')):
 n=f.stem
 log=(r/(n+'.log')).read_text(errors='replace')
 clock=json.load(open(f))
 verdict=re.search('^Timing (VALID|INVALID|NO VERDICT)',log,re.M)
 v=verdict[1] if verdict else 'NO VERDICT'
 d=out[n]=dict(verdict=v,clock=clock)
 if not re.fullmatch(r'(cap|web|sharc|sponza-cap|sponza-web)-(b?\d+(?:r\d+)?)',n):continue
 if 'cap' in n:
  folder=P('artifacts/native/capsaicin/runs')/n
  rows=list(csv.reader(open(next(folder.glob('*.csv')))))
  frames=rows[0][5:]
  assert frames==['Frame'+str(i) for i in range(61,61+len(frames))]
  a={x[0]:np.array(x[5:],float) for x in rows[1:]}
  assert all(len(x)==len(frames) for x in a.values())
  d.update(first=frames[0],last=frames[-1],count=len(frames),gpuPeakDeltaMiB=json.load(open(folder/'run.json'))['nvidiaPeakDeltaMiB'])
  groups={g:sum(a['GI-1.2 / '+p] for p in ps) for g,ps in ns['GROUPS']}
  groups['diffuse']=sum(x for k,x in groups.items() if k!='reflections')
  groups['top sum']=sum(x for k,x in a.items() if ' / ' not in k)
  a.update(groups)
  key='diffuse'
 else:
  data=json.load(open(r/(n+'.json')))['pages'][0]['data']
  z=next(iter(next(iter(data['scenes'].values())).values()))
  frames=z['stageSamples']
  d.update(count=len(frames),requested=data['timedFrames'],memoryMiB=z['memoryMiB'],cache=z['actualCache'],second=z['secondBounceInUse'],counters=z['counters'])
  a={k:[sum(t for p,t in frame if p==k) for frame in frames] for k in set(p for frame in frames for p,t in frame)}
  key='solver'
  a[key]=np.sum(list(a.values()),axis=0)
  for g,ps in ns['GROUPS']+[('SHaRC',['Sharc'])]:
   select=[x for k,x in a.items() if any(k.split('/')[-1].startswith(p) for p in ps)]
   if select:a[g]=np.sum(select,axis=0)
  world=set(re.findall(r"'(\w+)'",open('tools/gpu/pages/radiance-cache-variants-timing/main.ts').read().split('const WORLD_CACHE_SECTIONS = new Set([')[1].split(']);')[0]))
  a['world cache (page)']=np.sum([x for k,x in a.items() if k.split('/')[-1] in world],axis=0)
 if v=='VALID':d['msMedianP95']={k:stats(x) for k,x in a.items()}
 print(n,v,len(frames),clock['start']['temperatureC'],clock['smMhzLoaded'],d.get('msMedianP95',{}).get(key))
json.dump(out,open(r/'timings.json','w'),indent=2)
