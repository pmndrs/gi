from references import *
from itertools import accumulate
views=targets()
travel=json.loads((root/'motion.json').read_text())
meta=json.loads((root/'reference.json').read_text())['two-room']
poses={'still':(0,1,1)}
trajectory=[]
for name,x,u,v,n in travel:
    prev=trajectory[-1][1] if trajectory else 0
    trajectory.extend((name,prev+(x-prev)*i/n) for i in range(1,n+1))
    for i in ([12] if n==12 else [1,6,32]):poses[name+str(i)]=(x,u,v)
runs=sys.argv[1:] or ['first','reverse']
def frame(r,k):return unpack(r['maps'][k])
def quant(vals):return np.median(vals),np.percentile(vals,95,method='inverted_cdf'),np.max(vals)
def gate(ok,reason):
    if not ok:failed.append((run,reason))
failed=[];samples={};scores=[];work=[];cost=[];memory=[];timing=[];components=[];isolation=[];repeat=[];checks=[]
for run in runs:
    data=cases(run)
    keys=['two-room-ordinary','two-room-shared']
    assert list(data)==(keys if run=='first' else keys[::-1])
    a,b=[data[k] for k in keys]
    samples[run]=[a,b]
    assert a['lights']==b['lights'] and a['camera']==b['camera'] and a['camera']['position']==meta['camera']['position']
    assert a['triangles']==b['triangles']==meta['triangles']
    for d,e in zip(a['lights'],[meta['lights'][0],config['B']]):
        assert d['distance']==0 and d['castsShadows']
        for k in ['position','color','intensity']:assert np.allclose(d[k],e[k])
    assert sum(a['tiles'])==sum(b['tiles']) and len(b['tiles'])==1
    assert np.allclose(a['camera']['direction'],(np.array(meta['camera']['target'])-meta['camera']['position'])/np.linalg.norm(np.array(meta['camera']['target'])-meta['camera']['position']))
    for r in [a,b]:
        trial=r is b
        route=r['route']
        total=sum(r['memory'])+r['extraBytes']
        memory.append(dict(run=run,route=route,warm=len(r['warmCost']),readyMs=r['readyMs'],techniques=sum(r['memory']),grid=sum(r['grid']),other=sum(r['memory'])-sum(r['grid']),copy=r['extraBytes'],total=total,deltaPct=100*(total/sum(a['memory'])-1),tiles=sum(r['tiles'])))
        assert len(r['warmCost'])==132 and list(r['images'])==list(poses)
        t=np.asarray(r['samples'])
        assert len(t)==36+len(trajectory) and np.all(np.diff(t[:,0])==1)
        assert np.allclose(t[:,3],[0]*36+[v for _,v in trajectory])
        for i,(f,sub,done,x) in enumerate(t):
            passes=r['timed'].get(str(int(f)),{})
            timing.append(dict(run=run,route=route,phase='still' if i<36 else trajectory[i-36][0],frame=int(f),x=x,submitMs=sub,completionMs=done,passSum=sum(passes.values()) if passes else None))
        for k,(pos,u,v) in poses.items():
            im=r['images'][k]
            assert im['frame']==a['images'][k]['frame'] and im['x']==pos and np.allclose(im['powers'],[12*u,11*v])
            assert np.allclose(im['mix'],[u,v] if trial else [1,0])
            assert [s['paired'] for s in im['layers']]==[trial]
            for field in im['layers']:
                w=field['work'];h=field['support']['out']
                assert field['frame']==im['frame'] and sum(h)==w['resolveCount'] and not h[9] and not h[4]
                gate(not h[0] and not w['bucketOverflowCount'] and w['visibilityCount1']>0 and w['visibilityRayCount']>0 and field['rays']>0,'support '+k)
                work.append(dict(run=run,route=route,pose=k,paired=field['paired'],frame=im['frame'],probes=field['rays'],first=w['visibilityCount0'],second=w['visibilityCount1'],shadows=w['visibilityRayCount'],missing=h[0],bypass=h[8],overflow=w['bucketOverflowCount']))
    assert np.array_equal(np.array(a['samples'])[:,0],np.array(b['samples'])[:,0])
    motion=np.asarray([False]*36+[name in ('out','far','back','home') for name,_ in trajectory])
    for phase,idx in [('still',slice(36)),('changes',slice(36,None)),('motion',motion),('fixedSteps',~motion & (np.arange(len(motion))>=36))]:
        (m,p,h),(n,q,j)=[quant(np.array(r['samples'])[idx,2]) for r in (a,b)]
        cost.append(dict(run=run,phase=phase,control=m,trial=n,delta=n-m,controlP95=p,trialP95=q,controlMax=h,trialMax=j))
        if phase in ('still','changes'):gate(n-m<=max(.3,m*.05)+1e-5,phase+' median')
        if phase=='changes':gate(q-p<=max(.5,p*.1)+1e-5,'changes p95')
    for k,(pos,u,v) in poses.items():
        ca,cb=[sum(f['rays'] for f in r['images'][k]['layers']) for r in (a,b)]
        gate(ca==cb,'probe count '+k)
        A,B,mask=views[pos]
        x,y=[frame(r,k) for r in (a,b)]
        ra,rb=[frame(b,'component'+str(i)+'_'+k) for i in [0,1]]
        for tag,actual,ref in [('A',ra,A),('B',rb,B)]:
            gate(error(actual,ref)<=20,"source "+tag+" "+k)
            components.append(dict(run=run,pose=k,lamp=tag,meanPct=ratio(actual,ref),rms=error(actual,ref),newRms=error(actual[mask],ref[mask]) if pos else None))
        dr,al=[error(frame(b,tag+k),frame(a,tag+k)) for tag in ['direct_','albedo_']]
        mix=error(y,ra*u+rb*v)
        gate(max(dr,al)<=.5,'input '+k)
        gate(mix<=.5,'mix '+k)
        checks.append(dict(run=run,pose=k,direct=dr,receiver=al,recombination=mix))
        target=A*u+B*v
        ex,ey=error(x,target),error(y,target)
        gate(ey<=18 and abs(ratio(y,target)-100)<=10,'image '+k)
        if pos:gate(error(y[mask],target[mask])<=30 and abs(ratio(y[mask],target[mask])-100)<=20,'revealed '+k)
        if k.endswith(('1','6')) and not k.startswith('settle'):gate(ey<ex,'response '+k)
        if u==1 and v==1 and k in ['still','out12','far12','home12','restore32','settle32','both32']:gate(ey<=ex+3,'regression '+k)
        scores.append(dict(run=run,pose=k,x=pos,A=u,B=v,control=x.mean(),trial=y.mean(),target=target.mean(),controlRms=ex,trialRms=ey,controlPct=ratio(x,target),trialPct=ratio(y,target),blocks=int(mask.sum()),newControlRms=error(x[mask],target[mask]) if pos else None,newTrialRms=error(y[mask],target[mask]) if pos else None,newTrialPct=ratio(y[mask],target[mask]) if pos else None))
    for off,prev,removed in [('onlyB','out12',views[.6][0]),('onlyA','far12',views[1.2][1])]:
        for i in [1,6,32]:
            k=off+str(i)
            cx,cy=[error(frame(r,prev)-frame(r,k),removed) for r in (a,b)]
            sx,sy=[error(frame(r,k),frame(r,off+'1')) for r in (a,b)]
            isolation.append(dict(run=run,pose=k,controlRemovedRms=cx,trialRemovedRms=cy,controlDrift=sx,trialDrift=sy))
            gate(cy<=20 and sy<=3,'isolation '+k)
if len(runs)==2:
    for i,route in enumerate(['ordinary','shared']):
        x,y=[samples[r][i] for r in runs]
        for k in poses:
            delta=100*rms(frame(y,k)-frame(x,k))/rms(frame(x,'still'))
            repeat.append(dict(route=route,pose=k,rmsPct=delta))
            if i==0:gate(delta<=3,'repeatability '+k)
    write('repeat',repeat)
for name,rows in [('scores',scores),('cost',cost),('timing',timing),('memory',memory),('work',work),('checks',checks),('components',components),('isolation',isolation)]:write(name,rows)
print('HOLD' if failed or len(runs)!=2 else 'ADVANCE',failed)
