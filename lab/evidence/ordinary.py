"""Fixed ABBA comparison of non-paired operation with identical ordinary-only tooling."""
from analyze import *
modules=[];timings=[];images=[];passes=[];failures=[]
def check(ok,reason):
    if not ok:failures.append((order,scene,reason))
def metrics(x):
    return np.median(x),np.percentile(x,95,method='inverted_cdf')
for order,lhs,rhs in [('base first','base1','proposal1'),('base last','base2','proposal2')]:
    if not (root/(lhs+'.json')).exists() or not (root/(rhs+'.json')).exists():continue
    a,b=cases(lhs),cases(rhs)
    assert list(a)==list(b)==['sponza-ordinary','two-room-ordinary']
    for scene in a:
        c,t=a[scene],b[scene]
        assert all(c[k]==t[k] for k in ('lights','camera','tiles','muted','triangles','memory','grid'))
        assert c['route']==t['route']=='ordinary'
        from collections import Counter
        def hashes(r):return Counter((v['hash'],v['bytes']) for v in r['modules'])
        left,right=hashes(c),hashes(t)
        assert len(left)>20 and len(right)>20
        check(left==right,'shader module differences')
        modules.append(dict(order=order,scene=scene,base=left.total(),proposal=right.total(),distinct=len(left),removed=(left-right).total(),added=(right-left).total(),identical=left==right))
        poses=c['images']
        assert list(poses)==list(t['images']) and len(poses)==(14 if scene.startswith('sponza') else 26)
        start=next(iter(poses))
        scale=rms(unpack(c['maps'][start]))
        for pose,x in poses.items():
            y=t['images'][pose]
            assert all(x[k]==y[k] for k in ('frame','x','powers','mix'))
            left,right=x['layers'][0],y['layers'][0]
            assert left['rays']==right['rays']>0
            for layer in [left,right]:
                assert not layer['paired'] and layer['frame']==x['frame']
                h=layer['support']['out'];w=layer['work']
                check(sum(h)==w['resolveCount'] and not(h[0]+h[4]+h[9]+w['bucketOverflowCount']) and w['visibilityCount1']>0 and w['visibilityRayCount']>0,pose+' support')
            def diff(prefix):
                u,v=[unpack(rec['maps'][prefix+pose]) for rec in [c,t]]
                return 100*rms(u-v)/(rms(u) if prefix else scale)
            rgb,direct,albedo=map(diff,['','direct_','albedo_'])
            check(rgb<=3 and max(direct,albedo)<=.5,pose+' maps')
            images.append(dict(order=order,scene=scene,pose=pose,rms=rgb,direct=direct,albedo=albedo,probes=left['rays'],baseShadows=left['work']['visibilityRayCount'],proposalShadows=right['work']['visibilityRayCount']))
        assert len(c['warmCost'])==len(t['warmCost'])==132
        u,v=[np.asarray(r['samples']) for r in [c,t]]
        assert np.array_equal(u[:,[0,3]],v[:,[0,3]]) and list(u[:,0])==list(range(134,442))
        phases=[('still',slice(36)),('changes',slice(36,None)),('motion',np.flatnonzero(np.diff(u[:,3],prepend=0)))]
        for phase,idx in phases:
            (m,p),(n,q)=[metrics(z[idx,2]) for z in [u,v]]
            if phase!='motion':check(n-m<=max(.3,.05*m)+1e-5,phase+' median')
            if phase=='changes':check(q-p<=max(.5,.10*p)+1e-5,'p95')
            timings.append(dict(order=order,scene=scene,phase=phase,base=m,proposal=n,delta=n-m,percent=100*(n/m-1),base95=p,proposal95=q,baseSubmit=np.median(u[idx,1]),proposalSubmit=np.median(v[idx,1])))
        frames=[str(i) for i in range(170,442)]
        keys=set(c['timed'][frames[0]])
        assert all(set(r['timed'][f])==keys for r in [c,t] for f in frames)
        for k in sorted(keys)+['sum']:
            vals=[np.mean([sum(r['timed'][f].values()) if k=='sum' else r['timed'][f][k] for f in frames]) for r in [c,t]]
            passes.append(dict(order=order,scene=scene,stage=k.split('/')[-1],base=vals[0],proposal=vals[1],delta=vals[1]-vals[0]))
if timings:
    write('modules',modules);write('overhead',timings);write('ordinary-images',images);write('ordinary-passes',passes)
    print('Peak paired image difference',round(max(x['rms'] for x in images),3))
print('HOLD' if failures else 'PASS' if len(timings)==12 else 'INCOMPLETE',failures)
