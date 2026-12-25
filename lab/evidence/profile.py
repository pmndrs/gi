from analyze import *
rows=[]; stages=[]
for key in ['asset','assetReverse','first','reverse']:
    if not (root/(key+'.json')).exists():continue
    data=cases(key)
    a,b=[data[('two-room-' if key in ('first','reverse') else 'sponza-')+route] for route in ['ordinary','shared']]
    assert a['triangles']==b['triangles'] and a['lights']==b['lights'] and a['camera']==b['camera']
    assert np.array_equal(np.array(a['samples'])[:,[0,3]],np.array(b['samples'])[:,[0,3]])
    t,u=[[{k.split('/')[-1]:v for k,v in rec['timed'][str(i)].items()} for i in range(134,442)] for rec in [a,b]]
    assert all(set(x)==set(t[0]) for x in t)
    assert all(set(x)==set(t[0])|{'ScatterLampShares','FilterLampShares'} for x in u)
    assert not any('LampShares' in name for name in t[0])
    for name,idx in [('still',range(36)),('changes',range(36,308)),('one',list(range(48,80))+list(range(124,156)))]:
        totals=[]
        for k in sorted(u[0]):
            m,n=[np.mean([x[i].get(k,0) for i in idx]) for x in (t,u)]
            stages.append(dict(run=key,phase=name,stage=k,ordinary=m,paired=n,delta=n-m))
            totals.append(n-m)
        def metric(k):return np.mean([u[i][k] for i in idx])
        def diff(col):return np.mean([b['samples'][i][col]-a['samples'][i][col] for i in idx])
        rows.append(dict(run=key,phase=name,scatter=metric('ScatterLampShares'),smooth=metric('FilterLampShares'),passDelta=sum(totals),submitDelta=diff(1),wallDelta=diff(2),bytes=sum(b['memory'])-sum(a['memory'])))
write('profile',rows);write('stages',stages)
print((root/'profile.csv').read_text())
