from basis import *
def targets():
    a,b,_,stats=basis()
    t={0:(a,b,np.zeros(a.shape[:2],bool))}
    rows=[dict(dx=0,light=r['lamp'],mean=r['mean'],seedGap=r['seedGap'],noisePct=r['noisePct'],revealed=0,hidden=0) for r in stats if r['bounces']==2]
    for x in (.6,1.2):
        signals=[]
        vis=[]
        for name in ('A','B'):
            files=[np.fromfile(root/f'{name}-{x}-{seed}.bin',dtype='<f8').reshape(90,160,5,3) for seed in [281,919]]
            vis.append(np.mean([v[:,:,3] for v in files],0))
            u,v=[d[:,:,1:3].sum(2) for d in files]
            m=(u+v)/2
            mask=vis[-1][:,:,2]>=.95
            rows.append(dict(dx=x,light=name,mean=m.mean(),seedGap=abs(ratio(u-v,m)),noisePct=50*rms(u-v)/rms(m),revealed=int(mask.sum()),hidden=int((vis[-1][:,:,1]>=.95).sum())))
            signals.append(m)
        assert np.array_equal(*vis) and mask.sum()>=144
        t[x]=(*signals,mask)
    assert max(r['seedGap'] for r in rows)<2
    write('reference-scores',rows)
    return t
if __name__=='__main__':
    targets()
    print((root/'reference-scores.csv').read_text())
