from analyze import *
config=json.loads((root/'sources.json').read_text())
sequence=[(label,float(u),float(v)) for label,u,v in config['sequence']]
def basis():
    stats=[];signals=[];weights=[]
    for key,name in [('A','paths'),('B','lamp-b')]:
        data=[np.fromfile(root/f'{name}-{s}.bin',dtype='<f8').reshape(90,160,5,3) for s in [281,919]]
        weights.append(np.mean([d[:,:,0] for d in data],0))
        for n in (2,32):
            a,b=[d[:,:,1:3 if n==2 else 5].sum(2) for d in data]
            m=(a+b)/2
            stats.append(dict(lamp=key,bounces=n,mean=m.mean(),meanA=a.mean(),meanB=b.mean(),seedGap=abs(ratio(a-b,m)),noisePct=50*rms(a-b)/rms(m)))
            if n==2:signals.append(m)
    assert np.array_equal(*weights) and max(r['seedGap'] for r in stats)<2
    a,b=signals
    f=b.mean(2)/np.maximum((a+b).mean(2),1e-12)
    masks={'A':f<=.4,'B':f>=.6,'overlap':(f>=.2)&(f<=.8)}
    assert masks['A'].mean()>=.05 and masks['B'].mean()>=.05 and masks['overlap'].mean()>=.1
    return a,b,masks,stats
if __name__=='__main__':
    a,b,masks,stats=basis()
    write('reference-scores',stats)
    print('areas', {k:float(m.mean()) for k,m in masks.items()})
    print((root/'reference-scores.csv').read_text())
    # Diagnostic lower bound for a global multiplier applied to an ideal combined map.
    full=a+b
    fits=[]
    for label,source in [('A',a),('B',b)]:
        scalar=np.sum(full*source)/np.sum(full*full)
        rgb=np.sum(full*source,(0,1))/np.sum(full*full,(0,1))
        fits.append(dict(removed=label,scalarRMS=error(full*scalar,source),perChannelRMS=error(full*rgb,source)))
    write('global-fit',fits)
