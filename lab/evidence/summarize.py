from analyze import *
def rows(name,**filters):
    with (root/(name+'.csv')).open() as stream:
        return [r for r in csv.DictReader(stream) if all(r[k]==v for k,v in filters.items())]
def ranges(data,*keys):
    for k in keys:
        x=[float(r[k]) for r in data if r[k]]
        print(k,'%.4f to %.4f'%(min(x),max(x)))
passes=[]; support=[]; frames={}
runs=['first']+(['reverse'] if (root/'reverse.json').exists() else [])
for run in runs:
    print(run)
    data=cases(run)
    for label in ['ordinary','shared']:
        d=data['two-room-'+label]
        w=rows('work',run=run,route=label)
        print(label, {key:sum(int(r[key]) for r in w) for key in ('probes','first','second','shadows','missing','bypass','overflow')})
        seq=[row[0] for row in d['samples']]+[im['frame'] for im in d['images'].values()]
        assert seq==frames.setdefault('order',seq)
        assert [im['frame'] for im in d['images'].values()]==[442,454,455,460,486,487,492,518,530,531,536,562,563,568,594,595,600,626,627,632,658,670,682,683,688,714]
        assert len(d['timed'])==308
        h=np.sum([f['support']['out'] for im in d['images'].values() for f in im['layers']],axis=0)
        support.append(dict(run=run,route=label,both=h[3]+h[7],firstOnly=h[1]+h[5],secondOnly=h[2]+h[6],neither=h[0]+h[4],bypass=h[8],invalid=h[9]))
        print('First only %.4f%% of grid resolves'%(100*(h[1]+h[5])/sum(h[:8])))
        time=[d['timed'][str(q[0])] for q in d['samples'][36:]]
        sets=[set(r) for r in time]
        assert all(v==sets[0] for v in sets)
        for name in sorted(time[0]):
            passes.append(dict(run=run,route=label,stage=name.split('/')[-1],meanMs=np.mean([v[name] for v in time])))
        print('Changing draws, mean timestamp sum %.3f ms, mean completion %.3f ms, mean submission %.3f ms' % (np.mean([sum(r.values()) for r in time]),np.mean([r[2] for r in d['samples'][36:]]),np.mean([r[1] for r in d['samples'][36:]])))
    aa,bb=[{r['stage']:r['meanMs'] for r in passes if r['run']==run and r['route']==label} for label in ['ordinary','shared']]
    assert set(bb)==set(aa)|{'ScatterLampShares','FilterLampShares'}
    print('Largest measured pass increases in ms',sorted([(round(float(bb[k]-v),4),k) for k,v in aa.items()],reverse=True)[:5])
    s=rows('scores',run=run)
    print('Wins on full image',sum(float(r['controlRms'])>float(r['trialRms']) for r in s),'of',len(s))
    for r in s:
        if r['pose'] in ['onlyA1','onlyB1','onlyA6','onlyB6','cross1','back12','home12','settle32']:
            print(r['pose'],' '.join(str(round(float(r[k]),3)) if r[k] else '-' for k in ['controlRms','trialRms','newControlRms','newTrialRms']))
write('passes',passes)
write('support',support)
ranges(rows('scores'),'trialRms','trialPct','newTrialRms','newTrialPct')
ranges(rows('checks'),'direct','receiver','recombination')
ranges(rows('isolation'),'trialRemovedRms','trialDrift')
ranges(rows('components'),'meanPct','rms','newRms')
for route in (['ordinary','shared'] if len(runs)>1 else []):
    print(route)
    ranges(rows('repeat',route=route),'rmsPct')
