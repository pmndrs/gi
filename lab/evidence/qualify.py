from analyze import *
def ms(vals):
    return np.median(vals),np.percentile(vals,95,method='inverted_cdf'),max(vals)
def img(record,k):return unpack(record['maps'][k])
def check(condition,label):
    if not condition:failures.append((run,label))
failures=[];cost=[];quality=[];support=[];measure=[];captures={}
keys=['sponza-'+n for n in ('ordinary','shared','soloA','soloB')]
moves={'still96':(0,1,1),'out12':(.6,1,1),'mid96':(.6,1,1)}
for x,k,a,b in [(.6,'onlyB',0,1),(.6,'both',1,1),(1.2,'onlyA',1,0)]:
    if k=='onlyA':moves.update(far12=(1.2,1,1),end96=(1.2,1,1))
    for i in (1,6,32):moves[k+str(i)]=(x,a,b)
runs=['asset']+(['assetReverse'] if (root/'assetReverse.json').exists() else [])
for run in runs:
    data=cases(run)
    assert list(data)==(keys if run=='asset' else keys[::-1])
    c,p,sa,sb=[data[k] for k in keys]
    captures[run]=[c,p,sa,sb]
    print(run,c['triangles'],c['muted'])
    for r in captures[run]:
        assert list(r['images'])==list(moves) and r['camera']==c['camera'] and r['triangles']==c['triangles']>100000
        assert r['muted']==c['muted'] and r['tiles']==c['tiles'] and len(r['tiles'])==1
        assert len(r['warmCost'])==132 and len(r['samples'])==308 and np.array_equal(np.array(r['samples'])[:,[0,3]],np.array(c['samples'])[:,[0,3]])
        assert [(l['position'],l['color'],l['castsShadows'],l['distance']) for l in r['lights']]==[([2,2,4.7],[1,.96,.88],True,0),([4,2,-4.7],[.74,.88,1],True,0)]
        for name,(x,u,v) in moves.items():
            im=r['images'][name]
            assert im['x']==x and im['frame']==c['images'][name]['frame'] and len(im['layers'])==1
            assert im['powers']==([12,0] if r is sa else [0,11] if r is sb else [12*u,11*v])
            assert im['mix']==([u,v] if r is p else [1,0])
            field=im['layers'][0];w=field['work'];h=field['support']['out']
            assert field['frame']==im['frame'] and field['paired']==(r is p) and sum(h)==w['resolveCount']
            check(not(h[9]+h[0]+h[4]+w['bucketOverflowCount']) and w['visibilityCount1']>0 and w['visibilityRayCount']>0,'support '+r['route']+' '+name)
            support.append(dict(run=run,route=r['route'],pose=name,probes=field['rays'],first=w['visibilityCount0'],second=w['visibilityCount1'],shadows=w['visibilityRayCount'],firstOnly=h[1]+h[5],both=h[3]+h[7],missing=h[0]+h[4],invalid=h[9],overflow=w['bucketOverflowCount'],bypass=h[8]))
        measure.append(dict(run=run,route=r['route'],warmMs=r['readyMs'],techniqueBytes=sum(r["memory"])+r["extraBytes"],tiles=sum(r['tiles'])))
    for name,(x,u,v) in moves.items():
        a,b=img(sa,name),img(sb,name)
        control,trial=img(c,name),img(p,name)
        ca,cb=[img(p,'component'+str(j)+'_'+name) for j in (0,1)]
        target=a*u+b*v
        recombination=error(trial,ca*u+cb*v)
        direct=error(img(p,'direct_'+name),img(c,'direct_'+name))
        base=img(c,'albedo_'+name)
        albedo=max(error(img(r,'albedo_'+name),base) for r in [p,sa,sb])
        check(max(recombination,direct,albedo)<=.5,'inputs or mix '+name)
        check(c['images'][name]['layers'][0]['rays']==p['images'][name]['layers'][0]['rays'],'probes '+name)
        ea,eb=error(ca,a),error(cb,b)
        ra,rb=ratio(ca,a),ratio(cb,b)
        ec,ep=error(control,target),error(trial,target)
        if name.endswith('96'):
            check(max(ea,eb)<=20 and max(abs(ra-100),abs(rb-100))<=10,'source '+name)
            check(ep<=ec+3,'combined '+name)
        drift=error(trial,img(p,name[:-2]+'1')) if name in ('onlyB32','onlyA32') else None
        quality.append(dict(run=run,pose=name,x=x,A=u,B=v,controlRms=ec,trialRms=ep,trialPct=ratio(trial,target),sourceARms=ea,sourceBRms=eb,sourceAPct=ra,sourceBPct=rb,drift=drift,direct=direct,albedo=albedo,mix=recombination))
        if name.endswith('96'):print(name,'control,trial,A,B,mean A,mean B',*[round(float(y),3) for y in [ec,ep,ea,eb,ra,rb]])
    for phase,idx in [('still',slice(36)),('changes',slice(36,None)),('motion',np.flatnonzero(np.diff(np.array(c['samples'])[:,3],prepend=0)))]:
        (m,h,q),(n,i,z)=[ms(np.array(r['samples'])[idx,2]) for r in [c,p]]
        if phase!='motion':check(n-m<=max(.3,m*.05)+1e-5,phase+' median')
        if phase=='changes':check(i-h<=max(.5,h*.10)+1e-5,'changes p95')
        cost.append(dict(run=run,phase=phase,control=m,trial=n,controlP95=h,trialP95=i,controlMax=q,trialMax=z))
        print(phase,'median and 95th',*[round(float(y),2) for y in (m,n,h,i)])
if len(runs)==2:
    rep=[]
    for first,last in zip(*captures.values()):
        for name in moves:
            assert first['images'][name]['frame']==last['images'][name]['frame']
            rep.append(dict(route=first['route'],pose=name,repeatRms=100*rms(img(first,name)-img(last,name))/rms(img(first,'still96'))))
    write('asset-repeat',rep)
for name,rows in [('scores',quality),('cost',cost),('work',support),('memory',measure)]:write('asset-'+name,rows)
print('REJECT' if failures else 'QUALIFY' if len(runs)==2 else 'NEED REVERSE',failures)
