"""Reconstruct all varying diagnostic shader bytes directly from observed resolve counts."""
import hashlib
from collections import Counter
from analyze import *
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
rows=[]
reference=None
for run in ('control1','control2'):
    r=cases(run)['sponza-ordinary']
    selected=[m for m in r['modules'] if m['bytes']==1388]
    assert len(selected)==len(r['images'])==14
    for m,(pose,v) in zip(selected,r['images'].items()):
        count=v['layers'][0]['work']['resolveCount']
        assert 'at classify (' in m['origin'] and digest(m['source'])==m['hash']
        template=m['source'].replace(str(count)+'u','resolveCount')
        assert template.count('resolveCount')==5
        if reference is None:reference=template
        assert reference==template
        rows.append(dict(run=run,pose=pose,count=count,hash=m['hash']))
for run,r in json.loads(Path('earlier.json').read_text()).items():
    observed=Counter(r['ids'])
    for pose,count in r['counts'].items():
        h=digest(reference.replace('resolveCount',str(count)+'u'))
        assert observed[h]>0
        observed[h]-=1
        rows.append(dict(run=run,pose=pose,count=count,hash=h))
    assert observed.total()==0
write('attribution',rows)
new=reference.replace('\n@group(0) @binding(0)','\noverride resolveCount: u32;\n@group(0) @binding(0)')
for k in ['base1','proposal1','proposal2','base2']:
    if not (root/(k+'.json')).exists():continue
    page=cases(k)['sponza-ordinary']
    modules=[m for m in page['modules'] if m['label']=='fixture/receiver-coverage']
    assert len(modules)==14 and all(m['hash']==digest(new) for m in modules)
print('Verified',len(rows),'resolve-count sources')
