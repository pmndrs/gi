"""Report frame timings for all ordinary and paired stationary windows, retaining each order."""
from analyze import *
rows=[]
for k in ('control1','control2','base1','proposal1','proposal2','base2','first','reverse'):
    if not (root/(k+'.json')).exists():continue
    for scene,page in cases(k).items():
        if not scene.startswith('two-room-'):continue
        t=np.array(page['samples'])[:36]
        assert len(page['warmCost'])==132 and list(t[:,0])==list(range(134,170))
        passes=np.array([sum(page['timed'][str(int(i))].values()) for i in t[:,0]])
        rows.append(dict(run=k,route=page['route'],median=np.median(t[:,2]),p25=np.percentile(t[:,2],25),p75=np.percentile(t[:,2],75),meanWall=t[:,2].mean(),meanSubmit=t[:,1].mean(),meanPasses=passes.mean()))
write('stationary',rows)
print((root/'stationary.csv').read_text())
