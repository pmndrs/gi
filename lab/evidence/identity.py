"""Compare ordinary module inventories, including repeat runs on each build."""
from analyze import cases,write
from itertools import combinations
from collections import Counter
builds={k:cases(k) for k in ['base1','base2','proposal1','proposal2']}
rows=[]
for scene in builds['base1']:
    inventories={k:Counter((m['hash'],m['bytes']) for m in b[scene]['modules']) for k,b in builds.items()}
    for a,b in combinations(inventories,2):
        x,y=inventories[a],inventories[b]
        rows.append(dict(scene=scene,left=a,right=b,shared=(x&y).total(),onlyLeft=(x-y).total(),onlyRight=(y-x).total(),changedByteSizes=' '.join(str(n) for n in sorted({size for key,size in ((x-y)+(y-x))})),sameLengths=sorted(h[1] for h in x.elements())==sorted(h[1] for h in y.elements())))
write('repeat-modules',rows)
