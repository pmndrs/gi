import json,gzip,base64,csv,sys
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def rms(a):return np.sqrt(np.mean(a*a))
def ratio(a,r):return 100*np.mean(a)/np.mean(r)
def error(a,r):return rms(a-r)*100/rms(r)
def unpack(s):
    a=np.frombuffer(gzip.decompress(base64.b64decode(s)),dtype='<f2').reshape(90,160,3).astype('d')
    assert np.isfinite(a).all()
    return a
def write(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:round(x,8) if isinstance(x,(float,np.floating)) else x for k,x in row.items()})
def cases(name):
    r=json.loads((root/(name+'.json')).read_text())
    assert r['ok'] and not r['adapter']['isFallbackAdapter']
    return {k:v for p in r['pages'] for k,v in p['data'].items()}
