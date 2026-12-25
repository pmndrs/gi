"""Score a fresh series of ten reports. No archived renders required."""
from pathlib import Path
import sys,subprocess,json,datetime,os
os.chdir(Path(__file__).resolve().parent)
if sys.argv[1:] != ['--new']: sys.exit('Use python3 -B replay.py --new in the results copy')
plans=json.loads(Path('trees.json').read_text())
device=None
end=None
for k in list(plans):
    report=json.loads(Path(k+'.json').read_text())
    assert report['ok'] and all(p['outcome']=='pass' for p in report['pages'])
    assert not report['adapter']['isFallbackAdapter']
    ident=tuple(report['adapter'].get(f,'') for f in ['vendor','architecture','device','description'])
    if device is None:device=ident
    assert device==ident
    start=datetime.datetime.fromisoformat(report['startedAt'].replace('Z','+00:00')).timestamp()
    if end is not None:assert start-end>=16,(k,start-end)
    end=start+report['totalMs']/1000
    print(k,report['commit'],report['startedAt'],ident[:2])
for file,target in [('references',None),('qualify','asset-decision'),('profile',None),('compare','room-decision'),('summarize','summary'),('response','response-decision'),('ordinary','ordinary-decision'),('identity',None),('stationary',None),('provenance',None),('verdict','decision')]:
    result=subprocess.run([sys.executable,'-B',file+'.py'],check=True,text=True,capture_output=True)
    if target:
        txt=Path(target+'.txt')
        txt.write_text(result.stdout)
        if target!='summary':print(result.stdout.strip().splitlines()[-1])
