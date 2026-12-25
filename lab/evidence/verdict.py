"""Combine the original decisions without converting an individual miss into an average pass."""
import csv,json
from pathlib import Path
def rows(name):
    with Path(name+'.csv').open() as f:return list(csv.DictReader(f))
def last(name):return Path(name+'.txt').read_text().strip().splitlines()[-1]
def gate(test,reason):
    if not test:failures.append(reason)
failures=[]
for name,expected in [('asset-decision','QUALIFY []'),('room-decision','ADVANCE []'),('ordinary-decision','PASS []'),('response-decision','RESPONSE CHECKS PASS []')]:
    v=last(name)
    gate(v==expected,name+' '+v)
m=rows('modules')
gate(len(m)==4 and all(x['identical']=='True' for x in m),'browser module identity')
r=rows('response')
gate(len(r)==40 and all(x['passed']=='True' for x in r),'response coverage')
z=rows('profile')
gate(len(z)==12 and all(x['bytes']=='115208' for x in z),'memory or missing profiles')
for k in ['asset','assetReverse','first','reverse']:
    data=json.loads(Path(k+'.json').read_text())
    expected=['shared','ordinary'] if k in ('diagReverse','assetReverse','reverse') else ['ordinary','shared']
    routes=[v['route'] for page in data['pages'] for v in page['data'].values() if v['route'] in ('ordinary','shared')]
    gate(expected==routes,k+' route order')
print('HOLD' if failures else 'QUALIFIED',failures)
