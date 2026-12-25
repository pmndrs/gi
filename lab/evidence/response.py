from analyze import *
def table(name):
    with (root/(name+'.csv')).open() as f:return {(r['run'],r['pose']):r for r in csv.DictReader(f)}
out=[];failed=[]; gains=[]; narrow=table('steady-asset')
for scene,old,current in [('Sponza','draft-asset','asset-scores'),('Two-room','draft-room','scores')]:
    if not (root/(current+'.csv')).exists():continue
    base=table(old)
    for key,r in table(current).items():
        run,pose=key
        if not pose.startswith(('onlyA','onlyB','both','restore','quarter','cross')):continue
        early=pose.endswith(('1','6'))
        steady=scene=='Sponza' and pose.startswith('only') and pose.endswith('32')
        if not (steady or early): continue
        prev=float(base[key]['trialRms'])
        trial=float(r['trialRms']);ordinary=float(r['controlRms'])
        if steady:gains.append(100*(1-trial/prev))
        passed=trial<=float(narrow[key]['trialRms'])+.25 if steady else (trial<=prev+1 and trial<ordinary)
        if not passed: failed.append(key)
        out.append(dict(scene=scene,run=run,pose=pose,ordinary=ordinary,draft=prev,trial=trial,relativeImprovement=100*(1-trial/prev),passed=passed))
if len(gains)==4 and np.mean(gains)<33:failed.append('mean steady gain')
if gains:print('Mean draw-32 improvement',round(np.mean(gains),4),'percent across',len(gains),'checks')
write('response',out)
print('RESPONSE HOLD' if failed else 'RESPONSE CHECKS PASS',failed)
