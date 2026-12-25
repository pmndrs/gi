// Run from the prepared checkout. Keep one separate results directory per adapter.
import { execFileSync, spawnSync } from 'node:child_process';
import { readFileSync, existsSync, mkdirSync, writeFileSync, statSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
const [id,gpu,folder,flag]=process.argv.slice(2);
const plan=JSON.parse(readFileSync(new URL('trees.json',import.meta.url),'utf8'));
assert(Object.hasOwn(plan,id) && ['intel','nvidia','apple'].includes(gpu) && folder && (!flag || flag==='--verify'));
const {tree,filter}=plan[id];
const git=(...args)=>execFileSync('git',args,{encoding:'utf8'}).trim();
assert.equal(git('rev-parse','HEAD^{tree}'),tree,'Wrong committed source or page order');
assert.equal(git('status','--porcelain','--untracked-files=normal'),'','Expected clean checkout');
assert(existsSync('node_modules'),'Install the pinned dependencies');
const assets=JSON.parse(readFileSync(new URL('assets.sha256.json',import.meta.url),'utf8'));
for(const [path,hash] of Object.entries(assets)){
    const digest=createHash('sha256');
    for await(const chunk of createReadStream(path))digest.update(chunk);
    assert.equal(digest.digest('hex'),hash,'Asset mismatch at '+path);
}
const out=resolve(folder),capture=join(out,id),report=join(out,id+'.json'),release=join(out,'.released');
const args=['tools/reference/bench-lock.ts','run','--cpu-timed','--what','GI-291 '+id,'--',process.execPath,
 'tools/gpu/run.ts','--filter',filter,'--timeout','120000','--out',capture,'--json',join(capture,'report.json')];
if(gpu!=='apple')args.push('--gpu',gpu);
if(flag){console.log('Verified',id,tree,filter,gpu);process.exit(0);}
assert(!existsSync(report) && !existsSync(capture),'Existing attempt, refusing to overwrite');
mkdirSync(out,{recursive:true});
if(existsSync(release))await delay(Math.max(0,18000+statSync(release).mtimeMs-Date.now()));
mkdirSync(capture);
const result=spawnSync(process.execPath,args,{stdio:'inherit'});
writeFileSync(release,new Date().toISOString());
assert.equal(result.status,0,'Launch failed. Inspect the raw capture before proceeding.');
const raw=readFileSync(join(capture,'report.json'));
const r=JSON.parse(raw);
assert(r.ok && r.pages.every(p=>p.outcome==='pass'));
assert(!r.adapter.isFallbackAdapter && r.adapter.vendor.toLowerCase()===gpu,'Adapter mismatch');
for(const k of Object.keys(plan)){
    if(!existsSync(join(out,k+'.json')))continue;
    const prev=JSON.parse(readFileSync(join(out,k+'.json')));
    for(const f of ['vendor','architecture','device','description'])assert.equal(r.adapter[f],prev.adapter[f],'Adapter changed');
}
writeFileSync(report,raw,{flag:'wx'});
console.log('Validated',id,r.adapter.vendor,r.adapter.architecture,r.commit);
