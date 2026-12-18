// Generate a self-contained receiver and pacing report from completed runs.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const [out, ...dirs] = process.argv.slice(2);
if (!dirs.length) throw new Error('Usage: node tools/audit/visibility-report.mjs report.html results-dir [other-results-dir]');
const shots = {}, rails = [], points = {}, sun = {};
for (const dir of dirs) {
    for (const name of readdirSync(dir).filter(key => key.endsWith('.json') && (key.includes('_rail') || key.includes('_spikes')))) {
        const row = JSON.parse(readFileSync(join(dir, name), 'utf8'));
        const p = new URLSearchParams(row.query);
        const lights = row.stats.counters['radiance-cache']['explicit emitters'];
        if (p.has('noCaster') || row.width !== 1920 || row.height !== 1080 || p.has('directSeries')) continue;
        if (p.has('spikes') && p.get('rays') === '52000' && lights === 32 && row.moving?.spikes?.sentinels) {
            sun[p.get('sunFilter') ?? '1'] = row.moving.spikes.sentinels.find(v => v.x === 1072 && v.y === 688);
        }
        if (p.has('rail')) {
            const label = lights + ' lights · ' + Number(p.get('rays')) / 1000 + 'k · ' +
                (p.has('stable') ? 'stable' : 'control') + (p.has('repeat') ? ' · repeat' : '') + (p.has('sunFilter') ? ' · PCF ' + p.get('sunFilter') : '');
            const { fps, p95, late, giMs } = row.summary;
            rails.push({ label, fps, p95, late, giMs, intervals: row.intervals.map(v => +v.toFixed(2)) });
        } else if (p.get('rays') === '80000' && row.moving?.spikes?.sentinels) {
            const key = lights + (p.has('stable') ? 'on' : 'off');
            points[key] = row.moving.spikes.sentinels;
            if (p.has('stable')) shots[lights] = readFileSync(join(dir, name.replace(/json$/, 'png'))).toString('base64');
        }
    }
}
const choices = [[32,424,464,350,'Curtain fold'],[32,1048,560,346,'Silhouette beside curtain'],[8,504,536,356,'Torus lighting cloth'],[8,968,744,323,'Floor near lights'],[32,1072,688,330,'Floor display outlier'],[8,696,640,308,'Moving torus opening']];
const cases = choices.map(([n,x,y,frame,title]) => {
    const pair = ['off','on'].map(state => points[n+state].find(v => v.x === x && v.y === y && v.frame === frame));
    if (pair.some(v => !v) || !shots[n]) throw new Error('Missing paired spike capture for ' + title);
    return { n,x,y,frame,title,pair };
});
if (sun[1] && sun[3]) cases.push({ n: 32, x: 1072, y: 688, frame: 330, title: 'Sun shadow filter', pair: [sun[1], sun[3]], sun: true });
writeFileSync(out, `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sponza · Visibility review</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:36px 20px 70px;background:#101719;color:#f7f6ee;max-width:1090px;font:16px/1.5 system-ui}small,p{color:#b4c2c5}h1{font-size:clamp(30px,4.5vw,50px);letter-spacing:-.04em;margin:.2em 0}h2{margin:0 0 .35em}header{color:#83edc8;font-weight:650;letter-spacing:.12em;font-size:12px}section{margin-top:30px;padding-top:22px;border-top:1px solid #405056}select{max-width:100%;background:#1b292e;border:1px solid #637378;color:inherit;padding:.55em;border-radius:6px;font:inherit}figure{position:relative;margin:0}img{display:block;width:100%;border-radius:6px}i{position:absolute;width:18px;height:18px;border:2px solid white;box-shadow:0 0 0 2px #001e23;border-radius:50%;transform:translate(-50%,-50%)}.row{display:grid;grid-template-columns:1.25fr 1fr;gap:24px;margin-top:22px}b{color:#83edc8}.orange{color:#ffb86e}svg{width:100%;display:block}#nums,#values{font:14px/1.75 ui-monospace,monospace}#plot{margin:18px 0;background:#162126}label{display:block;margin-bottom:10px}#values{white-space:pre-line} @media(max-width:760px){.row{grid-template-columns:1fr}}
</style><header>PMNDRS GI LAB &nbsp; / &nbsp; WEBGPU &nbsp; / &nbsp; 1920 × 1080</header>
<h1>Where the curtain flickers</h1><p>Compare the same pixel across three frames. Both runs use selective updates. The curtain comparisons toggle visibility stabilization. The sun comparison keeps it on and changes only the filter radius. The scene preview marks the location on the last captured frame.</p>
<select id="pixel" aria-label="Receiver"></select><div class="row"><figure><img id="preview" alt="Sponza courtyard at the end of the selected replay"><i id="ring"></i></figure><div>
<label><select id="signal" aria-label="Signal"><option value="irradiance">Linear irradiance</option><option value="display">Display luma</option></select></label>
<small id="coord"></small><svg viewBox="0 0 360 132" id="tri"></svg><div id="values"></div></div></div>
<section><h2>Frame pacing</h2><p>Moving camera and moving lights. The dashed line marks 16.67 ms. Each column shows one frame interval, capped at 40 ms for the chart. The statistics include every frame.</p>
<select id="rail" aria-label="Timing run"></select><svg id="plot" viewBox="0 0 900 155" preserveAspectRatio="none"></svg><div id="nums"></div>
<small>Probe ray limits are per frame. The 80k runs update one eighth of probes on average. The 52k runs update one sixteenth. Both retain two bounces and the same shadow budget. Timing varies with machine load.</small></section>
<script>
const {cases,shots,rails}=${JSON.stringify({cases,shots,rails}).replaceAll('<','\\u003c')};
const el=id=>document.getElementById(id);
function choose(id,labels,fn){labels.forEach((label,i)=>el(id).add(new Option(label,i)));el(id).onchange=fn;fn()}
function point(){
 const c=cases[+el('pixel').value],s=el('signal').value;
 el('preview').src='data:image/png;base64,'+shots[c.n];
 el('ring').style.left=c.x/19.2+'%';el('ring').style.top=c.y/10.8+'%';
 el('coord').textContent=(c.sun?'Sun shadow radius in texels · ':'')+'Pixel ('+c.x+', '+c.y+') · frames '+(c.frame-1)+'–'+(c.frame+1);
 const a=c.pair.map(v=>v[s]),max=Math.max(...a.flat(),0.001);
 el('tri').innerHTML=a.map((v,k)=>'<polyline points="'+v.map((p,i)=>(20+i*160)+','+(124-p/max*110)).join(' ')+'" stroke="'+(k?'#83edc8':'#ffb86e')+'" stroke-width="3" fill="none"/>').join('');
 el('values').innerHTML=a.map((v,k)=>'<b class="'+(k?'':'orange')+'">'+(c.sun?(k?'Radius 3':'Radius 1'):(k?'Stable ':'Control'))+'</b> '+v.map(n=>n.toFixed(s==='display'?1:4)).join(' → ')).join('\\n');
}
function timing(){
 const r=rails[+el('rail').value];
 el('plot').innerHTML=r.intervals.map((v,i)=>'<path stroke="'+(v>20?'#ffb86e':'#83edc8')+'" d="M'+i*900/r.intervals.length+' 155v-'+Math.min(v,40)*3.8+'"/>').join('')+'<path d="M0 91.67H900" stroke="white" stroke-dasharray="7 4"/>';
 el('nums').textContent=r.fps.toFixed(2)+' fps · '+r.p95.toFixed(1)+' ms p95 · '+r.late+' of '+r.intervals.length+' frames over 20 ms · '+r.giMs.toFixed(2)+' ms mean GI';
}
el('signal').onchange=point;choose('pixel',cases.map(c=>c.title+' · '+c.n+' lights'),point);choose('rail',rails.map(r=>r.label),timing);
</script></html>`);
