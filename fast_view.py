"""Local interactive view of the verified C/D rounds. Contains no prompts or replies."""
import csv
import json
from pathlib import Path
import argparse

from evolve import read


def render(root):
    with (root/'rounds.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    series={}
    for arm in 'CD':
        items=[r for r in rows if r['arm']==arm]
        if [int(r['round']) for r in items]!=list(range(1,21)):
            raise ValueError('expected a complete 20 round comparison')
        series[arm]=[dict(tokens=int(r['cumulative_tokens']),calls=int(r['calls']),
            best=(float(r['best'])-1)*100 if r['best'] else None,
            gain=(float(r['score'])-1)*100 if r['score'] else None,
            ms=float(r['step_ms']) if r['step_ms'] else None,
            time=float(r['cumulative_seconds']),early=r['early']=='True',
            kept=int(r['dropped'])>0,valid=r['acceptable']=='True') for r in items]
    summary=read(root/'summary.json')
    return HTML.replace('SERIES_HERE',json.dumps(series,allow_nan=False)).replace(
        'TOTAL_HERE',format(summary['api']['total_tokens'],','))


HTML="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>双卡冷启动实验 · 逐轮成本</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f5;color:#172e39;font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1030px;margin:auto;padding:32px 22px}h1{margin:4px 0 8px;font-size:clamp(24px,4vw,34px);letter-spacing:-.7px}
small{color:#476472;letter-spacing:1.6px}p{margin:6px 0 16px;color:#4b6570}
section{background:white;border:1px solid #d5dfe3;border-radius:12px;padding:18px 22px;margin:15px 0}
.legend,.ctrl{display:flex;align-items:center;flex-wrap:wrap;gap:20px}.ctrl{margin:10px 0}label{font-weight:bold}
input{flex:1;accent-color:#057763}.c{color:#355b9f}.d{color:#00775e}button{font:inherit;cursor:pointer;color:inherit;background:#f5f8fa;border:1px solid #cbd5da;border-radius:6px}
svg{width:100%;min-width:600px;display:block;touch-action:pan-y}svg text{font:14px system-ui;fill:#516776}
.scroll{overflow:auto}table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap}
td,th{padding:8px;border-bottom:1px solid #e2eaed}td:first-child,th:first-child{text-align:left;font-weight:bold}
th{font-weight:500;color:#58737f}.numbers{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.numbers div{padding:14px;background:#e7f1ee;border-radius:9px}.numbers b{display:block;font-size:clamp(18px,3vw,27px);color:#075747}
h2{margin:10px 0;font-size:17px}#events{font-size:14px}a{color:#29568b}
@media(max-width:630px){body{font-size:13px}main,section{padding:12px}.numbers{gap:5px}.numbers div{padding:7px}.ctrl{gap:8px}}
</style>
<main><small>ASCEND 950DT　 /　 FSDPTURBO　 /　 QWEN3-8B</small>
<h1>逐项去重和早停能省多少搜索成本？</h1>
<p>双卡冷启动 · 每步 4,096 token · 每 10 轮校准一次原生基线 · 以下均为初筛</p>
<div class="legend"><b class="c">━━ C　整份退回，完整评测</b><b class="d">┅┅ D　逐项去重，第 3 步检查</b></div>
<section>
<div class="ctrl"><label for="round" id="label">轮次</label><input id="round" type="range" min="1" max="20" value="20">
<button id="first">首次越过 20%</button><button id="split">首次分歧</button><button id="end">末轮</button></div>
<h2>截至所选轮次，D 相对 C 的变化</h2>
<div class="numbers"><div>累计 AI token<b id="deltaT"></b></div><div>候选耗时<b id="deltaS"></b></div><div>最佳吞吐增幅差<b id="deltaG"></b></div></div>
<div class="scroll"><table><thead><tr><th>组别</th><th>本轮吞吐增幅</th><th>最佳增幅</th><th>本轮步时</th><th>累计 AI token</th><th>累计候选秒数</th></tr></thead><tbody id="table"></tbody></table></div>
<p id="events"></p>
</section>
<section><h2>累计最佳吞吐增幅</h2><div class="scroll"><svg id="best" viewBox="0 0 920 190"></svg></div>
<h2>累计 AI token</h2><div class="scroll"><svg id="tokens" viewBox="0 0 920 190"></svg></div>
<h2>累计候选执行秒数</h2><div class="scroll"><svg id="time" viewBox="0 0 920 190"></svg></div>
<p>拖动滑块或在曲线中移动指针。吞吐纵轴局部放大，水平虚线标出 25% 目标。首轮两组均数值失败，最佳成绩从第 2 轮开始。初筛指标需经独立复测确认。</p></section>
<p>两个版本各有一条轨迹，共享同轮相同请求和完整测量，逐组按独立使用计入成本。网关实际返回 TOTAL_HERE 个 token。候选秒数不含排队、校准、模型调用及独立复测。</p>
<a href="report.md">独立验收报告</a>　<a href="rounds.csv">下载逐轮数据</a></main>
<script>
const D=SERIES_HERE,colors={C:'#355b9f',D:'#00775e'},keys=['C','D'];
const $=x=>document.getElementById(x),X=i=>68+43*i,signed=(x,n)=> (x>0?'+':'')+x.toFixed(n),pct=x=>x==null?'—':x.toFixed(3)+'%';
function plot(k,idx,ticks){
 const Y=v=>151-129*(v-ticks[0])/(ticks.at(-1)-ticks[0]);
 let g='';
 for(let v of ticks){
  let label=k==='best'?v+'%':k==='tokens'?v/1000+'k':v;
  g+='<path stroke="'+(v===25?'#8a9caa':'#d9e0e7')+'" stroke-dasharray="'+(v===25?'5 3':'0')+'" d="M62 '+Y(v)+' H895"/><text x="52" y="'+(Y(v)+4)+'" text-anchor="end">'+label+'</text>';
 }
 for(let i=0;i<20;i++)g+='<text text-anchor="middle" x="'+X(i)+'" y="177">'+(i+1)+'</text>';
 g+='<path stroke="#748b92" stroke-dasharray="4 4" d="M'+X(idx)+' 14V157"/>';
 for(let a of keys){
  let pts=D[a].map((r,i)=>r[k]==null?'':X(i)+','+Y(r[k])).filter(Boolean).join(' ');
  g+='<polyline fill="none" stroke="'+colors[a]+'" stroke-width="3" stroke-linejoin="round" stroke-dasharray="'+(a==='D'?'7 4':'0')+'" points="'+pts+'"/>';
  const v=D[a][idx][k];
  if(v!=null)g+='<circle fill="'+colors[a]+'" stroke="white" cx="'+X(idx)+'" cy="'+Y(v)+'" r="'+(a==='C'?7:4)+'"/>';
 }
 $(k).innerHTML=g;
}
function draw(){
 let i=Number($('round').value)-1,c=D.C[i],d=D.D[i];
 $('label').textContent='第 '+(i+1)+' / 20 轮';
 $('deltaT').textContent=signed(d.tokens-c.tokens,0);
 $('deltaS').textContent=signed(d.time-c.time,1)+' 秒';
 $('deltaG').textContent=c.best==null||d.best==null?'—':signed(d.best-c.best,3)+' 个百分点';
 $('table').innerHTML=keys.map(a=>{let r=D[a][i];
 let values=[a,r.early?'第 3 步早停':!r.valid?'未通过':pct(r.gain),pct(r.best),r.ms?r.ms.toFixed(2)+' ms':'—',r.tokens.toLocaleString('en-US'),r.time.toFixed(1)];
 return '<tr class="'+a.toLowerCase()+'">'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>'}).join('');
 let kept=D.D.slice(0,i+1).filter(r=>r.kept).length,early=D.D.slice(0,i+1).filter(r=>r.early).length;
 $('events').textContent='本轮 C 请求 '+c.calls+' 次，D 请求 '+d.calls+' 次。'+(d.kept?'D 保留了同一份回复中的有效提案。':'')+'D 累计逐项去重 '+kept+' 轮，提前终止 '+early+' 轮。';
 plot('best',i,[22.5,23,23.5,24,24.5,25,25.5]);plot('tokens',i,[0,15000,30000,45000,60000]);plot('time',i,[0,300,600,900,1200]);
}
const select=n=>{$('round').value=Math.max(1,Math.min(20,n));draw()};
$('round').oninput=draw;$('first').onclick=()=>select(D.D.findIndex(r=>r.best>20)+1);
$('split').onclick=()=>select(D.D.findIndex((r,i)=>r.tokens!==D.C[i].tokens)+1);$('end').onclick=()=>select(20);
for(let id of ['best','tokens','time'])$(id).onpointermove=e=>{let b=$(id).getBoundingClientRect();select(Math.round(((e.clientX-b.left)*920/b.width-68)/43)+1)};
draw();
</script></html>"""


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    (root/'index.html').write_text(render(root),encoding='utf-8')
