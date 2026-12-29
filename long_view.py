"""Self-contained interactive chart. Include only validated scalar metrics and IDs."""
import argparse
import json
from pathlib import Path

from evolve import read
from long_report import ARMS, best


def render(state):
    data={}
    for arm in ARMS:
        rows=state['arms'][arm]
        data[arm]=[]
        for i,r in enumerate(rows,1):
            b=best(rows[:i])
            data[arm].append(dict(tokens=r['tokens'],best=(b['score']-1)*100 if b else None,
                                  calls=r['cost']['calls'],feedback=r['feedback'],ok=r['ok'],
                                  gain=(r['score']-1)*100 if r['score'] else None,
                                  step=r['metrics']['step_ms'] if r['metrics'] else None))
    return TEMPLATE.replace('DATA_HERE',json.dumps(data,allow_nan=False).replace('<','\\u003c'))


TEMPLATE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-8B 冷启动搜索 · 昇腾双卡</title>
<style>
*{box-sizing:border-box}body{background:#f7f8fa;color:#182c3a;margin:0;font:15px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:30px 24px 50px}h1{font-size:clamp(23px,4vw,34px);margin:4px 0 8px;letter-spacing:-.5px}p{margin:0 0 18px;color:#546473}small{font-weight:650;color:#456579;letter-spacing:1px}
section{background:white;border:1px solid #dce4eb;border-radius:15px;padding:20px 24px;margin:17px 0}h2{font-size:17px;margin:0 0 8px}
#key{display:flex;gap:20px;flex-wrap:wrap;font-weight:650}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
svg{display:block;width:100%;min-width:570px;touch-action:pan-y}svg text{font:14px system-ui;fill:#586b79}
.grid{overflow:auto}.ctrl{display:flex;gap:16px;align-items:center;margin:14px 0;font-weight:650}
input{flex:1;accent-color:#007e69}table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap}td,th{padding:9px;border-bottom:1px solid #e5eaee}th{font-weight:500;color:#617281}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:650}
@media(max-width:640px){main{padding:16px 10px}section{padding:12px}body{font-size:13px}#key{gap:12px}}
</style><main>
<small>ASCEND　 /　 FSDPTURBO　 /　 QWEN3-8B</small>
<h1>20 轮搜索能换来多少提速？</h1>
<p>双卡训练 · 每步 4,096 token · 每 5 轮重新校准原生性能 · 下图为初筛结果</p>
<div id="key"></div>
<section><div class="ctrl"><label for="slider" id="label"></label><input type="range" min="1" max="20" value="20" id="slider"></div>
<div class="grid"><table><thead><tr><th>策略</th><th>本轮增益</th><th>最佳增益</th><th>步时 ms</th><th>本轮请求</th><th>累计 AI token</th></tr></thead><tbody id="tab"></tbody></table></div></section>
<section><h2>累计最佳有效吞吐增幅</h2><div class="grid"><svg id="gain" viewBox="0 0 980 235"></svg></div>
<h2>累计 AI token</h2><div class="grid"><svg id="tokens" viewBox="0 0 980 235"></svg></div></section>
<p>拖动滑块或在图中移动指针查看各轮。虚线标出 25% 初筛目标。第 1、2 轮均未通过数值检查。上图纵轴局部放大，只用于观察三条轨迹。改变轮次时查看截至该轮的最佳成绩，后续数据仍保留供比较。</p>
<p>所有 API 重试均计费。每组按独立运行计入共享成本。实际只运行了一组三条轨迹，不能将 20 轮视为 20 次独立重复。独立复测与达标判定见同目录的 report.md。</p></main>
<script>
const D=DATA_HERE;
const names=['A　模型自选','B　原版硬筛选','C　修复版软加分'],colors=['#3054af','#be571f','#008269'],ks=['A','B','C'];
const $=id=>document.getElementById(id), marks=(i)=>'<span style="color:'+colors[i]+'"><span class="dot" style="background:'+colors[i]+'"></span>'+names[i]+'</span>';
$('key').innerHTML=ks.map((k,i)=>marks(i)).join('');
const fmt=x=>x==null?'—':x.toFixed(3)+'%',X=n=>70+n*43;
function chart(id,field,idx,lo,hi,ticks){
let isGain=field==='best',y=v=>193-165*(v-lo)/(hi-lo);
let html='',line=(x,y,u,v,c,d='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-dasharray="'+d+'"/>',
text=(x,y,str,align='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'">'+str+'</text>';
for(let tick of ticks)html+=line(64,y(tick),896,y(tick),isGain&&tick===25?'#92a3ae':'#e1e8ed',isGain&&tick===25?'5 4':'')+text(52,y(tick)+5,isGain?tick+'%':(tick/1000)+'k','end');
for(let i=0;i<20;i++)html+=text(X(i),219,i+1);
html+=line(X(idx),15,X(idx),198,'#728694','3 3');
ks.forEach((key,k)=>{
let points=D[key].map((r,n)=>r[field]==null?'':X(n)+','+y(r[field])).filter(Boolean);
html+='<polyline points="'+points.join(' ')+'" stroke="'+colors[k]+'" stroke-width="3" stroke-linejoin="round" fill="none" '+(k===1?'stroke-dasharray="7 4"':'')+'/>';
let value=D[key][idx][field]; if(value!=null)html+='<circle cx="'+X(idx)+'" cy="'+y(value)+'" r="'+(7-k*1.65)+'" fill="'+colors[k]+'" stroke="white" stroke-width="1.2"/>';
});
$(id).innerHTML=html+text(927,219,'轮次');
}
function draw(){
let idx=+$('slider').value-1;
$('label').textContent='第 '+(idx+1)+' / 20 轮';
$('tab').innerHTML=ks.map((k,i)=>{let r=D[k][idx],s=r.ok?fmt(r.gain):r.feedback==='numeric_failure'?'数值失败':r.feedback==='no_legal_portfolio'?'无合规提案':'未通过';
return '<tr>'+[marks(i),s,fmt(r.best),r.step==null?'—':r.step.toFixed(2),r.calls,r.tokens.toLocaleString('en-US')].map(x=>'<td>'+x+'</td>').join('')+'</tr>'}).join('');
chart('gain','best',idx,23,26.5,[23,24,25,26,26.5]);chart('tokens','tokens',idx,0,160000,[0,40000,80000,120000,160000]);
}
$('slider').oninput=draw;
for(let id of ['gain','tokens'])$(id).onpointermove=e=>{let b=$(id).getBoundingClientRect();$('slider').value=Math.round(((e.clientX-b.left)*980/b.width-70)/43)+1;draw()};
draw();
</script></html>"""


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    (root/'index.html').write_text(render(read(root/'stage3.json')),encoding='utf-8')
