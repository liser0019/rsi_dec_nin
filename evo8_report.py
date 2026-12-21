"""Build a static, offline Chinese report for a verified OpenRSI search."""
import argparse
from html import escape
from pathlib import Path
import evo8
import evo8_confirm
from evolve import read
from ascend.report import indicators, STYLE


def pct(score):
    return f'{score-1:+.2%}' if score is not None else '未通过'


def label(p):
    norm = '融合 RMSNorm' if p['rms'] else '原生 RMSNorm'
    if 'code' in p:
        return f"逐层预取 {p['code']}，保留末 {p['retain']} 层，{p['opt']}，词表切 {p['chunks']} 份，{norm}，SUM={p['sum']}"
    return f"前向 {p['f']}，反向 {p['b']}，保留末 {p['retain']} 层，{p['opt']}，词表切 {p['chunks']} 份，{norm}，SUM={p['sum']}"


def trend(history, threshold):
    """Keep failed trials off the numeric axis and show the fixed gate."""
    scores=[r['score'] for r in history if r['score'] is not None]
    top, bottom=max(threshold,*scores) if scores else threshold, min([.995,*scores])
    def y(score):
        return 36+150*(top-score)/(top-bottom)
    lines=['<div class="panel scroll"><div class="line"><b>初筛吞吐增幅 · 相对上轮最优</b>'
           '<span><span class="gain">● SUM 后缩放</span>　<span class="base">■ 默认规约</span>　'
           '<span class="bad">× 未通过验证</span></span></div>',
           '<svg viewBox="0 0 1040 230" role="img" aria-label="各轮吞吐变化与晋级门槛，数据详见下表">']
    for val,title in [(threshold,'门槛 '+pct(threshold)),(1,'0%')]:
        pos=y(val)
        lines.append(f'<text x="95" y="{pos+4}" text-anchor="end">{title}</text>'
                     f'<path d="M107 {pos}H1030" stroke="#849aab" stroke-dasharray="5 4"/>')
    for i,r in enumerate(history):
        x=130+46*i
        score=r['score']
        lines.append(f'<g><title>{r["id"]}　{pct(score)}</title>'
                     f'<text x="{x}" y="220" text-anchor="middle">{i+1:02d}</text>')
        if score is None:
            lines.append(f'<path d="M{x-5} 189l10 10m0 -10l-10 10" stroke="#a44921" stroke-width="3"/>')
        else:
            pos=y(score)
            use_sum=r['program']['sum']
            color='#00796b' if use_sum else '#415d80'
            lines.append(f'<path d="M{x} {y(1)}V{pos}" stroke="{color}" stroke-opacity=".4" stroke-width="3"/>')
            lines.append(f'<circle cx="{x}" cy="{pos}" r="6" fill="{color}"/>' if use_sum else
                         f'<rect x="{x-5}" y="{pos-5}" width="10" height="10" fill="{color}"/>')
        lines.append('</g>')
    return ''.join(lines)+'</svg></div>'


def render(root):
    archive=root/'holdout'/'confirmation.json'
    result=evo8_confirm.run(root,offline=True) if archive.is_file() and read(archive)['complete'] else None
    s=read(root/'search.json')
    if result is None and s['complete']:
        evo8.run_screen(root,offline=True)
    a=s['anchor']
    history=s['history'][2:]
    eligible=[x for x in history if x['score'] is not None]
    best=max(eligible,key=lambda h:h['score']) if eligible else None
    n=len(eligible)
    header='初筛进行中' if not s['complete'] else '初筛结束，等待复测'
    if s['complete'] and not best:
        header='无有效候选，保留上轮最优'
    if result:
        header='保留上轮最优' if result['accepted']=='anchor' else result['accepted']+' 晋级'
    body=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">""",
        '<title>8B 双卡训练 · OpenRSI 进化轨迹</title><style>',STYLE,
        'h2{margin-top:25px}td:first-child,th:first-child{text-align:left}details{padding:8px 0}',
        '.bad{color:#9a4126}.metrics{margin-bottom:16px}',
        'summary{font-weight:600}a{color:#00695d}code{white-space:pre-wrap}tr:hover{background:#eef8f7}',
        '</style></head><body><main><header><div class="line"><span class="brand">OpenRSI　/　FSDPTurbo</span>',
        f'<span class="decision">{escape(header)}</span></div><h1>Qwen3-8B · {len(history)} 轮自主搜索</h1>',
        f'<p>2 × Ascend 950DT　·　每步 4,096 token　·　通过数值检查 {n}/{len(history)}　·　初筛门槛 {pct(s["threshold"])}</p></header>']
    if 'policy' in s:
        policy='按噪声校准' if s['policy']['adaptive'] else '至少 2%'
        stats=s.get('analysis',{})
        seconds=sum(read(f)['controller_seconds'] for f in (root/'cost').glob('*.json'))
        body.append(f'<p>Infra8 · 采用{policy}的晋级规则，初筛噪声估计 {s["calibration"]["sigma_pair"]:.3%}。'
                    f'已有记录的初筛控制器用时折合 {2*seconds/3600:.3f} 卡时，不含排队、独立复测及未写入的中断。</p>')
        if stats:
            body.append(f'<p>模型返回 {stats["attempts"]} 次，拒绝 {stats["rejected"]} 次。'
                        f'网关已报告 {stats["tokens"]:,} token，缺失用量 {stats["missing_usage"]} 次。</p>')
    if result:
        ab=result['abba']
        body+=['<h2>独立种子复测 · 新候选相对上轮最优</h2>',indicators(ab['baseline'],ab['candidate']),
               f'<p>正序 {pct(ab["ab"]["score"])}，反序 {pct(ab["ba"]["score"])}。两组各 48 个稳态步。'
               f'相对另测的单次原生基线，候选吞吐变化 {pct(result["vs_native"]["score"])}。'
               '首步未分片参考、全状态比对和检查点恢复通过。</p>']
        body+=['<details><summary>查看复测配置和原生对照</summary><p>'+escape(label(result['program']))+'</p>',
               indicators(result['native'],ab['candidate']),'<a href="holdout/confirmation.json">复测记录</a></details>']
    if best:
        body+=[f'<h2>初筛最高分 · {best["id"]} 相对上轮最优</h2>',indicators(a,best['metrics'])]
    body+=[trend(history,s['threshold']),'<h2>逐轮实测</h2><p class="detail">未通过数值检查的结果不参与排名。点击轮次查看假设与原始记录。</p>',
          '<div class="panel scroll"><table><thead><tr><th>轮次</th><th>父代</th><th>MFU</th><th>步时 ms</th><th>P95 ms</th><th>GiB/卡</th><th>token/s</th><th>梯度规约</th><th>对上轮最优</th></tr></thead><tbody>']
    for r in s['history']:
        title={'native':'原生','anchor':'上轮最优'}.get(r['id'],r['id'])
        if 'mode' in r:
            phase={'imported':'跨轮提案复用','warm':'经验起点','diversify':'切换机制','explore':'探索不确定性',
                   'escape':'停滞后换方向','refine':'微调'}[r['mode']]
            body.append('<tr><th colspan="9">'+phase+'</th></tr>')
        elif title.startswith('r') and (int(title[1:])-1)%5==0:
            phase=evo8.PHASES[(int(title[1:])-1)//5]
            body.append('<tr><th colspan="9">'+phase+'</th></tr>')
        link=f'<a href="#{title}">{title}</a>' if title.startswith('r') else title
        head=f'<tr><th>{link}</th><td>{escape(r["parent"] or "—")}</td>'
        if r['metrics'] is None:
            reason='显存不足' if r['feedback']=='npu_oom' else '数值不一致'
            body.append(head+f'<td class="bad" colspan="7">{reason}，已排除</td></tr>')
            continue
        m=r['metrics']
        body.append(head+f"""<td>{m['mfu_pct']:.2f}%</td><td>{m['step_ms']:.2f}</td><td>{m['p95_ms']:.2f}</td>
        <td>{m['peak_gib']:.2f}</td><td>{m['tokens_s']:,.0f}</td>
        <td>{"SUM 后缩放" if r['program']['sum'] else "默认"}</td><td>{pct(r['score'])}</td></tr>""")
    body+=['</tbody></table></div><h2>提案依据与配置</h2><div class="panel">']
    for r in history:
        name=r['id']
        log=read(root/(name+'.json'))
        program=r['program']
        body.append(f'<details id="{name}"><summary>{name}　{escape(log["hypothesis"])}</summary><p>{escape(label(program))}</p>')
        if 'mlp' in program:
            body.append('<pre><code>'+escape(program['mlp'])+'</code></pre>')
        if 'failure' in r:
            body.append('<p>'+escape(str(r['failure']))+'</p>')
        if r['feedback']=='npu_oom':
            body.append(f'<a href="{name}/oom.json">内存记录</a></details>')
            continue
        body.append(f'<a href="{name}.json">模型输入与输出</a>　<a href="{name}/rank0.json">Rank 0</a>　<a href="{name}/rank1.json">Rank 1</a></details>')
    body+=['</div><aside><h3>实测口径</h3><p>每一轮从同一组随机初始化权重重新开始。36 个训练步，含 6 步审计，另有 3 个 10 步窗口，每个窗口前 2 步预热。'
           '初筛以两次上轮最优配置的合并稳态吞吐为参照。初筛通过不等于晋级。采用合成数据，不能用于衡量收敛或长时间稳定性。</p>'
           '<p>MFU 按每张卡 432 TFLOPS 的 BF16 Cube 峰值、每 token 47,221,407,744 FLOPs 估计。'
           '代码表达式由模型在受限语法内生成。参数范围、可用算子与评测逻辑由框架设定。</p></aside></main></body></html>']
    return ''.join(body)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    (root/'index.html').write_text(render(root),encoding='utf-8')
