"""Render a self-contained Chinese report for an ascend.perf evidence directory."""

import argparse
import json
import math
import re
from html import escape
from pathlib import Path

from ascend.metrics import summarize
from ascend.task import EIGHT, STAGES


def safe(value):
    return escape(str(value), quote=True)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value, digits=2, sign=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        return '—'
    return format(value, ('+' if sign else '') + f',.{digits}f')


def percent(ratio):
    return number(100 * (ratio - 1), sign=True) + '%' if ratio is not None else '—'


def recipe(config):
    if not config:
        return '—'
    impl = {'dtensor': 'DTensor', 'local': '本地分片', 'foreach': 'Foreach', 'packed': '向量打包'}.get(config['optimizer'], '未知')
    keep = '保留权重' if config['keep'] else '重新分片'
    if config.get('partial'):
        keep = '保留后 18 层'
    head = ' · 独立输出头' if config.get('split_head') else ''
    return f'{impl} · {keep}{head} · {safe(config["forward"])}/{safe(config["backward"])}'


def load_run(folder, name, work):
    # Only the trusted schema can select a local directory. Never use response text as a path.
    if not re.fullmatch(r'base|repeat|bridge|trial[1-9]\d*|confirm_[ab][12]', name):
        raise ValueError('invalid run name')
    verified = folder / name / 'verified.json'
    raw = folder / name / 'rank0.json'
    if not verified.is_file() and not raw.is_file():
        return {}
    run = read(verified if verified.is_file() else raw)
    info = run.get('info', run)
    if run.get('times'):
        stages = run.get('stage_ms') or (run.get('metrics') or {}).get('stage_ms')
        run['metrics'] = summarize(work, run['times'], info['nparams'], info['device'], info['cube_cores'])
        if stages:
            run['metrics']['stage_ms'] = stages
    return run


def indicators(base, candidate):
    cells = []
    for key, title, unit, precision in (
        ('mfu_pct', 'MFU', '%', 2),
        ('step_ms', '稳态步时', 'ms', 2),
        ('tokens_s', '双卡吞吐', 'token/s', 0),
        ('p95_ms', 'P95 步时', 'ms', 2),
    ):
        a, b = base.get(key), candidate.get(key)
        delta, color = '', ''
        if a and b:
            change = b / a - 1
            delta = (number(b - a, sign=True) + ' 个百分点' if key == 'mfu_pct'
                     else number(change * 100, sign=True) + '%')
            color = 'gain' if (change if key in ('tokens_s', 'mfu_pct') else -change) > 0 else 'neutral'
        value = b if b is not None else a
        label = '基线 ' + number(a, precision) if b is not None else '仅基线'
        cells.append(f'<article><span>{title}</span><strong>{number(value, precision)}'
                     f'<small>{unit}</small></strong><div>{label} <b class="{color}">{delta}</b></div></article>')
    return '<div class="metrics">' + ''.join(cells) + '</div>'


def latency_plot(runs):
    """One SVG row per successful run, all on the same horizontal latency scale."""
    rows = []
    for title, row, is_b, _ in runs:
        windows = row.get('times', [])
        samples = [ms for t in windows for ms in t.get('step_ms', [])]
        if samples:
            rows.append((title, windows, is_b, row['metrics'], samples))
    if not rows:
        return '<p>当前没有可绘制的逐步时延记录。</p>'
    lo = min(min(r[-1]) for r in rows)
    hi = max(max(r[-1]) for r in rows)
    margin = max(.5, (hi - lo) * .05)
    lo, hi = max(0, lo - margin), hi + margin

    def x(ms):
        return 130 + 705 * (ms - lo) / (hi - lo)

    h = 49 * len(rows) + 35
    svg = [f'<svg role="img" aria-label="稳态步时散点图，单位毫秒" viewBox="0 0 1000 {h}">']
    for index in range(6):
        value = lo + index * (hi - lo) / 5
        pos = x(value)
        svg.append(f'<path d="M{pos:.2f},22V{h-5}" stroke="#e0e7ec"/>'
                   f'<text x="{pos:.2f}" y="15" text-anchor="middle">{value:.1f}</text>')
    svg.append('<text x="870" y="15">P50 ／ P95</text>')
    for i, (title, windows, is_b, metrics, samples) in enumerate(rows):
        y = i * 49 + 48
        color = '#00796d' if is_b else '#415d80'
        svg.append(f'<text x="1" y="{y+4}" style="fill:{color};font-weight:650">{safe(title)}</text>'
                   f'<path d="M{x(min(samples)):.2f},{y}H{x(max(samples)):.2f}" stroke="{color}" opacity=".4"/>')
        for j, window in enumerate(windows):
            vertical = y + 26 * ((j+.5) / len(windows) - .5)
            for k, ms in enumerate(window['step_ms'], 1):
                svg.append(f'<circle cx="{x(ms):.2f}" cy="{vertical:.1f}" r="3.6" fill="{color}" opacity=".68">'
                           f'<title>{safe(title)} · 窗口 {j+1} · 稳态第 {k} 步 · {ms:.2f} ms</title></circle>')
        svg.append(f'<text x="870" y="{y+4}">{metrics["p50_ms"]:.1f} ／ {metrics["p95_ms"]:.1f}</text>')
    return ('<div class="scroll">' + ''.join(svg) + '</svg></div><p class="note">'
            '每个点代表一步，上下分层代表不同计时窗口。横轴为毫秒，越靠左越快。悬停可查看单步时延。</p>')


def run_table(runs):
    out = ['<div class="scroll"><table><thead><tr><th>运行</th><th>AdamW · 前向后策略 · 预取</th>'
           '<th>MFU</th><th>步时 ms</th><th>token/s</th><th>P95 ms</th><th>峰值 GiB</th>'
           '<th>步数</th><th>结果</th></tr></thead><tbody>']
    for label, run, is_b, message in runs:
        m = run.get('metrics') or {}
        cls = 'trial' if is_b else 'base'
        out.append(f'<tr><th class="{cls}">{safe(label)}</th><td>{recipe(run.get("recipe"))}</td>')
        for key, scale in (('mfu_pct', 2), ('step_ms', 2), ('tokens_s', 0),
                           ('p95_ms', 2), ('peak_gib', 2), ('step_samples', 0)):
            unit = '%' if key == 'mfu_pct' and m else ''
            out.append(f'<td>{number(m.get(key), scale)}{unit}</td>')
        out.append(f'<td>{safe(message)}</td></tr>')
    return ''.join(out) + '</tbody></table></div>'


def stage_plot(runs):
    """Show absolute audit-stage times on a shared scale, separately from steady timing."""
    rows = []
    for title, run, _, _ in runs:
        stages = (run.get('metrics') or {}).get('stage_ms') or {}
        values = [stages.get(k) for k in STAGES]
        if all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values) and sum(values):
            rows.append((title, values))
    if not rows:
        return ''
    colors = ('#4876a5', '#00796d', '#d0933c', '#8667a7')
    scale = 470 / max(sum(values) for _, values in rows)
    svg = [f'<svg role="img" aria-label="审计阶段耗时，单位毫秒" viewBox="0 0 1000 {36+34*len(rows)}">']
    for j, (label, color) in enumerate(zip(('前向', '反向', '梯度裁剪', '优化器'), colors)):
        svg.append(f'<rect x="{632+94*j}" y="7" width="10" height="10" fill="{color}" rx="2"/>'
                   f'<text x="{705+94*j}" y="17" text-anchor="end">{label}</text>')
    for i, (title, values) in enumerate(rows):
        x, y = 130., 41+34*i
        svg.append(f'<text x="1" y="{y+4}" style="font-weight:650">{safe(title)}</text>')
        for j, (ms, color) in enumerate(zip(values, colors)):
            width = scale * ms
            svg.append(f'<rect x="{x:.2f}" y="{y-8}" width="{width:.2f}" height="16" fill="{color}"/>'
                       f'<text x="{705+94*j}" y="{y+4}" text-anchor="end">{ms:.2f}</text>')
            x += width
    return ('<h3>审计阶段耗时 · 毫秒</h3><div class="scroll">' + ''.join(svg) +
            '</svg></div><p class="note">第 4–6 步在各阶段边界同步，先取两卡较慢值，再取三步中位数。'
            '图中耗时用于定位瓶颈，单独计量，未纳入稳态步时与排名。</p>')


def panel(identifier, title, compare, base, candidate, rows, note, eight=False):
    plot = latency_plot(rows)
    if eight and identifier == 'screening' and base.get('step_ms'):
        limit = 2 * base['step_ms']
        measured = [r for r in rows if r[1].get('times')]
        near = [r for r in measured if r[1]['metrics']['step_ms'] <= limit]
        if 1 < len(near) < len(measured):
            plot = ('<p class="note">局部图展示步时不超过重复基线两倍的配置。下方可展开全部配置。</p>'
                    + latency_plot(near) + '<details><summary>查看完整时延范围</summary>'
                    + plot + '</details>')
    return (f'<section id="{identifier}"><div class="line"><h2>{safe(title)}</h2>'
            f'<span>{safe(compare)}</span></div>{indicators(base, candidate)}'
            f'<p class="detail">{safe(note)}</p><div class="panel">{run_table(rows)}'
            '<p class="note">预取按前向 / 反向层数标记。峰值为窗口内单卡已分配显存的最大值。</p>'
            f'{stage_plot(rows) if eight else ""}'
            f'<h3>逐步时延分布</h3>{plot}</div></section>')


def render(folder):
    state = read(folder / 'campaign.json')
    w = state['work']
    eight = w['layers'] == EIGHT['layers'] and w['hidden_size'] == EIGHT['hidden_size']
    confirmed = state.get('confirmation') or {}
    finalist = state.get('finalist')
    gate = state.get('threshold')
    first = load_run(folder, 'base', w)
    repeat = load_run(folder, 'repeat', w)
    history = {h['id']: h for h in state['history']}
    info = first.get('info', first)
    baseline = repeat.get('metrics') or history.get('base', {}).get('metrics') or first.get('metrics') or {}
    rows = [('首次基线', first, False, 'A/A 对照'), ('重复基线', repeat, False, '初筛参照')]
    if 'bridge' in state:
        rows.append(('换卡基线', load_run(folder, 'bridge', w), False, percent(state['bridge']['score'])))
    candidates = {}
    transferred = any(t['proposal'].get('operation') == 'Transfer' for t in state['trials'])
    for index, trial in enumerate(state['trials']):
        key = trial['id']
        entry = history.get(key, {})
        failure = trial.get('failure')
        if failure or entry.get('score') is None:
            row = {}
            msg = {'runtime_error': '运行失败', 'numeric_failure': '校验失败'}.get(failure, '待测')
        else:
            row = load_run(folder, key, w)
            row.setdefault('metrics', entry.get('metrics'))
            msg = percent(entry['score'])
            candidates[key] = row
        row.setdefault('recipe', trial['proposal']['recipe'])
        label = key
        if trial['proposal'].get('operation') == 'Ablation':
            label += ' 对照'
        elif transferred:
            label += ' 迁移' if index == 0 else f' AI {index}'
        rows.append((label, row, True, msg))
    if not finalist and candidates:
        finalist = max(candidates, key=lambda k: history[k]['score'])
    best = candidates.get(finalist, {})
    label = f'{finalist} 对比重复基线' if best else '仅展示基线'
    score = history.get(finalist, {}).get('score')
    aa = state.get('aa', {}).get('score')
    note = (f'初筛种子 {w["seed"]}。重复基线相对首次基线的吞吐变化为 {percent(aa)}，'
            f'本轮晋级门槛为 {percent(gate)}。候选列的变化均以重复基线为参照。')
    if transferred:
        transfer = '4B 入围方案迁移到 8B' if eight else '1.7B 入围方案迁移到 4B'
        note += f' trial1 将 {transfer}，标注 AI 的候选由模型根据本轮实测提出。'
        if 'bridge' in state:
            note += ' 换卡基线用于检查跨租约波动。对照组由控制器预设。'
        prior = history.get('trial1', {}).get('score')
        if prior and score and finalist != 'trial1' and not eight:
            note += f' {finalist} 比迁移方案的初筛吞吐变化为 {percent(score / prior)}，两者未直接交叉复测。'
    screen = panel('screening', label, f'初筛吞吐变化 {percent(score)}',
                   baseline, best.get('metrics') or {}, rows, note, eight)
    tab, review = '', ''
    if confirmed:
        a, b = confirmed['baseline'], confirmed['candidate']
        holdout = []
        for name, label, is_b in [('a1', 'A1 基线', False), ('b1', 'B1 候选', True),
                                  ('b2', 'B2 候选', True), ('a2', 'A2 基线', False)]:
            holdout.append((label, load_run(folder, 'confirm_' + name, w), is_b,
                            finalist if is_b else '基线'))
        ab, ba = confirmed['ab']['score'], confirmed['ba']['score']
        pooled = confirmed['combined']['score']
        seed = holdout[0][1].get('seed', '—')
        note = (f'复测种子 {seed}，正序 A1 → B1 吞吐变化 {percent(ab)}，反序 B2 → A2 吞吐变化 '
                f'{percent(ba)}。每组汇总 {a["step_samples"]} 个稳态步样本，合并窗口后重新取中位数。')
        if eight and state.get('complete') and (folder/'confirm_restart'/'verified.json').exists():
            note += ' 双卡首步梯度参考、完整参数与 AdamW 状态校验、检查点恢复均通过。'
        review = panel('confirmation', f'{finalist} 对比基线', f'交叉复测吞吐变化 {percent(pooled)}',
                       a, b, holdout, note, eight)
        tab = '<label for="review">交叉复测 · ABBA</label>'
    decision = '初筛完成 · 待复测' if state.get('screen_only') else '实验进行中'
    if state.get('complete'):
        decision = ('保留基线' if state['accepted'] == 'base' else f'{state["accepted"]} 晋级')
    selected = 'checked' if confirmed else 'disabled'
    other = '' if confirmed else 'checked'
    tabs = (f'<input type="radio" id="review" name="stage" aria-controls="confirmation" {selected}>'
            f'<input type="radio" id="search" name="stage" aria-controls="screening" {other}>'
            f'<nav>{tab}<label for="search">候选初筛</label></nav>')
    rule = (f'初筛和交叉复测的双卡吞吐增幅均须超过 {percent(gate)}，正序与反序两次均须更快，'
            '复测 P95 步时升幅最多 5%。')
    shape = (f'{w["layers"]} 层 · 隐藏维度 {w["hidden_size"]} · {w["heads"]} 个查询头 / '
             f'{w["kv_heads"]} 个 KV 头 · {w.get("attention", "—")} · BF16 计算 / FP32 规约')
    model = "Qwen3-8B" if eight else "Qwen3-4B" if w["layers"] == 36 else "Qwen3-1.7B"
    device = safe(info.get('device', 'Ascend950DT_9582'))
    head = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{model} 双卡训练效率</title><style>{STYLE}</style></head><body><main>
<header><div class="line"><span class="brand">FSDPTurbo &nbsp; / &nbsp; OpenRSI</span>
<span class="decision">{safe(decision)}</span></div><h1>{model} 双卡训练效率</h1>
<p>2 × {device} &nbsp; · &nbsp; 每卡 {safe(w["batch"])} × {safe(w["seq"])} &nbsp; · &nbsp;
每步共 {number(baseline.get('global_tokens'), 0)} token</p></header>"""
    footer = f"""<aside><h3>如何判断收益</h3><p>{safe(rule)}固定工作量下，MFU 和吞吐与稳态步时成反比，只按吞吐比计分。
门槛来自两次基线的波动，短时复测不能代表长期收益。</p>
<h3>负载和统计口径</h3><p>{safe(shape)}。随机初始化，使用合成 token，结果只衡量训练效率。</p>
<p>每窗口 {safe(w["steps"])} 步，剔除前 {safe(w["warmup"])} 步预热。稳态步时取各窗口平均步时的中位数，
P50 和 P95 按每步两卡较慢值的最近秩计算。计时包含前后向、通信、裁剪与优化器更新，不含初始化、审计和检查点。</p>
<p>每 token 按 {number(baseline.get('flops_per_token'), 0)} FLOP 估算，涵盖线性投影、输出头与因果注意力的前后向。
MFU 以双卡总吞吐乘每 token 工作量，除以双卡 BF16 Cube 峰值 2 × 432 TFLOPS。每卡 32 个 Cube 核。</p>
</aside></main></body></html>"""
    return head + tabs + review + screen + footer


STYLE = """
*{box-sizing:border-box}body{margin:0;color:#162b3c;background:#f5f7f8;font:15px/1.6 system-ui,'PingFang SC','Microsoft YaHei',sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1170px;margin:auto;padding:30px 28px}header{background:#102d3d;color:#fff;
padding:26px 32px;border-radius:18px}.line,article div{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.brand{color:#95e4d8;font-weight:650;letter-spacing:1px}.decision{background:#ffffff15;border:1px solid #ffffff38;
padding:4px 16px;border-radius:24px;font-weight:650}h1{font-size:clamp(24px,4vw,36px);font-weight:650;margin:14px 0 0}
header p{margin:3px 0;color:#d6e5ed}nav{display:flex;gap:26px;border-bottom:1px solid #cdd8dc;margin:17px 0 24px}
nav label{cursor:pointer;padding:10px 2px;font-size:16px;font-weight:600;color:#627485;border-bottom:3px solid transparent}
summary{cursor:pointer;font-size:14px;font-weight:620;color:#007469;padding:8px 0}
input[name=stage]{position:absolute;opacity:0;width:1px;height:1px}
#review:focus-visible~nav [for=review],#search:focus-visible~nav [for=search]{outline:2px solid #007469;outline-offset:2px}
#review:checked~nav [for=review],#search:checked~nav [for=search]{color:#007469;border-color:currentColor}
#review:checked~#screening,#search:checked~#confirmation{display:none}section .line span{font-weight:650;color:#244660}
h2,h3{font-size:20px;font-weight:660;margin:0}h3{font-size:16px;margin:20px 0 5px}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin-top:16px}
article,.panel{background:white;border:1px solid #dce4e8;border-radius:12px;padding:18px 20px}
article span{font-weight:600}article strong{display:block;font-size:clamp(23px,3vw,32px);letter-spacing:-1px;
line-height:1.25;margin:8px 0 12px}small{font-size:14px;letter-spacing:0;margin-left:5px;font-weight:500}
article div,.note,.detail,aside p{font-size:13px;color:#546979}article b{font-weight:620}.gain,.trial{color:#007367}
.neutral,.base{color:#415d80}.detail{font-size:14px;margin:16px 0}.panel{padding:18px 22px}.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}th,td{font-weight:500;text-align:right;padding:11px 8px;
border-bottom:1px solid #e5ebee}th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
tbody th{font-weight:650}thead th{font-size:13px;color:#475e71;background:#f4f7f8}svg{display:block;width:100%;min-width:760px}
text{font-size:13px;fill:#40576a}aside{padding:0 4px}aside p{margin:5px 0;max-width:100ch}.note{margin:8px 0 0}
@media(max-width:940px){.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding:18px}}
@media(max-width:600px){main{padding:12px}article,.panel{padding:12px}header{padding:18px}.metrics{gap:8px}
article div{font-size:12px;gap:2px}small{font-size:12px}h2{font-size:18px}header p,.brand{font-size:13px}}
@media print{main{padding:0}nav{display:none}section{display:block!important;break-before:page}header+input~section:nth-of-type(1){break-before:auto}
.scroll{overflow:visible}table,thead th{font-size:9px}td,th{padding:7px 3px}svg{min-width:0}header{background:white;color:#132e41}header p,.brand{color:#132e41}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    state = read(args.folder/'campaign.json')
    if state.get('complete') and state.get('work') == EIGHT:
        from ascend.perf import replay
        replay(args.folder)
    page = render(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding='utf-8')


if __name__ == '__main__':
    main()
