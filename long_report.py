"""Offline accounting for long_ab. Never infer a missing performance measurement."""
import argparse
import csv
from pathlib import Path
from collections import Counter

from evolve import read,write
from long_ab import ARMS,HOLD,TARGETS,check,manifest

LABELS = dict(A='模型自选',B='原版硬筛选',C='修复版软加分')


def first(rows,threshold):
    return next((r for r in rows if r['ok'] and r['score']>threshold),None)


def best(rows):
    return max((r for r in rows if r['ok']),key=lambda r:r['score'],default=None)


def gain(score):
    return '—' if score is None else f"{(score-1)*100:+.2f}%"


def explain(receipt):
    if receipt['choice'] is None:
        return '提案用尽'
    if not receipt.get('predictions'):
        return '模型排序'
    predictions = receipt['predictions']
    if any(not p['eligible'] for p in predictions):
        return '硬筛选'
    if 'ucb' in predictions[0]:
        index = max(range(len(predictions)),key=lambda i:predictions[i]['ucb'])
        if index!=receipt['choice']:
            return '新颖性加分改变排序'
    if predictions[0]['utility']==predictions[1]['utility']:
        return '同分取首选'
    return '贝叶斯排序'


def analyze(root,s):
    seen = {}
    flat = []
    out = dict(arms={},baselines=s['bases'],screen=s['api'],physical=s['physical'])
    for a,rows in s['arms'].items():
        totals = Counter()
        decisions = Counter()
        for n,r in enumerate(rows,1):
            rec = read(root/(r['receipt']+'.json'))
            check(r['choice']==rec['choice'] and r['program']==rec['program'],'program drift')
            for call in rec['attempts']:
                usage = call['usage']
                # Rejection is a policy outcome. A shared response can be accepted only by C.
                raw={k:call[k] for k in ('origin','messages','reply','usage')}
                check(seen.setdefault(call['origin'],raw)==raw,'inconsistent gateway reuse')
                totals.update(usage)
                totals.update(calls=1,rejected=int('reject' in call))
            check(totals['total_tokens']==r['tokens'],'per-arm token mismatch')
            m = r['metrics'] or {}
            choice = None if r['choice'] is None else r['choice']+1
            note = explain(rec)
            if n>1:
                decisions[note]+=1
            b = best(rows[:n])
            flat.append(dict(arm=a,round=n,block=r['block']+1,receipt=r['receipt'],run=r['run'],
                             parent=r['parent'],mode=r['mode'],choice=choice,reason=note,
                             status=r['feedback'],accepted=r['ok'],error=r.get('failure',{}).get('field'),
                             calls=r['cost']['calls'],prompt_tokens=r['cost']['prompt_tokens'],
                             completion_tokens=r['cost']['completion_tokens'],tokens=r['cost']['total_tokens'],
                             cumulative_tokens=r['tokens'],gain_pct=(r['score']-1)*100 if r['score'] else None,
                             best_pct=(b['score']-1)*100 if b else None,
                             **{k:m.get(k) for k in ('step_ms','p95_ms','tokens_s','mfu_pct','peak_gib')},
                             **{k:(r['program'] or {}).get(k) for k in ('f','b','retain','opt','chunks','sum','rms')}))
        by_threshold = {}
        for t in TARGETS:
            r = first(rows,t)
            by_threshold[str(round((t-1)*100))] = None if not r else dict(
                round=int(r['id'][1:]),tokens=r['tokens'],receipt=r['receipt'],score=r['score'])
        b = best(rows)
        out['arms'][a] = dict(attempted=len(rows),tested=sum(bool(r['run']) for r in rows),
                              valid=sum(r['ok'] for r in rows),failures=dict(Counter(r['feedback'] for r in rows)),
                              cost=dict(totals),first=by_threshold,best=b,decisions=dict(decisions),
                              other=sum(r['choice']==1 for r in rows))
    calls = Counter()
    for item in seen.values():
        calls.update(item['usage'])
        calls.update(calls=1)
    check(dict(calls)==s['api'],'physical API mismatch')
    check(len({r['run'] for r in flat if r['run']})==s['physical'],'physical eval mismatch')
    if 'validation' in s:
        out.update(validation=s['validation'],selected=s['selected'],holdout=s.get('holdout_base'))
        path=root/'first25'/'result.json'
        if path.exists():
            extra=read(path)
            from long_verify25 import select
            check(extra['arms']==select(s)['arms'],'supplementary candidate identity changed')
            out['supplementary']=extra
            more=root/'next25'/'result.json'
            if more.exists():
                from long_followup import select_more
                out['followup']=read(more)
                check(out['followup']['arms']==select_more(root)['arms'],'follow-up selection drift')
    return out,flat


def comparison(x):
    if not x:
        return '未达'
    return f"{x['round']} / {x['tokens']:,}"


def markdown(report):
    arms=report['arms']
    out = ['# Qwen3-8B 昇腾双卡选择策略对照','',
           '## 首次越过同一吞吐目标','',
           '每格依次列出搜索轮次和累计 AI token。判定使用未舍入数据，增幅需严格超过门槛，数值校验通过且 P95 不超过本批原生的 105%。未达标不代入轮数上限。','',
           '| 吞吐提升 | A 模型自选 | B 原版硬筛选 | C 修复版软加分 |',
           '|---|---:|---:|---:|']
    for t in arms['A']['first']:
        out.append('| >'+t+'% | '+' | '.join(comparison(arms[a]['first'][t]) for a in ARMS)+' |')
    out += ['', '## 搜索成本与最佳有效结果','',
            '| 组别 | 轮次 | 实测 | 有效 | API 请求 | 退回 | 输入 | 输出 | 总 token | 最佳轮 | 吞吐增幅 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,c in arms.items():
        t=c['cost']
        b=c['best']
        out.append(f"| {a} | {c['attempted']} | {c['tested']} | {c['valid']} | {t['calls']} | {t['rejected']} | {t['prompt_tokens']:,} | {t['completion_tokens']:,} | {t['total_tokens']:,} | {b['receipt'] if b else '—'} | {gain(b['score'] if b else None)} |")
    p=report['screen']
    out += ['', f"按独立运行向各组计入全部请求。去重后实际调用 {p['calls']} 次，用量 {p['total_tokens']:,} token，实际执行 {report['physical']} 次候选训练。原生校准和独立复测另计，不调用模型。"]
    if 'supplementary' in report:
        extra=report['supplementary']
        out += ['', '## 首次超过 25% 的候选能否复现', '',
                '这项补充复测在第 15 轮后决定。三组各取首次超过 25% 的配置，独立于主复测测定原生和候选，再按相反顺序重复。', '',
                '| 方案 | 初筛增幅 | 正序 | 反序 | 合并 | 通过 25% |',
                '|---|---:|---:|---:|---:|---|']
        for a,rows in extra['arms'].items():
            if not rows:
                continue
            r=rows[0]
            t=extra['validation'][r['receipt']]
            values=' | '.join(gain(t.get(k,{}).get('score')) for k in ('ab','ba','combined'))
            out += [f"| {r['receipt']} | {gain(r['score'])} | {values} | {'通过' if t['passed25'] else '未通过'} |"]
        if 'followup' in report:
            more=report['followup']
            out += ['', 'C10 未确认后，另开一批按时间顺序检查接下来两项初筛增益超过 25% 的配置。第 12 和 13 轮初筛未过线。每个配置只做一组正反复测，不重试 C10。此项属于事后分析，使用新的原生参照。','',
                    '| 方案 | 搜索累计 token | 正序 | 反序 | 合并 | 通过 25% |',
                    '|---|---:|---:|---:|---:|---|']
            for name,t in more['validation'].items():
                values=' | '.join(gain(t.get(k,{}).get('score')) for k in ('ab','ba','combined'))
                count=more['arms'][name][0]['tokens']
                out += [f"| {name} | {count:,} | {values} | {'通过' if t['passed25'] else '未通过'} |"]
            out += ['', '以上累计 token 只包括截至该轮的搜索开销。复测在搜索结束后进行，没有给模型额外的失败反馈。该轮成本是从已完成轨迹回溯的结果，不能预测重新运行时的停止轮次。']
    if report.get('holdout'):
        out += ['', '## 换种子复测','',
                '各组初筛最快有效配置及首次超过 20% 的配置入围。相同配置去重，原生首尾各跑一次，候选按正序、反序各测一次。正反两次均须加速，合并 P95 受同一约束。','',
                '| 方案 | 入围依据 | 正序 | 反序 | 合并 | 吞吐 token/s | MFU | 步时 ms | P95 ms | 通过门槛 |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
        def metric(m):
            return f"{m['tokens_s']:,.1f} | {m['mfu_pct']:.2f}% | {m['step_ms']:.2f} | {m['p95_ms']:.2f}"
        out += [f"| 原生 | 参照 | — | — | — | {metric(report['holdout'])} | — |"]
        for name,t in report['validation'].items():
            why = '、'.join('最佳' if k=='best' else '首超 20%' for k,v in report['selected'][name[0]].items() if v==name)
            if 'candidate' not in t:
                out += [f'| {name} | {why} | — | — | — | — | — | — | — | 校验失败 |']
                continue
            gate = '>25%' if t['passed25'] else '>20%' if t['passed'] else '未通过 20%'
            out += [f"| {name} | {why} | {gain(t['ab']['score'])} | {gain(t['ba']['score'])} | {gain(t['combined']['score'])} | {metric(t['candidate'])} | {gate} |"]
        out += ['', '表中通过门槛同时要求初筛和复测超过对应阈值。只对入围者复测，未复测轮次的收益保留为初筛观察。']
    out += ['', '## 原生校准','',
            '| 轮次区间 | 吞吐 token/s | MFU | 步时 ms | P95 ms | 重复测量噪声 |',
            '|---|---:|---:|---:|---:|---:|']
    for i,b in enumerate(report['baselines']):
        m=b['metrics']
        out += [f"| {5*i+1}–{5*i+5} | {m['tokens_s']:,.1f} | {m['mfu_pct']:.2f}% | {m['step_ms']:.2f} | {m['p95_ms']:.2f} | {100*b['noise']['sigma_pair']:.2f}% |"]
    out += ['', '## 选择规则与限制','',
            '- A 取模型首选。B 和 C 使用同一套父代、提示和贝叶斯模型。B 在探索阶段排除旧机制族，C 允许同一机制族的不同配置竞争，新机制的加分不超过 0.0025 个对数吞吐比单位，也不超过本批校准噪声的四分之一。原生起步时三者均选第一项。',
            '- 每轮由 dashscope/deepseek-v4.1-flash 返回两个有序配置。三组温度 0.3，均请求关闭思考。各组只看原生和本组反馈，同轮消息完全一致时共享回复，行为完全相同的方案共用一次实测。重复提案、越界及数值失败均保留成本。',
            '- 固定 Qwen3-8B 形状、合成 token、每步 4096 token。每次先恢复权重再新建优化器，检查第 6、36 步的参数及 AdamW 矩摘要。计时采用三个窗口各 8 个稳态步。每 5 轮重测两次原生，收益相对于各自所在的批次。',
            '- 一组三条各 20 轮的轨迹，搜索种子 7123，复测种子 8123。各轮依赖前序反馈，不能当成 20 次独立重复。小差别可能受机器波动、模型采样与入围选择影响。',
            '', '[交互曲线](index.html) · [逐轮 CSV](rounds.csv) · [统计结果](summary.json) · [预设协议](cold-ab.json)']
    return '\n'.join(out)+'\n'


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--stage',type=int,default=HOLD)
    args=cli.parse_args()
    root=args.root
    check(read(root/'cold-ab.json')==manifest(),'unexpected trial contract')
    state=read(root/f'stage{args.stage}.json')
    report,rows=analyze(root,state)
    write(root/'summary.json',report)
    with (root/'rounds.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (root/'report.md').write_text(markdown(report),encoding='utf-8')


if __name__=='__main__':
    main()
