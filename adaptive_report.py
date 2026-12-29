"""Replay API choice, source pins and numerical evidence before paired accounting."""
import argparse
from collections import Counter
import contextlib
import csv
import io
import json
from pathlib import Path
from statistics import mean,median

import adaptive_ab as exp
from evolve import read, write
from cold_ab import check


def hit(study, arm, target):
    key='first'+str(target)
    receipt=study.get('selected',{}).get(arm,{}).get(key)
    if receipt is None:
        return None
    test=study['validation'][receipt]
    row=next(r for r in study['arms'][arm] if r['receipt']==receipt)
    return dict(round=int(receipt[1:]),tokens=row['tokens'],score=row['score'],
                confirmed=test['passed25' if target==25 else 'passed'],
                validation=test.get('combined',{}).get('score'))


def summarize(root,study):
    pair=study['pair']
    folder=root/f'p{pair}'
    data,rounds={},[]
    physical={}
    for arm,rows in study['arms'].items():
        modes=Counter()
        previous=0
        elapsed=0.
        longest=streak=passed=0
        for n,row in enumerate(rows,1):
            modes[row['mode']]+=1
            streak=streak+1 if row['mode']=='escape' else 0
            longest=max(longest,streak)
            if row['program'] is not None:
                log=read(folder/(row['receipt']+'.json'))
                candidate=json.loads(log['attempts'][-1]['reply'],object_pairs_hook=exp.evo8.strict_pairs)
                check(candidate[row['choice']]['program']==row['program'],'choice not authored by API')
                physical[row['run']]=row['seconds']
            elapsed+=row['seconds'] or 0
            if row['ok']:
                previous=max(previous,row['score'])
                passed+=1
            trial=study.get('validation',{}).get(row['receipt'],{})
            rounds.append(dict(pair=pair,arm=arm,n=n,mode=row['mode'],parent=row['parent'],
                run=row['run'],receipt=row['receipt'],choice=row['choice'],early=row['early'],
                feedback=row['feedback'],ok=row['ok'],calls=row['cost']['calls'],
                prompt=row['cost']['prompt_tokens'],completion=row['cost']['completion_tokens'],
                tokens=row['tokens'],seconds=row['seconds'],cumulative_s=round(elapsed,4),
                screen=row['score'],best=previous or None,
                holdout=trial.get('combined',{}).get('score'),confirmed20=trial.get('passed'),
                confirmed25=trial.get('passed25'),**{k:(row['metrics'] or {}).get(k)
                    for k in ('tokens_s','mfu_pct','step_ms','p95_ms')}))
        selected=study.get('selected',{}).get(arm,{}).get('best')
        test=study.get('validation',{}).get(selected,{})
        data[arm]=dict(rounds=len(rows),modes=dict(modes),longest_escape=longest,
             numeric_failure=sum(r['feedback']=='numeric_failure' for r in rows),
             early=sum(r['early'] for r in rows),tested=sum(r['run'] is not None for r in rows),
             eligible=passed,requests=sum(r['cost']['calls'] for r in rows),
             prompt=sum(r['cost']['prompt_tokens'] for r in rows),tokens=rows[-1]['tokens'],
             seconds=round(elapsed,4),missing_clocks=sum(r['seconds'] is None and r['run'] is not None for r in rows),
             first20=hit(study,arm,20),first25=hit(study,arm,25),best=selected,
             screen=previous or None,validation=test)
    check(len(physical)==study['physical'],'physical count mismatch')
    shared=sum(a['run'] is not None and a['run']==b['run'] for a,b in
               zip(study['arms']['D'],study['arms']['E'],strict=True))
    return dict(pair=pair,arms=data,api=study['api'],physical=study['physical'],
                shared=shared,physical_seconds=sum(t or 0 for t in physical.values()),
                native=study.get('holdout_base')),rounds


def aggregate(pairs):
    result={}
    for arm in 'DE':
        arms=[p['arms'][arm] for p in pairs]
        row={k:sum(a[k] for a in arms) for k in ('rounds','tokens','prompt','requests','eligible',
                              'seconds','tested','early','numeric_failure','missing_clocks')}
        row.update(escape=sum(a['modes'].get('escape',0) for a in arms),
                   longest=max(a['longest_escape'] for a in arms))
        for t in ('first20','first25'):
            passed=[a[t] for a in arms if a[t] and a[t]['confirmed']]
            row[t]=dict(count=len(passed),median_round=median(r['round'] for r in passed) if passed else None,
                        median_tokens=median(r['tokens'] for r in passed) if passed else None)
        result[arm]=row
    diffs=[]
    for p in pairs:
        a,b=[p['arms'][arm]['validation'].get('candidate') for arm in 'DE']
        if a and b:
            diffs.append(b['tokens_s']/a['tokens_s']-1)
    return dict(arms=result,paired_throughput_changes=diffs,
          api={k:sum(p['api'][k] for p in pairs) for k in ('calls',*exp.ab.FIELDS)},
          physical=sum(p['physical'] for p in pairs),shared=sum(p['shared'] for p in pairs))


def report(pairs,totals,complete):
    header='独立复测' if complete else '初筛进度，未全部复测'
    lines=[f'# 昇腾双卡自适应探索 · {header}','','D 为原版搜索调度，E 在每次连续探索两轮后回到局部优化。'
        '训练配置均来自 API，逐项去重、前三步早停、父代选择及数值门槛保持一致。','',
        '| 组别 | 轮次 | 最长连续探索 | 探索轮数 | 上卡 | 合格 | 早停 | 请求 | 输入 token | 总 token | 任务秒 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in totals['arms'].items():
        lines.append(f"| {arm} | {r['rounds']} | {r['longest']} | {r['escape']} | {r['tested']} | {r['eligible']} | {r['early']} | {r['requests']} | {r['prompt']:,} | {r['tokens']:,} | {r['seconds']:.1f} |")
    d,e=totals['arms'].values()
    lines+=['',f"E 相对 D 总 token 变化 {e['tokens']/d['tokens']-1:+.2%}。"
        f"同轮同请求仅调用一次，实际网关共 {totals['api']['calls']} 次，{totals['api']['total_tokens']:,} 个 token。"
        f"同一对内共享 {totals['shared']} 次测量，共执行 {totals['physical']} 个候选任务。"
        '各组按独立成本核算，时间含投递和恢复，不含校准、提案、排队及复测。']
    if d['missing_clocks']+e['missing_clocks']:
        lines+=['有候选缺少计时。表中时间只含已记录部分。']
    lines+=['','## 各对结果','',
       '| 对 / 组 | 合格 / 轮次 | AI token | 第一次初筛超 20% | 第一次初筛超 25% | 最佳 | 初筛增幅 | 复测增幅 | token/s | MFU | 步时 ms | P95 ms |',
       '|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|']
    def cost(r):
        if not r:
            return '—'
        return f"{r['round']} 轮 / {r['tokens']:,}" + (' ✓' if r['confirmed'] else ' ×')
    for p in pairs:
        native=p['native']
        if native:
            lines.append(f"| {p['pair']} 原生 | — | — | — | — | — | — | — | {native['tokens_s']:.1f} | {native['mfu_pct']:.2f}% | {native['step_ms']:.2f} | {native['p95_ms']:.2f} |")
        for arm,r in p['arms'].items():
            v=r['validation']
            prefix=f"| {p['pair']} {arm} | {r['eligible']} / {r['rounds']} | {r['tokens']:,} | {cost(r['first20'])} | {cost(r['first25'])} | {r['best'] or '—'} |"
            prefix+=f" {r['screen']-1:+.3%} |" if r['screen'] else " — |"
            m=v.get('candidate')
            lines.append(prefix+(f" {v['combined']['score']-1:+.3%} | {m['tokens_s']:.1f} | {m['mfu_pct']:.2f}% | {m['step_ms']:.2f} | {m['p95_ms']:.2f} |" if m else " — | — | — | — | — |"))
    lines+=['','✓ 表示首次初筛越线的方案在独立复测中也通过。× 表示该方案未通过。'
        '未复测或没有越线时显示 —。复测要求合并增幅严格超过门槛，正反序均快于原生且 P95 不超过原生的 105%。'
        '每组复测首次超过 20%、首次超过 25% 和初筛最佳三类候选，相同配置共享一次正反序测量。']
    if complete:
        for t in (20,25):
            x,y=[r['first'+str(t)]['count'] for r in (d,e)]
            lines+=['',f'首次初筛越过 {t}% 且复测确认的对数为 D {x}/{len(pairs)}，E {y}/{len(pairs)}。']
        diffs=totals['paired_throughput_changes']
        if diffs:
            lines+=['',f'按每对初筛第一名在同一复测批次的吞吐计算，E 相对 D 的变化中位数为 {median(diffs):+.3%}，均值为 {mean(diffs):+.3%}，共 {len(diffs)} 对。']
    lines+=['','每对独立调用模型并重建历史。使用相同的固定训练种子 7123 和复测种子 8123，'
        '相同提示可能产生相同的回复。每个任务都是合成 token 短程基准，不代表真实语料的长期训练或集群表现。'
        '阶段变更同时影响发给模型的模式提示和候选探索系数。','',
        '[逐轮数据](rounds.csv) · [结构化结果](summary.json) · [实验设计](../../ascend/ADAPTIVE.md)']
    return '\n'.join(lines)+'\n'


def run(root,last):
    check(read(root/'cold-ab.json')==exp.manifest(),'source mismatch')
    pairs,rows=[],[]
    idx,stage=divmod(last,exp.PER_PAIR)
    for k in range(idx+1):
        with contextlib.redirect_stdout(io.StringIO()):
            study=exp.pair(root,k+1,stage if idx==k else exp.PER_PAIR-1)
        record,data=summarize(root,study)
        pairs.append(record)
        rows.extend(data)
    complete=stage==exp.PER_PAIR-1
    totals=aggregate(pairs)
    write(root/'summary.json',dict(stage=last,pairs=pairs,totals=totals,complete_pairs=(last+1)//exp.PER_PAIR))
    with (root/'rounds.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (root/'report.md').write_text(report(pairs,totals,complete),encoding='utf-8')
    print('REPLAY PASS',last,'pairs with holdout',(last+1)//exp.PER_PAIR,totals['api'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--stage',type=int,choices=range(exp.HOLD+1),default=exp.HOLD)
    args=cli.parse_args()
    run(args.root,args.stage)
