"""Generate a cost and validation report only after replaying a paired screen."""
from collections import Counter
import contextlib
import csv
import io
import argparse
from pathlib import Path

from evolve import read, write
import fast_ab as exp
from infra8.model import family

LABELS={'C':'C 整份退回','D':'D 逐项去重'}


def timings(root, names):
    return sum(read(root/name/'clock.json')['seconds'] for name in names)


def summarize(root, study):
    rounds=[]
    arms={}
    for arm,history in study['arms'].items():
        calls=[]
        best=None
        cost=0.
        for entry in history:
            name=entry['receipt']
            receipt=read(root/(name+'.json'))
            calls.extend(receipt['attempts'])
            test=study.get('validation',{}).get(name,{})
            cost+=entry['seconds'] or 0
            if entry['ok']:
                best=max(best or 0, entry['score'])
            m=entry['metrics'] or {}
            rounds.append(dict(arm=arm,round=int(entry['id'][1:]),receipt=name,physical_run=entry['run'],
                  parent=entry['parent'],mode=entry['mode'],choice_index=entry['choice'],
                  dropped=len(entry['discarded']),feedback=entry['feedback'],early=entry['early'],
                  calls=entry['cost']['calls'],tokens=entry['cost']['total_tokens'],
                  cumulative_tokens=entry['tokens'],seconds=entry['seconds'],cumulative_seconds=round(cost,4),
                  step_ms=m.get('step_ms'),p95_ms=m.get('p95_ms'),tokens_s=m.get('tokens_s'),mfu_pct=m.get('mfu_pct'),
                  score=entry['score'],acceptable=entry['ok'],best=best,
                  holdout_score=test.get('combined',{}).get('score'),
                  confirmed20=test.get('passed'),confirmed25=test.get('passed25')))
        rejected=[a for a in calls if 'reject' in a]
        measured=[r for r in history if r['program'] is not None]
        valid=[r for r in history if r['ok']]
        new=[r for r in history if r['discarded']]
        arms[arm]=dict(rounds=len(history),measured=len(measured),eligible=len(valid),
              families=len({family(r['program']) for r in measured}),tokens=history[-1]['tokens'],
              tokens_per_valid=history[-1]['tokens']/len(valid) if valid else None,
              calls=len(calls),rejected=len(rejected),rejected_tokens=sum(a['usage']['total_tokens'] for a in rejected),
              verdicts=dict(Counter(r['feedback'] for r in history)),
              recovered=[r['receipt'] for r in new],recovered_ok=[r['receipt'] for r in new if r['ok']],
              early=[r['receipt'] for r in history if r['early']],seconds=round(cost,4),
              failed_seconds=sum(r['seconds'] or 0 for r in measured if not r['ok']),
              missing_clock=[r['run'] for r in measured if r['seconds'] is None])
    paired=[]
    same=[]
    for c,d in zip(study['arms']['C'],study['arms']['D'],strict=True):
        if c['run'] and c['run']==d['run']:
            same.append(c['run'])
        if d['early'] and c['program']==d['program']:
            paired.append(dict(control=c['receipt'],early=d['receipt'],full_result=c['feedback'],
                control_s=c['seconds'],early_s=d['seconds'],reason=read(root/d['run']/'verdict.json')['reason']))
    runs={r['physical_run']:r['seconds'] for r in rounds if r['physical_run']}
    exp.check(len(runs)==study['physical'],'physical job count')
    base=[f's{i}n{j}' for i in range(len(study['bases'])) for j in (1,2)]
    groups={v['group'] for v in study.get('validation',{}).values()}
    hold=['hn1','hn2']+[f'h{i}r{j}' for i in groups for j in (0,1)] if groups else []
    return dict(arms=arms,api=study['api'],physical=study['physical'],paired=paired,shared=same,
        screening_s=sum(v or 0 for v in runs.values()),baseline_s=timings(root,base),
        holdout_s=timings(root,[n for n in hold if (root/n/'clock.json').exists()]),
        selected=study.get('selected'),validation=study.get('validation')),rounds


def render(study,report):
    arms=report['arms']
    api=report['api']
    base=study.get('holdout_base')
    lines=['# Qwen3-8B 双卡冷启动对照','',
           '## 搜索成本','',
           '| 组别 | 发起轮数 | 上卡 | 数值与 P95 合格 | 请求 / 退回 | AI token | 每个合格候选 token | 候选任务秒 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in arms.items():
        average=f"{r['tokens_per_valid']:,.1f}" if r['eligible'] else '—'
        lines.append(f"| {LABELS[arm]} | {r['rounds']} | {r['measured']} | {r['eligible']} | {r['calls']} / {r['rejected']} | {r['tokens']:,} | {average} | {r['seconds']:.1f} |")
    c,d=arms['C'],arms['D']
    lines.extend(['',f"按各自独立运行计费，D 相对 C 的 token 变化为 {d['tokens']/c['tokens']-1:+.2%}。"
        f"两组相同请求只发送一次，网关实际返回 {api['calls']} 次，共 {api['total_tokens']:,} token。"
        f"逐项去重保住 {len(d['recovered'])} 轮，其中 {len(d['recovered_ok'])} 轮通过初筛约束。",
        '',f"同一轮共享了 {len(report['shared'])} 次完整测量，实际执行 {report['physical']} 个候选任务。"
        f"去重后候选共 {report['screening_s']:.1f} 秒，原生校准 {report['baseline_s']:.1f} 秒，独立复测含原生 {report['holdout_s']:.1f} 秒。"
        '任务时间从投递到双卡工作进程至收到完成标记，含审计和恢复初始权重，首个任务含启动。排队、模型提案和任务间等待另计。共享测量对两组各记一次，不能相加当作实际资源消耗。'])
    if any(r['missing_clock'] for r in arms.values()):
        lines.append('发生缺失计时的任务，表中时长为已完成计时部分。')
    lines.extend(['','## 第 3 步早停','',f"D 提前终止 {len(d['early'])} 个数值失败候选，均未打分。"])
    pairs=report['paired']
    if pairs:
        lines.extend(['','| 旧版 / 新版 | 旧版完整结论 | 完整耗时 s | 早停耗时 s | 早停原因 |',
                      '|---|---|---:|---:|---|'])
        for r in pairs:
            lines.append(f"| {r['control']} / {r['early']} | {r['full_result']} | {r['control_s'] or 0:.1f} | {r['early_s']:.1f} | {r['reason']} |")
        matched=[r for r in pairs if r['full_result']=='numeric_failure' and r['control_s']]
        if matched:
            a=sum(r['control_s'] for r in matched)
            b=sum(r['early_s'] for r in matched)
            lines.extend(['',f"同一方案两种方式均判失败的 {len(matched)} 对合计缩短 {a-b:.1f} 秒（{1-b/a:.2%}）。"
                '先早停后完整测量，样本有限。此比例只适用于上述失败任务。'])
    if base:
        lines.extend(['','## 换种子独立复测','',
             '| 组别 / 用途 | 轮次 | 累计 AI token | 初筛增幅 | 复测增幅 | 正序 / 反序 | token/s | MFU | 步时 ms | P95 ms | >20% / >25% |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
             f"| 原生 | — | — | — | — | — | {base['tokens_s']:,.1f} | {base['mfu_pct']:.2f}% | {base['step_ms']:.2f} | {base['p95_ms']:.2f} | — |"])
        for arm,selected in study['selected'].items():
            for key,label in [('first20','首次超 20%'),('first25','首次超 25%'),('best','初筛最佳')]:
                name=selected[key]
                if not name:
                    lines.append(f"| {arm} {label} | 未达 | — | — | — | — | — | — | — | — | — |")
                    continue
                row=next(r for r in study['arms'][arm] if r['receipt']==name)
                t=study['validation'][name]
                if 'error' in t:
                    lines.append(f"| {arm} {label} | {name} | {row['tokens']:,} | {row['score']-1:+.3%} | 未通过 | — | — | — | — | — | 否 / 否 |")
                    continue
                m=t['candidate']
                flags=' / '.join('是' if t[k] else '否' for k in ('passed','passed25'))
                lines.append(f"| {arm} {label} | {name} | {row['tokens']:,} | {row['score']-1:+.3%} | {t['combined']['score']-1:+.3%} | {t['ab']['score']-1:+.2%} / {t['ba']['score']-1:+.2%} | {m['tokens_s']:,.1f} | {m['mfu_pct']:.2f}% | {m['step_ms']:.2f} | {m['p95_ms']:.2f} | {flags} |")
        lines.extend(['','首次越线按初筛选择。验收要求初筛和复测合并增幅均严格大于门槛，两个方向都快于原生，P95 不超过原生的 105%，数值和全状态校验通过。未复测的轮次不能推断达标。相同方案共用一对复测。'])
    lines.extend(['','## 适用范围','',
         '各一条冷启动轨迹。固定 Qwen3-8B 形状、随机初始化、合成数据、BF16 和每步 4,096 token。模型为 dashscope/deepseek-v4.1-flash，训练配置取自原始 API 回复。两个版本使用同样的父代、贝叶斯排序和软性新颖性奖励。所有有分数的任务均经过 6 步审计、3 个计时窗和第 36 步全状态检查。结果仅代表本次短程实验。',
         '', '[逐轮明细](rounds.csv) · [结构化结果](summary.json) · [实验协议](cold-ab.json)'])
    return '\n'.join(lines)+'\n'


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--stage',type=int,choices=range(exp.HOLD+1),default=exp.HOLD)
    args=cli.parse_args()
    root=args.root
    with contextlib.redirect_stdout(io.StringIO()):
        study=exp.run(root,args.stage,None)
    report,rows=summarize(root,study)
    write(root/'summary.json',report)
    with (root/'rounds.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (root/'report.md').write_text(render(study,report),encoding='utf-8')
    print(root/'report.md')


if __name__=='__main__':
    main()
