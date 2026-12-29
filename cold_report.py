"""Export per-call accounting, censored first passages and paired contrasts for cold_ab."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from cold_ab import PILOT, STRESS, FIELDS, hit, check
from evolve import read, write


def first(rows, base, target):
    """No imputation. A miss carries its actual observed spend, never a success time."""
    for r in rows:
        if hit(r,target,base):
            return r
    return None


def contrast(pairs):
    """Differences use only pairs that both crossed the same target."""
    matched = [p for p in pairs if all(p[a]['passed'] for a in 'AB')]
    totals = {a:dict(successes=sum(p[a]['passed'] for p in pairs),
                     **{k:sum(p[a][k] for p in pairs) for k in ('rounds','calls',*FIELDS)})
              for a in 'AB'}
    out = dict(matched=len(matched),observed=totals)
    if matched:
        matched_means = {a:{k:mean(p[a][k] for p in matched) for k in ('rounds','calls',*FIELDS)}
                         for a in 'AB'}
        out.update(matched_means=matched_means,
                   savings_pct={k:100*(1-matched_means['B'][k]/matched_means['A'][k])
                                for k in ('rounds','total_tokens')})
    return out


def analyze(study, protocol=PILOT):
    base = study['base']
    targets = [*protocol['secondary'], protocol['primary']]
    summary = {}
    for gate in ['screen','confirmed']:
        for target in (targets if gate=='screen' else [protocol['primary']]):
            pairs = []
            for pair in study['pairs']:
                rec = {}
                for arm in 'AB':
                    rows = pair[arm]
                    r = first(rows,base,target)
                    passed = bool(r and (gate=='screen' or study['holdout'][r['run']]['passed']))
                    rec[arm] = dict(passed=passed, run=(r or rows[-1])['run'],
                                    **(r or rows[-1])['cost'])
                pairs.append(rec)
            summary[gate+str(round((target-1)*100))] = dict(pairs=pairs,**contrast(pairs))
    return summary


def details(root,study,protocol=PILOT):
    records,physical = [],{}
    for n,pair in enumerate(study['pairs'],1):
        for arm,rows in pair.items():
            for r in rows:
                name = r['run']
                receipt = read(root/(name+'.json'))
                calls = receipt['attempts']
                one = {k:sum(a['usage'][k] for a in calls) for k in FIELDS}
                physical[name] = dict(calls=len(calls),**one)
                m = r['metrics'] or {}
                test = study['holdout'].get(name)
                program = r['program']
                reason = '模型首选'
                if arm=='B' and r['choice']:
                    reason = '贝叶斯排序' if receipt['predictions'][0]['eligible'] else '机制族筛选'
                rec = dict(pair=n,arm=arm,round=r['cost']['rounds'],run=name,
                           mode=receipt['mode'] if arm=='B' else 'direct',parent=r['parent'],
                           picked=r['choice']+1,reason=reason,calls=len(calls),**one,
                           cumulative_tokens=r['cost']['total_tokens'],feedback=r['feedback'],
                           error=r.get('failure',{}).get('field'),gain_pct=None if r['score'] is None else 100*(r['score']-1),
                           **{k:m.get(k) for k in ('step_ms','p95_ms','tokens_s','mfu_pct','peak_gib')},
                           screen_hit=hit(r,protocol['primary'],study['base']),
                           verified=test['passed'] if test else None,
                           holdout_gain_pct=100*(test['combined']['score']-1) if test and 'combined' in test else None,
                           **program)
                records.append(rec)
    check(len(physical)==study['actual']['rounds'],'physical round count mismatch')
    for k in ('calls',*FIELDS):
        check(sum(p[k] for p in physical.values())==study['actual'][k],'usage mismatch')
    return records


def selection_audit(root,study):
    """Post hoc only. Cross-check excluded proposals against the other arm of the same pair."""
    out = []
    for pair_no,pair in enumerate(study['pairs'],1):
        for row in pair['B'][1:]:
            receipt = read(root/(row['run']+'.json'))
            proposals = json.loads(receipt['attempts'][-1]['reply'])
            other = 1-row['choice']
            program = proposals[other]['program']
            estimates = receipt['predictions']
            reason = '机制族筛选' if not estimates[other]['eligible'] else '贝叶斯排序'
            if all(e['eligible'] for e in estimates) and estimates[0]['utility']==estimates[1]['utility']:
                reason = '同分取首选'
            matches = [dict(run=r['run'],score=r['score']) for r in pair['A'][1:] if r['program']==program]
            out.append(dict(pair=pair_no,run=row['run'],pick=row['choice']+1,
                            parent=row['parent'],rule=reason,excluded_program=program,
                            estimates=estimates, matches=matches))
    return out


def md(study,summary,records,protocol=PILOT,audit=None):
    base = study['base']
    actual = study['actual']
    goal = str(round((protocol['primary']-1)*100))
    final = summary['confirmed'+goal]
    stress = protocol['version']==2
    lines = [
        '# Qwen3-8B 冷启动选择策略对照 · '+('探索性补充实验' if stress else '主实验'),
        '',
        '## 同一目标需要多少轮和多少 token',
        '',
        'A 由模型自行排序，B 使用 OpenMLE-Evo 父代、搜索阶段、机制族筛选和贝叶斯排序。'
        f'主目标为相对原生吞吐提升严格超过 {goal}%，正确性通过，P95 步时不超过原生的 105%。',
        '',
        '| 配对 | A 初筛 | B 初筛 | A 复测 | B 复测 | B 相对 A 的轮次差 | B 相对 A 的 token 差 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    def cell(v):
        label = '达标' if v['passed'] else '未达'
        return f"{label} · {v['rounds']} 轮 / {v['total_tokens']:,}"
    for i,(s,h) in enumerate(zip(summary['screen'+goal]['pairs'],final['pairs']),1):
        def diff(k):
            if h['A']['passed'] and h['B']['passed']:
                return f"{h['B'][k]-h['A'][k]:+,}"
            return '—'
        def status(a):
            return ('通过' if h[a]['passed'] else '未通过') if s[a]['passed'] else '未入围'
        lines += [f"| {i} | {cell(s['A'])} | {cell(s['B'])} | {status('A')} | {status('B')} | {diff('rounds')} | {diff('total_tokens')} |"]
    lines += [
        '', '每格为实际消耗。未达标时，达标所需轮次与 token 未知。两边都复测达标时才报告成对差值，负值代表 B 较省。',
        '', '## 不同提升门槛下的表现', '',
        '| 门槛 | A 达标 | B 达标 | 可比对数 | A 平均轮次 / token | B 平均轮次 / token | B 节省轮次 | B 节省 token |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for k,s in summary.items():
        label = '复测 >'+goal+'%' if k.startswith('confirmed') else '初筛 >'+k[6:]+'%'
        means = s.get('matched_means',{})
        def avg(a):
            return f"{means[a]['rounds']:.2f} / {means[a]['total_tokens']:,.1f}" if means else '—'
        def pct(field):
            return f"{s['savings_pct'][field]:+.2f}%" if means else '—'
        counts = [s['observed'][a]['successes'] for a in 'AB']
        lines += [f"| {label} | {counts[0]}/3 | {counts[1]}/3 | {s['matched']} | {avg('A')} | {avg('B')} | {pct('rounds')} | {pct('total_tokens')} |"]
    lines += [
        '', '平均值与节省率只用双双达标的配对，节省率按 1 − B 均值 / A 均值计算。次要门槛只看初筛，不另做复测。小样本和按成功筛选都会影响解读。',
        '', '## 搜索开销', '',
        '| 独立运行口径 | 实测轮次 | 请求 | 输入 token | 输出 token | 合计 token | 数值失败 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for arm in 'AB':
        o = final['observed'][arm]
        failures = sum(r['feedback']!='passed' for r in records if r['arm']==arm)
        lines += [f"| {arm} | {o['rounds']} | {o['calls']} | {o['prompt_tokens']:,} | {o['completion_tokens']:,} | {o['total_tokens']:,} | {failures} |"]
    lines += [
        '',f"实际去重后共 {actual['rounds']} 个搜索候选、{actual['calls']} 次 API 请求，输入 {actual['prompt_tokens']:,}、输出 {actual['completion_tokens']:,}，共 {actual['total_tokens']:,} token。"
        f"三对的首轮各共享一次，各组独立成本均计入首轮。API 连通性测试另用 {10 if stress else 46} token。原生校准和复测不调用 AI。",
        '', '## 实机表现', '',
        f"搜索基线为 {base['tokens_s']:,.1f} token/s，MFU {base['mfu_pct']:.2f}%，步时 {base['step_ms']:.2f} ms，P95 {base['p95_ms']:.2f} ms。"
        f"两次原生测试估计的对数速度比噪声为 {study['noise']['sigma_pair']:.4f}。",
        '', '| 候选 | 正序增益 | 反序增益 | 合并增益 | 吞吐 token/s | MFU | 步时 ms | P95 ms | 结论 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    baseline_written = False
    for name,test in study['holdout'].items():
        if 'combined' not in test:
            lines += [f'| {name} | — | — | — | — | — | — | — | 数值失败 |']
            continue
        def metrics(m):
            return f"{m['tokens_s']:,.1f} | {m['mfu_pct']:.2f}% | {m['step_ms']:.2f} | {m['p95_ms']:.2f}"
        if not baseline_written:
            lines += [f"| 复测原生 | — | — | — | {metrics(test['baseline'])} | 参照 |"]
            baseline_written=True
        ratios = ' | '.join(f"{(test[k]['score']-1)*100:+.2f}%" for k in ('ab','ba','combined'))
        lines += [f"| {name} | {ratios} | {metrics(test['candidate'])} | {'通过' if test['passed'] else '未通过'} |"]
    if not study['holdout']:
        lines += ['| 无候选入围 | — | — | — | — | — | — | — | 未复测 |']
    lines += ['', '## 逐轮选择', '',
              '| 实验 | 轮 | 父代 | 采用项 | 选择依据 | 吞吐增益 | 请求 | 本轮 token | 累计 token |',
              '|---|---:|---|---:|---|---:|---:|---:|---:|']
    for rec in records:
        gain = f"{rec['gain_pct']:+.2f}%" if rec['gain_pct'] is not None else '数值失败'
        lines += [f"| {rec['pair']}{rec['arm']} | {rec['round']} | {rec['parent'] or '—'} | {rec['picked']} | {rec['reason']} | {gain} | {rec['calls']} | {rec['total_tokens']:,} | {rec['cumulative_tokens']:,} |"]
    if stress:
        lines += ['', '这批在主实验首轮全部命中后另行设计。重新测原生、清空历史，两组都向 API 请求关闭思考。主实验采用默认思考配置，两批 token 不宜直接互比。']
    if audit:
        lines += ['', '## 框架的选择改变了什么', '',
                  f"首轮以后共 {len(audit)} 次引导决策，{sum(a['pick']==2 for a in audit)} 次改选第二项。下表逐项核对落选配置在同对 A 组是否有完全相同的实测记录。仅用于事后解释，数据没有返回搜索过程。",
                  '', '| B 轮次 | 父代 | 采用项 | 决定排序的规则 | 落选项在 A 的实测 |',
                  '|---|---|---:|---|---|']
        for a in audit:
            matches = [m['run']+(' 数值失败' if m['score'] is None else f" {(m['score']-1)*100:+.2f}%") for m in a['matches']]
            lines += [f"| {a['run']} | {a['parent']} | {a['pick']} | {a['rule']} | {', '.join(matches) or '无完全相同记录'} |"]
        lines += ['', '同一项可能多次落选。重复匹配只对应一份实测记录，无法推算未上卡方案的真实速度。详见[逐项核对](selection.json)。']
    lines += [
        '', '## 设计和限制', '',
        '- FSDPTurbo 双卡、Qwen3-8B 形状、随机初始化、固定合成 token，BF16，序列 2048，每卡批量 1，每步 4096 token。每次恢复同一初始状态，审计 6 步，随后 3 个窗口各 10 步，每窗去掉前 2 步。以窗口稳态均值的中位数计算吞吐和 MFU。',
        '- 只用本次对应组的实测历史。每轮由 dashscope/deepseek-v4.1-flash 按推荐顺序提出两个七字段配置，温度 0.3。A 选首项，B 选择父代并对候选排序。首轮 B 仅有原生父代，排序同分，故共享。后续交错执行，每对重置搜索历史。三对共用同一个搜索种子及原生校准，属于搜索重复，不能代表不同模型或训练种子。',
        '- 只允许调整分段预取、末层保留、规约、AdamW 实现与分块、归一化。训练审计、最终状态、工作量和计时逻辑固定。第 6 和第 36 步的参数及 AdamW 矩摘要需与同种子原生一致。数值失败消耗一轮，格式重试只计请求和 token。',
        f"- 最多 {protocol['rounds']} 轮，超过主目标即停。搜索种子 7123，复测种子 8123。对初筛命中配置去重，先测原生、各候选、反序各候选、最后再测原生。合并收益需超过 {goal}%，正反方向均需提速，合并 P95 同样受限。复测不反馈给搜索，未通过者只能判定本次未确认。",
        '- 这项实验估计整套选择引导的净影响，包含提示词差异。不能单独归因于贝叶斯算法，不能外推到长程预训练或跨任务经验复用。记录中的 X 代表同对共享的首轮。',
        '', '[逐轮数据](rounds.csv) · [分门槛统计](comparison.json) · [原始结果](result.json) · [预设协议](cold-ab.json)',
    ]
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root = parser.parse_args().root
    study = read(root/'result.json')
    protocol = {1:PILOT,2:STRESS}[read(root/'cold-ab.json')['version']]
    check(study['complete'] and len(study['pairs'])==protocol['pairs'],'incomplete search')
    summary = analyze(study,protocol)
    records = details(root,study,protocol)
    audit = selection_audit(root,study)
    with (root/'rounds.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write(root/'comparison.json',summary)
    write(root/'selection.json',audit)
    (root/'report.md').write_text(md(study,summary,records,protocol,audit),encoding='utf-8')


if __name__=='__main__':
    main()
