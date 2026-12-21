"""Constrained model-authored proposal portfolios, validation, ranking and replay."""
import contextlib
import inspect
import io
import json
import os
import time
from pathlib import Path

import evo8
from ascend.task import EIGHT
from evo8_plan import validate, schedule, targets
from evolve import read, write, sha
from infra8.model import Posterior, calibration, diagnose, effects, failure, family, mode, signature
from infra8.patch import SPEC
from retry_evo8 import longer_reply, LIMIT

VERSION = 'infra8-v1'
DEFAULT = Path('evidence/ascend/evo20')
CONTRACT = """每轮返回 JSON 数组，含 2 到 3 个不同的 {program,hypothesis} 对象。假设用简短中文。
每个 program 使用基础七字段，或用 code 代替 f 和 b。两种写法都允许另加可选的 mlp。不同程序应检验不同机制。
warm 从历史有效经验出发，diversify 和 explore 尝试不同机制，escape 代表此前收益不足，必须尝试本次没测过的机制族。
换预取深度不算切换机制族。不要重交历史程序。refine 可微调。失败对照仅表示观察到的差异，不能推断所有组合都失败。
只依据初筛信息决策，禁止改变评测和训练任务。"""
SYSTEM = '\n'.join([evo8.PROMPT.split('只输出 JSON')[0].strip(),
                    'f 和 b 各'+evo8.PROMPT.split('f 和 b 各')[1].split('遵守本轮')[0].strip(),
                    '可选'+evo8.CODE_RULE.split('请自行编写')[1], SPEC, CONTRACT])


def package(root):
    """Validate the source campaign before deriving portable, screen-only observations."""
    with contextlib.redirect_stdout(io.StringIO()):
        screen = evo8.run_screen(root,offline=True)
    base = read(root/'anchor'/'verified.json')
    rows = screen['history']
    for i,row in enumerate(rows):
        if row['score'] is None and 'failure' not in row:
            row['failure'] = failure(read(root/row['id']/'failure.json')['reason'],row['program'],rows[:i])
    # The archived closing measurement can be on another allocation. Calibrate only A/A.
    noise = calibration(base,read(root/'repeat'/'verified.json'))
    attempts = [a for f in sorted(root.glob('r[0-9]*.json')) for a in read(f)['attempts']]
    return dict(version=VERSION, source_sha256=sha(root/'search.json'), work=screen['work'],
                environment=base['info'], rows=rows, calibration=noise,
                diagnosis=diagnose(rows,noise), effects=effects(rows),
                usage=dict(attempts=len(attempts),tokens=sum(a['usage'].get('total_tokens',0) for a in attempts),
                           missing_usage=sum('total_tokens' not in a['usage'] for a in attempts)))


def init(root, source=DEFAULT, rounds=6, adaptive=False, first_probe=None):
    if not 1<=rounds<=20 or root.exists():
        raise ValueError('choose a fresh directory and 1..20 rounds')
    prior = package(source)
    if first_probe is not None:
        probe = continuation(prior).run(first_probe,offline=True)
    root.mkdir(parents=True,exist_ok=False)
    write(root/'prior.json',prior)
    cfg = dict(version=VERSION, rounds=rounds, adaptive=adaptive,
               prior_sha256=sha(root/'prior.json'), model=evo8.evo.MODEL, output_limit=LIMIT)
    if first_probe is not None:
        write(root/'r01.json',probe)
        cfg['first_probe_sha256']=sha(root/'r01.json')
    write(root/'infra.json',cfg)
    write(root/'sources.json',evo8.files(root))
    return cfg


def load(root):
    cfg = read(root/'infra.json')
    if (cfg['version']!=VERSION or cfg['model']!=evo8.evo.MODEL or cfg['output_limit']!=LIMIT
            or type(cfg['rounds']) is not int or not 1<=cfg['rounds']<=20
            or type(cfg['adaptive']) is not bool or cfg['prior_sha256']!=sha(root/'prior.json')):
        raise ValueError('invalid or changed search contract')
    if 'first_probe_sha256' in cfg and sha(root/'r01.json')!=cfg['first_probe_sha256']:
        raise ValueError('changed initial probe')
    bank = read(root/'prior.json')
    if bank['work']!=EIGHT or bank['version']!=VERSION:
        raise ValueError('incompatible experience')
    return cfg,bank


def parse(text, rows):
    answers = json.loads(text,object_pairs_hook=evo8.strict_pairs)
    if not isinstance(answers,list) or not 2<=len(answers)<=3:
        raise ValueError('expected an array of 2 or 3 proposals')
    seen = {signature(r['program']) for r in rows}
    for a in answers:
        if (not isinstance(a,dict) or set(a)!={'program','hypothesis'}
                or not isinstance(a['hypothesis'],str) or not 0<len(a['hypothesis'].strip())<=480):
            raise ValueError('expected program and hypothesis')
        p = a['program']
        if not isinstance(p,dict):
            raise ValueError('expected a program')
        if 'code' in p:
            if not isinstance(p['code'],str) or 'f' in p or 'b' in p:
                raise ValueError('code replaces f and b')
            table = schedule(p['code'])
            p.update(f=[table[i][0] for i in (0,12,24)],b=[table[i][1] for i in (0,12,24)])
        sig = signature(validate(p))
        if sig in seen:
            raise ValueError('duplicate program or equivalent behavior')
        seen.add(sig)
    return answers


def cards(rows):
    out = []
    for h in rows:
        metrics = h['metrics'] or {}
        item = dict(id=h['id'],program=h['program'],status=h['feedback'],
                    metrics={k:round(metrics[k],3) for k in ('step_ms','p95_ms','tokens_s','mfu_pct','peak_gib') if k in metrics},
                    phases_ms={k:round(v,2) for k,v in metrics.get('stage_ms',{}).items()})
        if 'failure' in h:
            item['failure'] = h['failure']
        out.append(item)
    return out


def parent(rows):
    return evo8.evo._select([dict(r,recipe=dict(forward=max(r['program']['f']),
                                                   backward=max(r['program']['b']))) for r in rows])


class Controller:
    def __init__(self, prior, rows, noise):
        self.rows = rows
        self.seen = prior['rows'][2:] + rows
        self.mode = mode(rows,noise)
        self.noise = noise
        self.parent, self.selection = parent(rows)
        self.context = dict(mode=self.mode, parent=self.parent, workload=EIGHT,
                            hardware=prior['environment'], earlier_screen=cards(prior['rows'][2:]),
                            history=cards(rows), diagnosis=diagnose(rows,noise),
                            calibration=noise, schedule_consumer=inspect.getsource(targets))

    def request(self, error):
        return [dict(role='system',content=SYSTEM),
                dict(role='user',content=json.dumps(dict(self.context,previous_error=error),
                     ensure_ascii=False,sort_keys=True,allow_nan=False))]

    def choose(self, reply):
        answers = parse(reply,self.seen)
        plans = [a['program'] for a in answers]
        predictions = Posterior(self.seen,plans,self.noise['sigma_pair']).predictions
        observed = {family(r['program']) for r in self.rows}
        beta = {'warm':0.,'diversify':.5,'explore':2.,'escape':1.5,'refine':.25}[self.mode]
        eligible = []
        for i,(p,estimate) in enumerate(zip(plans,predictions,strict=True)):
            novel = family(p) not in observed
            allowed = novel or self.mode in ('warm','refine')
            estimate.update(new_family=novel, eligible=allowed,
                            utility=round(estimate['log_gain']+beta*estimate['uncertainty'],8))
            if allowed:
                eligible.append(i)
        if not eligible:
            raise ValueError('change mechanism beyond prefetch; no unseen operator family')
        idx = max(eligible,key=lambda i:predictions[i]['utility'])
        return dict(**answers[idx],choice=idx,predictions=predictions)

    def run(self, path, key=None, offline=False):
        header = dict(model=evo8.evo.MODEL,stage=self.mode,parent=self.parent,selection=self.selection)
        log = read(path) if path.exists() else dict(header,attempts=[])
        if (any(log[k]!=v for k,v in header.items()) or not isinstance(log['attempts'],list)
                or len(log['attempts'])>4):
            raise ValueError('proposal metadata changed')
        error = None
        for j in range(4):
            messages = self.request(error)
            fresh = j>=len(log['attempts'])
            if fresh:
                if offline or not key or 'program' in log:
                    raise ValueError('missing accepted model reply')
                os.environ['OPENMLE_LLM_API_KEY'] = key
                try:
                    reply,usage = longer_reply(messages)
                finally:
                    os.environ.pop('OPENMLE_LLM_API_KEY',None)
                log['attempts'].append(dict(messages=messages,reply=reply,usage=usage))
            a = log['attempts'][j]
            if a['messages']!=messages:
                raise ValueError('proposal input mismatch')
            try:
                choice = self.choose(a['reply'])
            except (ValueError,TypeError,KeyError,RecursionError) as exc:
                error = str(exc)[:128]
                if fresh:
                    a['rejected'] = error
                    write(path,log)
                elif a.get('rejected')!=error:
                    raise ValueError('rejection mismatch') from None
                continue
            if fresh:
                log.update(choice)
                write(path,log)
            if ('rejected' in a or len(log['attempts'])!=j+1 or any(log.get(k)!=v for k,v in choice.items())):
                raise ValueError('candidate differs from ranked API replies')
            return log
        if not offline:
            path.rename(path.with_suffix('.rejected.'+str(time.time_ns())+'.json'))
        raise ValueError('no valid portfolio; saved rejections')


def summary(root, state):
    logs = [read(f) for f in sorted(root.glob('r[0-9]*.json'))]
    attempts = [a for log in logs for a in log['attempts']]
    return dict(diagnosis=diagnose(state['history'],state['calibration']),
                effects=effects(state['history']), attempts=len(attempts),
                tokens=sum(a['usage'].get('total_tokens',0) for a in attempts),
                missing_usage=sum('total_tokens' not in a['usage'] for a in attempts),
                rejected=sum('rejected' in a for a in attempts))


def launch_record(root, started, completed):
    """Only the elapsed screening-controller interval, excluding queue and confirmation time."""
    write(root/'cost'/f'{time.time_ns()}.json',
          dict(controller_seconds=round(time.monotonic()-started,3),
               cards=2,complete=completed))


def continuation(bank):
    return Controller(dict(bank,rows=[]),bank['rows'],bank['calibration'])
