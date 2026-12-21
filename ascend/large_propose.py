"""Metric-driven OpenMLE-Evo proposals for the two-NPU Qwen3 benchmarks."""
import json
from collections import Counter

from ascend import propose as evo
from ascend.task import EIGHT, STAGES, FOUR, LARGE, LARGE_BASE, EIGHT_BASE, validate_large, validate_eight

# Search combined schedules first, but leave isolated changes for attribution.
# Retained weights need no second gather or backward prefetch.
GRID = [validate_large(dict(forward=f, backward=b, keep=keep, optimizer=opt))
        for opt in ('local', 'foreach', 'dtensor')
        for keep, f, b in ((True, 1, 0), (True, 2, 0), (True, 0, 0),
                           (False, 0, 0), (False, 1, 1), (False, 2, 2))]
# The previous NPU campaign found foreach numerically different. Keep it out of 4B.
FOUR_GRID = [r for r in GRID if r['optimizer'] != 'foreach'] + [
    dict(r, optimizer='packed') for r in GRID if r['optimizer'] == 'local']
EIGHT_GRID = [validate_eight(dict(r, split_head=split, partial=partial))
              for r in FOUR_GRID if r['optimizer'] != 'dtensor' or r == LARGE_BASE
              for split in (False, True) for partial in ((False, True) if r['keep'] else (False,))]
METRICS = ('mfu_pct', 'step_ms', 'p95_ms', 'tokens_s', 'peak_gib')
PROMPT = """你在两张昇腾 NPU 上优化 Qwen3-1.7B 的 FSDPTurbo 训练。以 parent 为起点，
从 untried 中选出一个配置，逐位保持训练状态一致。提高 MFU (%) 和双卡总吞吐 (token/s)，
降低每步时延和 P95 (ms)，兼顾单卡峰值显存 (GiB)。工作量固定，前三项由同一稳态时间推导，
避免重复计分。score 是相对基线的吞吐比，null 表示失败，below_noise 表示收益不确定。
forward 和 backward 是前向和反向预取层数。小模型仅调整预取的收益曾不稳定。
keep=true 用显存保留前向已聚合的 BF16 权重，省去反向再次聚合，此时 backward 必须为 0。
optimizer=dtensor 是原始 AdamW，local 直接更新 FP32 本地分片以减少调度开销，
foreach 在本地分片上批量执行，有舍入差异风险。首轮优先试 keep=true、forward 为 1 或 2
且 optimizer=local 的组合。后续结合实测反馈探索更激进的 foreach 或单项改动。
只返回一个 JSON 对象，字段为 recipe（原样选取一个配置）和 hypothesis（一句可验证的中文预期）。"""


FOUR_PROMPT = """在两卡 Ascend 950DT 上优化 Qwen3-4B 的 FSDPTurbo BF16 训练。
同样 8192 token/步，提高 MFU 与吞吐，降低步时与 P95。这三项相关，只按吞吐比计分。
固定正确性契约，参数、AdamW 状态和训练步都必须逐位一致。score 为 null 表示失败。
forward 和 backward 是预取层数。keep=true 保留权重到反向以减少通信。dtensor 为基线，
local 直接在 FP32 分片上做 AdamW。packed 将小型归一化向量合并后用相同的逐张量数学更新，
预期减少调度，有打包与回写成本。foreach 在上次实测中数值漂移已排除。
history 的第二项为从 1.7B 迁移的配置在 4B 上的实测。基于 parent，结合实测反馈从 untried
挑选能胜过当前最优者的方案。优先探索 packed 和权重保留，后续用历史成功或失败调整策略。
只返回 JSON 对象，包含 recipe（原样选一个 untried）与 hypothesis（一句可验证的中文预期）。"""


EIGHT_PROMPT = """你在两张 Ascend 950DT 上优化 Qwen3-8B 的 FSDPTurbo 训练。每卡一条 2048 token 序列。
固定工作量和完整状态逐位一致，提升 MFU 和双卡吞吐并降低步时、P95。score 为吞吐比，null 代表失败。
stage_ms 是在审计步分段同步的前向含损失、反向、裁剪、更新的毫秒中位数，仅作瓶颈提示，不参与排名。
历史第二项是 4B 入围配置迁移到 8B 的结果。local 为分片 AdamW，packed 合并一维向量。
keep=true 保留 BF16 权重节省反向通信，partial=true 只保留后 18 层，可减少约 6.5 GiB 显存。
8B 输入和输出不共享参数，split_head=true 把 6.22 亿参数的 lm_head 独立分片，尝试使输出头梯度规约与逐层反向重叠。
forward/backward 是预取深度。优先检验 split_head 是否降低反向时延。若全保留配置内存不足则改为 partial。
以 parent 为起点，结合实际反馈从 untried 选择一个方案。希望与当前最优做可解释的单项对照。
只返回 JSON 对象，包含 recipe（原样选取一个配置）和 hypothesis（一句可验证的中文预期）。"""


def _card(row, eight=False):
    recipe = (validate_eight if eight else validate_large)(row["recipe"])
    score = row["score"]
    if score is not None and (not evo._number(score) or score <= 0):
        raise ValueError("Invalid throughput ratio")
    metrics = row.get("metrics") or {}
    feedback = row.get("feedback")
    data = {k: metrics[k] for k in METRICS if evo._number(metrics.get(k))}
    if eight and isinstance(metrics.get("stage_ms"), dict):
        times = metrics["stage_ms"]
        data["stage_ms"] = {k: times[k] for k in STAGES if evo._number(times.get(k))}
    return dict(recipe=recipe, score=score, feedback=feedback if feedback in evo.FEEDBACK else 'unknown',
                metrics=data)


def propose(history, workload):
    """Send only fixed workload fields, validated recipes and numeric measurements."""
    eight = workload == EIGHT
    if (not history or history[0]['recipe'] != (EIGHT_BASE if eight else LARGE_BASE) or history[0]['score'] is None
            or len({h["id"] for h in history}) != len(history)):
        raise ValueError("Missing baseline or invalid history")
    cards = [_card(row, eight) for row in history]
    four = workload == FOUR
    grid = EIGHT_GRID if eight else FOUR_GRID if four else GRID
    untried = [r for r in grid if all(r != row['recipe'] for row in cards)]
    if not untried:
        raise ValueError("Large-model grid exhausted")
    parent, selection = evo._select(history)
    safe = {k: v for k, v in (EIGHT if eight else FOUR if four else LARGE).items() if workload.get(k) == v}
    payload = dict(workload=safe, history=cards, untried=untried,
                   parent=next(h['recipe'] for h in history if h['id'] == parent))
    messages = [dict(role='system', content=EIGHT_PROMPT if eight else FOUR_PROMPT if four else PROMPT),
                dict(role='user', content=json.dumps(payload, allow_nan=False))]
    usage = Counter()
    for attempt in (1, 2):
        content, tokens = evo._chat(messages)
        usage.update(tokens)
        try:
            result = json.loads(content.removeprefix('```json').removesuffix('```').strip())
            if (type(result) is dict and result.keys() == {'recipe', 'hypothesis'}
                    and (validate_eight if eight else validate_large)(result['recipe']) in untried
                    and isinstance(result['hypothesis'], str) and 0 < len(result['hypothesis'].strip()) <= 512):
                return dict(**result, parent=parent, operation='Improve', usage=dict(usage),
                            selection=selection, model=evo.MODEL, attempts=attempt)
        except ValueError:
            pass
        messages[-1]['content'] += '\n上次输出无效，请从 untried 原样选取，严格按上述 JSON 格式回答。'
    raise RuntimeError('No valid untested proposal after two attempts')
