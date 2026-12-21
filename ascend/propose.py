"""OpenMLE-Evo parent selection and constrained two-NPU prefetch proposals."""

import json
import math
import os
import random
import runpy
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

MODEL = "dashscope/deepseek-v4.1-flash"
EXPERIENCE = "OpenMLE-Evo/third_party/aira-evo/src/dojo/solvers/evo/experience.py"
GRID = [dict(forward=f, backward=b) for f in range(3) for b in range(3)]
NUMERIC_FIELDS = ("layers hidden_size intermediate_size vocab_size heads kv_heads seq batch "
                  "world_size steps warmup seed baseline_ms peak_gib").split()
FEEDBACK = {"passed", "numeric_failure", "runtime_error", "below_noise", "verified"}
PROMPT = """你在昇腾双卡上优化 FSDPTurbo 训练。以 parent 为起点，选一个 untried 中的预取配置，
最大化相对固定基线的速度比，保持正确性。forward/backward 分别为前向/反向预取层数，0 表示关闭。
结合历史及失败反馈权衡 HCCL 通信与计算重叠、预取开销和峰值显存。score 为 null 表示失败，
below_noise 表示收益不确定。只返回一个 JSON 对象，包含 recipe（原样选取一个配置）和
hypothesis（一句简短中文，说明可检验的预期效果）。"""


def _valid(recipe):
    return (isinstance(recipe, dict) and recipe.keys() == GRID[0].keys()
            and all(type(v) is int and 0 <= v <= 2 for v in recipe.values()))


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _family(recipe):
    return "+".join(k for k in ("forward", "backward") if recipe[k]) or "baseline"


def _select(history):
    base = Path(__file__).resolve().parents[2]
    root = os.environ.get("OPENRSI_ROOT")
    roots = [Path(root)] if root else [base / "OpenRSI", base / "references/OpenRSI"]
    path = next((p / EXPERIENCE for p in roots if (p / EXPERIENCE).is_file()), None)
    if not path:
        raise RuntimeError("OpenMLE-Evo experience.py missing. Set OPENRSI_ROOT.")
    evo = runpy.run_path(str(path))
    nodes = {}
    counts = Counter(_family(row["recipe"]) for row in history)
    for row in history:
        if row["score"] is None:
            continue
        parent = nodes.get(row.get("parent"))
        nodes[row["id"]] = SimpleNamespace(
            id=row["id"], code="", metric=SimpleNamespace(value=row["score"]),
            parents=[parent] if parent else [], family=_family(row["recipe"]),
        )
    # Upstream classifies ML source code. For recipes count prefetch directions instead.
    results = evo["compute_parent_utilities"](list(nodes.values()), lower_is_better=False,
                                              weights={"novelty": 0.0})
    audit = []
    for item in results:
        family = nodes[item["node_id"]].family
        novelty = 1 / math.sqrt(counts[family])
        utility = item["utility"] + evo["DEFAULT_PARENT_UTILITY_WEIGHTS"]["novelty"] * novelty
        audit.append(dict(id=item["node_id"], family=family, novelty=novelty, utility=utility,
                          score=item["score_component"], delta=item["delta_component"]))
    probabilities = evo["softmax"]([item["utility"] for item in audit])
    for item, probability in zip(audit, probabilities):
        item["probability"] = probability
    seed = 42 + len(history)
    parent = random.Random(seed).choices(list(nodes), weights=probabilities)[0]
    return parent, {"seed": seed, "utilities": audit}


def _base_url():
    """Resolve the private gateway only when making a live proposal."""
    base = os.environ.get("OPENMLE_LLM_BASE_URL", "").strip().rstrip("/")
    if not base:
        raise RuntimeError("Set OPENMLE_LLM_BASE_URL to the HTTPS API base including /v1")
    url = urlsplit(base)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.query or url.fragment or any(c.isspace() for c in base)):
        raise ValueError("Expected an HTTPS API base without credentials, query or fragment")
    return base


def __getattr__(name):
    # Historical retry launchers read this module attribute. Keep their recorded
    # source hashes intact and allow offline replay without a configured gateway.
    if name == "BASE_URL":
        return _base_url()
    raise AttributeError(name)


def _chat(messages):
    key = os.environ.get("OPENMLE_LLM_API_KEY")
    if not key:
        raise RuntimeError("Missing OPENMLE_LLM_API_KEY")
    endpoint = _base_url() + "/chat/completions"
    body = dict(model=MODEL, messages=messages, max_tokens=2048, temperature=0.3)
    try:
        request = urllib.request.Request(endpoint, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.load(response)
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or key in content:
            raise ValueError
        usage = data.get("usage") or {}
        tokens = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                  if type(usage.get(k)) is int and usage[k] >= 0}
        return content.strip(), tokens
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Proposal endpoint returned HTTP {int(exc.code)}") from None
    except Exception:
        raise RuntimeError("Proposal transport or response error") from None


def propose(history, workload):
    """Return one untested recipe. No free text from the caller is sent to the model."""
    if (not history or history[0]["recipe"] != GRID[0] or history[0]["score"] is None
            or any(not _valid(h["recipe"]) or (h["score"] is not None and not _number(h["score"]))
                   for h in history) or len({h["id"] for h in history}) != len(history)):
        raise ValueError("Invalid proposal history or missing baseline")
    untried = [r for r in GRID if all(r != h["recipe"] for h in history)]
    if not untried:
        raise ValueError("Prefetch grid exhausted")
    parent, selection = _select(history)
    safe = {k: workload[k] for k in NUMERIC_FIELDS if _number(workload.get(k))}
    for k, v in (("model", "Qwen3"), ("dtype", "bf16")):
        if workload.get(k) == v:
            safe[k] = v
    cards = []
    for h in history:
        feedback = h.get("feedback")
        cards.append(dict(recipe=h["recipe"], score=h["score"],
                          feedback=feedback if feedback in FEEDBACK else "unknown"))
    payload = dict(workload=safe, history=cards, untried=untried,
                   parent=next(h["recipe"] for h in history if h["id"] == parent))
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": json.dumps(payload, allow_nan=False)}]
    usage = Counter()
    for attempt in (1, 2):
        content, tokens = _chat(messages)
        usage.update(tokens)
        try:
            result = json.loads(content.removeprefix("```json").removesuffix("```").strip())
        except json.JSONDecodeError:
            result = None
        if (isinstance(result, dict) and result.keys() == {"recipe", "hypothesis"}
                and _valid(result["recipe"]) and result["recipe"] in untried
                and isinstance(result["hypothesis"], str) and 0 < len(result["hypothesis"].strip()) <= 512):
            return dict(**result, parent=parent, operation="Improve", usage=dict(usage),
                        selection=selection, model=MODEL, attempts=attempt)
        messages[-1]["content"] += "\n上次输出无效，请只从 untried 中选取，并严格遵守上述 JSON 格式。"
    raise RuntimeError("No valid untested proposal after two attempts")
