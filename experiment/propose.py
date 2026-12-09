"""Evo adapter: transform verified measurements into the next T01 submission."""

import json
import os
import random
import sys
from types import SimpleNamespace

from dojo.core.solvers.llm_helpers.backends.lite_llm import LiteLLMClient
from dojo.solvers.evo.experience import compute_parent_utilities

from contract import BASELINE, identity, validate

TASK = (
    f"你是 GB10 单卡预训练实现优化工程师。任务：TorchTitan Qwen3-{os.getenv('T01_MODEL', '0.6B')} 从随机权重用 C4 做因果语言建模。\n"
    + """
固定 seq=512，global batch=2，BF16 矩阵计算、FP32 交叉熵和 AdamW。输入、初始化、更新步数和梯度裁剪固定。
从父代出发提出一个尚未试过的实现，可以用一项修改检验假设，也可以组合几次成功的修改。越快越好，但正确性是硬门槛。
只返回 JSON 对象，含 hypothesis（一句中文，可证伪）、recipe（完整对象）。
recipe 格式：{"activation_checkpoint":"none|selective|full","optimizer":"fused|foreach|for-loop","ce":"一个 Python 表达式"}。
ce 输入为 pred [B,S,V] 和 labels [B,S]，必须返回 FP32 的 summed cross entropy（ignore_index=-100），归一化由训练器完成。
允许的函数 F.cross_entropy、F.log_softmax、F.nll_loss，张量方法 reshape/view/flatten/float/size/contiguous。
不能改训练数学、精度、批量、日志、测量或评测程序。不要只改变空格或引号。使用开发反馈；不要预言已经取得加速。
"""
)


def main():
    history = json.load(sys.stdin)
    eligible = {}
    for row in history:
        if row.get("scout") is not None:
            eligible[row["id"]] = SimpleNamespace(
                id=row["id"],
                code=row["recipe"]["ce"],
                metric=SimpleNamespace(value=row["scout"]),
                parents=[eligible[row["parent"]]] if row.get("parent") in eligible else [],
            )
    utilities = compute_parent_utilities(list(eligible.values()), lower_is_better=False)
    rng = random.Random(42 + len(history))
    parent = rng.choices([u["node_id"] for u in utilities], weights=[u["probability"] for u in utilities])[0]
    prompt = json.dumps({"parent": parent, "baseline": BASELINE, "history": history}, ensure_ascii=False)
    model = os.environ["OPENMLE_MODEL_ID"]
    client = LiteLLMClient(
        SimpleNamespace(
            model_id=model,
            base_url=os.environ["SGLANG_BASE_URL"],
            provider="openai",
            use_azure_client=False,
        )
    )
    seen = {identity(row["recipe"]) for row in history if row.get("recipe")}
    messages = [{"role": "user", "content": TASK + "\n" + prompt}]
    total_tokens = 0
    for attempt in range(2):
        # On this gateway reasoning tokens and the JSON answer share the
        # completion budget. Request a final JSON object without reasoning.
        reply, usage = client.query(
            messages,
            max_tokens=1800,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        total_tokens += usage["total_tokens"]
        try:
            proposal = json.loads(reply)
            if not isinstance(proposal["hypothesis"], str) or not proposal["hypothesis"].strip():
                raise ValueError("Missing optimization hypothesis")
            proposal["recipe"] = validate(proposal["recipe"])
            if identity(proposal["recipe"]) in seen:
                raise ValueError("Duplicate implementation")
            break
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            if attempt:
                raise
            # Let the model choose an untested implementation rather than
            # counting a repeated proposal as another GPU experiment.
            alternatives = []
            for opt in ("fused", "foreach", "for-loop"):
                for ac in ("none", "selective", "full"):
                    for ce in (
                        BASELINE["ce"],
                        "F.cross_entropy(pred.reshape(-1, pred.size(-1)).float(), labels.reshape(-1), reduction='sum')",
                        "F.nll_loss(F.log_softmax(pred.float(), dim=-1).flatten(0,1), labels.flatten(0,1), reduction='sum')",
                    ):
                        alternative = {"activation_checkpoint": ac, "optimizer": opt, "ce": ce}
                        if identity(alternative) not in seen:
                            alternatives.append(alternative)
            rng.shuffle(alternatives)
            messages.append(
                {
                    "role": "user",
                    "content": f"前一提案无效或重复（{type(exc).__name__}）。"
                    "请从下列尚未测试的实现中自行选择一项，解释为何值得实测，返回完整 hypothesis 和 recipe："
                    + json.dumps(alternatives[:5], ensure_ascii=False),
                }
            )
    print(
        json.dumps(
            {
                "model": model,
                "usage": total_tokens,
                "requests": attempt + 1,
                "parent": parent,
                "parent_probabilities": {u["node_id"]: u["probability"] for u in utilities},
                "proposal": proposal,
                "baseline_hash": identity(BASELINE),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Proposal failed: {type(exc).__name__}, HTTP {getattr(exc, 'status_code', 'n/a')}")
