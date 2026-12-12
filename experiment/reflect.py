"""Reflection: turn a recorded event into a research note, with every fact checked.

Runs in the agent container. The host supplies an event and its facts, all of which
come from the experiment record; the model writes what to make of them. What it
writes is split by trust:

  * insight   -- what the facts show. Must cite facts, must contain no number that
                 is not in them, and must not assert a cause (causes belong to
                 speculation: nobody has established them).
  * speculation -- a possible explanation, clearly marked as unverified.
  * strategy  -- what a future proposal should do differently on this task.

Anything that fails a check is rejected; no note is written then.

    python reflect.py < event.json      # prints {"note": ...} or {"error": ...}
"""

import json
import os
import re
import sys
from types import SimpleNamespace

CAUSAL = re.compile(r"因为|由于|导致|原因|因此说明|这说明|归因")
MAX_CHARS = 700


def facts_only(note, facts):
    """Raise ValueError unless the note is a statement about the given facts."""
    if not isinstance(note, dict):
        raise ValueError("note must be a JSON object")
    for key in ("insight", "strategy"):
        if not isinstance(note.get(key), str) or not note[key].strip():
            raise ValueError(f"{key} is required")
    used = note.get("facts_used")
    known = {fact["id"] for fact in facts}
    # Every supplied fact has to be accounted for: a note that quietly skips the
    # fact which contradicts its story is how a tidy but wrong lesson gets written.
    if not isinstance(used, list) or set(used) != known:
        raise ValueError(f"facts_used must contain exactly the ids of the supplied facts: {sorted(known)}")
    cited = " ".join(fact["text"] for fact in facts if fact["id"] in used)
    cited_numbers = set(re.findall(r"\d+(?:\.\d+)?", cited))
    for key in ("insight", "strategy", "speculation"):
        text = note.get(key) or ""
        if len(text) > MAX_CHARS:
            raise ValueError(f"{key} is longer than {MAX_CHARS} characters")
    for key in ("insight", "strategy"):
        numbers = set(re.findall(r"\d+(?:\.\d+)?", note[key]))
        if numbers - cited_numbers:
            raise ValueError(
                f"{key} contains numbers that are not in the cited facts: {sorted(numbers - cited_numbers)}"
            )
    if CAUSAL.search(note["insight"]):
        raise ValueError("insight states a cause; causes belong in speculation")
    return {
        "insight": note["insight"].strip(),
        "speculation": str(note.get("speculation") or "").strip(),
        "strategy": note["strategy"].strip(),
        "facts_used": sorted(set(used)),
    }


def main():
    from dojo.core.solvers.llm_helpers.backends.lite_llm import LiteLLMClient

    event = json.load(sys.stdin)
    facts = event["facts"]
    listing = "\n".join(f"{fact['id']}: {fact['text']}" for fact in facts)
    prompt = (
        "你是一名研发复盘助手。下面是一次实验事件的全部已知事实，每条有编号。请只依据这些事实写一条复盘。\n"
        f"事件：{event['event']}\n\n事实：\n{listing}\n\n"
        "只输出 JSON 对象，包含四个字段：\n"
        "- facts_used：全部事实的编号列表。必须包含每一个编号；如果有事实与你的理解不一致，请在 insight 或 speculation 里如实说明。\n"
        "- insight：这些事实直接说明了什么。只能陈述事实本身能支持的结论；不要写原因；"
        "不要出现事实中没有的数字。\n"
        "- speculation：对现象原因的猜测。必须明确写出“这是猜测，尚未验证”。可以为空字符串。\n"
        "- strategy：今后在同类任务上研发时应该怎么做。不要出现事实中没有的数字。\n"
    )
    client = LiteLLMClient(
        SimpleNamespace(
            model_id=os.environ["OPENMLE_MODEL_ID"],
            base_url=os.environ["SGLANG_BASE_URL"],
            provider="openai",
            use_azure_client=False,
        )
    )
    messages = [{"role": "user", "content": prompt}]
    error = None
    for attempt in range(3):
        reply, usage = client.query(
            messages,
            max_tokens=900,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        try:
            note = facts_only(json.loads(reply) if isinstance(reply, str) else reply, facts)
            print(json.dumps({"note": note, "model": os.environ["OPENMLE_MODEL_ID"]}, ensure_ascii=False))
            return
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)[:300]
            messages.append(
                {"role": "user", "content": f"上一版未通过检查：{error}。请按规则重新输出完整 JSON。"}
            )
    print(json.dumps({"error": error}, ensure_ascii=False))


if __name__ == "__main__":
    main()
