"""Load the user's gateway configuration only in the agent process."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit


def load_gateway(path: Path) -> tuple[str, str, str]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    fields = {}
    for label in ("key", "网关", "model"):
        if lines.count(label) != 1 or lines[-1] == label:
            raise ValueError(f"Expected one {label} section with a value")
        fields[label] = lines[lines.index(label) + 1]
    url = urlsplit(fields["网关"])
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Expected an HTTPS gateway URL without embedded credentials")
    base = fields["网关"].rstrip("/")
    # This gateway's /compatible route returns Anthropic Messages; Evo's
    # OpenAI client needs Chat Completions on the same gateway's /v1 route.
    if url.path.rstrip("/") == "/compatible":
        base = f"https://{url.netloc}"
    if not base.endswith("/v1"):
        base += "/v1"
    return base, fields["model"], fields["key"]


def main() -> None:
    base, model, key = load_gateway(Path(os.getenv("MODEL_CONFIG_FILE", "/run/secrets/model_config")))
    os.environ.update(PRIMARY_KEY=key, OPENMLE_LLM_API_KEY=key, OPENMLE_MODEL_ID=model, SGLANG_BASE_URL=base)
    args = sys.argv[1:]
    if args == ["--check-api"]:
        from dojo.core.solvers.llm_helpers.backends.lite_llm import LiteLLMClient

        client = LiteLLMClient(
            SimpleNamespace(
                model_id=model,
                base_url=base,
                provider="openai",
                use_azure_client=False,
            )
        )
        reply, usage = client.query(
            [{"role": "user", "content": "Reply with exactly the two letters OK and nothing else."}],
            max_tokens=1024,
        )
        if not isinstance(reply, str) or reply.strip().rstrip(".!") != "OK":
            raise RuntimeError("The gateway did not return the expected final answer")
        print(
            json.dumps(
                {"status": "ok", "model": model, "client": "OpenMLE-Evo", "tokens": usage["total_tokens"]}
            )
        )
    elif args:
        os.execvp(args[0], args)
    else:
        raise ValueError("Specify --check-api or an OpenMLE-Evo command")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # HTTP client exceptions may include headers or request bodies.
        sys.exit(f"Agent startup failed: {type(exc).__name__} (HTTP {getattr(exc, 'status_code', 'n/a')})")
