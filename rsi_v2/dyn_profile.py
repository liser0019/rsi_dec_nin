"""Dynamic Profiler Closed-Loop (inspired by RedRSI-Serve §3.3 bottleneck shift detection).

Automatically triggers a lightweight 5-step (warmup=2, active=3) dual-NPU Level1 trace capture
whenever DeepSeek discovers a major new performance milestone (e.g. >= +8% speedup over the last
profiled incumbent or crossing an MFU milestone), parses the shifted bottleneck immediately, cleans
up heavy raw trace files, and injects the fresh bottleneck diff into the next round's prompt.
"""
from __future__ import annotations

import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from rsi_v2.sol import parse_profiler_dir

DYN_WARMUP = 2
DYN_ACTIVE = 3


class DynamicProfilerTrigger:
    """Decides when a new best candidate warrants refreshing the live NPU bottleneck profile."""

    def __init__(
        self,
        *,
        rel_gain_trigger: float = 0.08,
        mfu_milestones: tuple[float, ...] = (35.0, 42.0, 46.0, 50.0),
        max_captures: int = 3,
    ) -> None:
        self.rel_gain_trigger = rel_gain_trigger
        self.mfu_milestones = tuple(sorted(mfu_milestones))
        self.max_captures = max_captures
        self.captures_done = 0
        self.last_profiled_score = 1.0
        self.crossed_milestones: set[float] = set()
        self.history: list[dict[str, Any]] = []

    def should_capture(self, *, score: float, mfu_pct: float) -> tuple[bool, str]:
        if self.captures_done >= self.max_captures:
            return False, "capture_budget_exhausted"
        for m in self.mfu_milestones:
            if mfu_pct >= m and m not in self.crossed_milestones:
                return True, f"crossed_mfu_{m:.0f}pct"
        if score >= self.last_profiled_score * (1.0 + self.rel_gain_trigger):
            return True, f"rel_gain_ge_{int(self.rel_gain_trigger * 100)}pct"
        return False, "below_trigger"

    def record_capture(
        self,
        *,
        round_id: str,
        score: float,
        mfu_pct: float,
        summary: dict[str, Any],
        prev_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.captures_done += 1
        self.last_profiled_score = max(self.last_profiled_score, score)
        for m in self.mfu_milestones:
            if mfu_pct >= m:
                self.crossed_milestones.add(m)

        enriched = dict(summary)
        enriched["captured_at_round"] = round_id
        enriched["captured_mfu_pct"] = round(mfu_pct, 2)
        if prev_summary and "wall_shares_pct" in prev_summary and "wall_shares_pct" in summary:
            p_old = prev_summary["wall_shares_pct"]
            p_new = summary["wall_shares_pct"]
            enriched["bottleneck_shift_pct"] = {
                k: round(p_new.get(k, 0.0) - p_old.get(k, 0.0), 2)
                for k in ("computing_pct", "unoverlapped_comm_pct", "free_host_bubble_pct")
            }
            dominant = max(p_new, key=p_new.get)
            enriched["dominant_bottleneck"] = dominant
        self.history.append(enriched)
        return enriched


@contextmanager
def lightweight_trace_ctx(raw_rank_dir: Path, *, warmup: int = DYN_WARMUP, active: int = DYN_ACTIVE):
    """Context manager wrapping torch_npu.profiler Level1 for a lightweight 5-step capture."""
    import torch_npu.profiler as prof

    raw_rank_dir.mkdir(parents=True, exist_ok=True)
    stack = ExitStack()
    p = stack.enter_context(
        prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
            schedule=prof.schedule(wait=0, warmup=warmup, active=active, repeat=1),
            on_trace_ready=prof.tensorboard_trace_handler(str(raw_rank_dir), analyse_flag=False),
            experimental_config=prof._ExperimentalConfig(
                profiler_level=prof.ProfilerLevel.Level1,
                aic_metrics=prof.AiCMetrics.AiCoreNone,
                export_type=prof.ExportType.Text,
            ),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_modules=False,
        )
    )
    try:
        yield p
    finally:
        stack.close()


def export_and_cleanup_dynamic_trace(raw_dir: Path, out_dir: Path, *, keep_raw: bool = False) -> dict[str, Any]:
    """Export compact CSVs from a dynamic trace capture, parse bottleneck JSON, and remove raw blobs."""
    from torch_npu.profiler.profiler import analyse

    out_dir.mkdir(parents=True, exist_ok=True)
    for r in (0, 1):
        rraw = raw_dir / f"rank{r}"
        traces = list(rraw.glob("*_ascend_pt"))
        if not traces:
            raise FileNotFoundError(f"missing *_ascend_pt trace in {rraw}")
        trace = traces[0]
        outputs = trace / "ASCEND_PROFILER_OUTPUT"
        if not all((outputs / f).is_file() for f in ("op_statistic.csv", "step_trace_time.csv")):
            analyse(str(rraw), max_process_number=1)
        dst = out_dir / f"rank{r}"
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ("op_statistic.csv", "step_trace_time.csv"):
            shutil.copyfile(outputs / fname, dst / fname)

    parsed = parse_profiler_dir(out_dir, top_k_ops=10)
    if not keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)
    return parsed
