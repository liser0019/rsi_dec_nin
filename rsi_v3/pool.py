"""Resident N-rank NPU harness process pool & independent AB/BA holdout runner for standalone RSI v3."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from rsi_v3.io_utils import read_json, write_json
from rsi_v3.judge import evaluate_code_run
from rsi_v3.task_spec import TaskSpec


def build_harness_env(seed: int) -> dict[str, str]:
    """Build sanitized deterministic Ascend runtime environment without leaking LLM API keys."""
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("HCCL_DETERMINISTIC", "True")
    env.setdefault("CLOSE_MATMUL_K_SHIFT", "1")
    env.setdefault("PYTHONHASHSEED", str(seed))
    env.setdefault("TASK_QUEUE_ENABLE", "2")
    env.setdefault("HCCL_OP_EXPANSION_MODE", "AI_CPU")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    env.setdefault("HCCL_ALGO", "allgather:mesh;reducescatter:mesh")
    env.setdefault("HCCL_CONNECT_TIMEOUT", "600")
    env.setdefault("HCCL_EXEC_TIMEOUT", "600")
    env["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    env["RSI_DENSE_ONLY"] = "1"
    fsdp_root = os.environ.get("FSDPTURBO_ROOT") or str(Path(__file__).resolve().parents[2] / "FSDPTurbo")
    repo_root = str(Path(__file__).resolve().parents[1])
    pp = [p for p in [repo_root, fsdp_root, env.get("PYTHONPATH", "")] if p]
    env["PYTHONPATH"] = ":".join(pp)
    env.pop("OPENMLE_LLM_API_KEY", None)
    return env


class ResidentHarnessPool:
    """Manages a persistent N-rank `rsi_v3.harness --serve-queue` worker with automatic respawn.

    Pays torch_npu + HCCL + mmap weight startup once (~30–50s), evaluates each candidate on a fresh
    model instance with restored global monkey-patches in ~45–60s, and respawns cleanly on OOM/crash.
    """

    def __init__(
        self,
        *,
        work_root: Path,
        initial: Path,
        spec: TaskSpec,
        corpus: Path | None = None,
        task_path: Path | None = None,
    ) -> None:
        self.work_root = Path(work_root)
        self.initial = Path(initial)
        self.spec = spec
        self.corpus = corpus
        self.task_path = task_path
        self._proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None
        self._qdir: Path | None = None
        self._job_idx = 0
        self._gen = 0

    def _start(self) -> None:
        self.close()
        self._gen += 1
        self._job_idx = 0
        self._qdir = self.work_root / f"_resident_p{os.getpid()}_g{self._gen}"
        if self._qdir.exists():
            shutil.rmtree(self._qdir, ignore_errors=True)
        self._qdir.mkdir(parents=True, exist_ok=True)
        log_path = self._qdir / "worker.log"
        self._log_file = log_path.open("w", encoding="utf-8")
        cmd = [
            "torchrun", "--standalone", f"--nproc-per-node={self.spec.world_size}",
            "-m", "rsi_v3.harness",
            "--serve-queue", str(self._qdir),
            "--initial", str(self.initial),
            "--seed", str(self.spec.seed),
            "--batch", str(self.spec.batch),
            "--grad-accum", str(self.spec.grad_accum),
            "--seq", str(self.spec.seq),
            "--windows", str(self.spec.windows),
            "--steps", str(self.spec.steps),
            "--warmup", str(self.spec.warmup),
            "--dataset", str(self.spec.dataset),
        ]
        if self.task_path and Path(self.task_path).is_file():
            cmd.extend(["--task", str(self.task_path)])
        if self.corpus:
            cmd.extend(["--corpus", str(self.corpus)])
        t0 = time.monotonic()
        self._proc = subprocess.Popen(
            cmd,
            env=build_harness_env(self.spec.seed),
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ready = self._qdir / "ready.json"
        deadline = time.monotonic() + 360.0
        while not ready.is_file():
            if self._proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"resident harness exited during startup (rc={self._proc.returncode}): {tail}")
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError("resident harness startup exceeded 360s")
            time.sleep(0.25)
        print(f"[v3:pool] resident worker gen={self._gen} ready in {time.monotonic() - t0:.1f}s", flush=True)

    def run_job(
        self,
        *,
        code_path: Path,
        out_dir: Path,
        prefix_file: Path | None = None,
        dyn_profile_raw: Path | None = None,
        inline_dyn_profile_raw: Path | None = None,
        windows: int | None = None,
        microbench_scope: str | None = None,
        microbench_only: bool = False,
        run_probe: bool = False,
        timeout_s: int = 360,
    ) -> tuple[int, float, str, dict[str, Any] | None]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        assert self._qdir is not None and self._proc is not None
        idx = self._job_idx
        self._job_idx += 1
        payload: dict[str, Any] = {
            "code": str(code_path),
            "out": str(out_dir),
            "windows": int(windows if windows is not None else self.spec.windows),
        }
        if prefix_file and prefix_file.is_file():
            payload["prefix_file"] = str(prefix_file)
        if dyn_profile_raw is not None:
            payload["dyn_profile_raw"] = str(dyn_profile_raw)
        if inline_dyn_profile_raw is not None:
            payload["inline_dyn_profile_raw"] = str(inline_dyn_profile_raw)
        if microbench_scope:
            payload["microbench_scope"] = str(microbench_scope)
        if microbench_only:
            payload["microbench_only"] = True
        if run_probe:
            payload["run_probe"] = True

        t0 = time.monotonic()
        write_json(self._qdir / f"job{idx}.json", payload)
        done_path = self._qdir / f"done{idx}.json"
        deadline = t0 + timeout_s
        while not done_path.is_file():
            if self._proc.poll() is not None:
                dt = time.monotonic() - t0
                err = self._collect_error(out_dir)
                tail = (self._qdir / "worker.log").read_text(encoding="utf-8", errors="ignore")[-2400:]
                self.close()
                return 1, dt, tail, err
            if time.monotonic() > deadline:
                dt = time.monotonic() - t0
                self.close()
                return 124, dt, f"resident job timed out after {timeout_s}s", {
                    "kind": "timeout",
                    "message": f"harness exceeded {timeout_s}s",
                }
            time.sleep(0.2)

        dt = time.monotonic() - t0
        done = read_json(done_path)
        if done.get("fatal"):
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            self.close()
        if done.get("ok"):
            return 0, dt, "", None
        err = self._collect_error(out_dir)
        tail = (self._qdir / "worker.log").read_text(encoding="utf-8", errors="ignore")[-2400:]
        return 1, dt, tail, err

    def _collect_error(self, out_dir: Path) -> dict[str, Any] | None:
        for r in range(self.spec.world_size):
            ep = out_dir / f"error_rank{r}.json"
            if ep.is_file():
                return read_json(ep)
        return None

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                if self._qdir is not None:
                    try:
                        write_json(self._qdir / f"job{self._job_idx}.json", None)
                        self._proc.wait(timeout=10)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


def run_holdout_v3(
    out_dir: Path,
    *,
    base_code: Path,
    best_code: Path,
    initial_holdout: Path,
    spec: TaskSpec,
    corpus: Path | None = None,
    task_path: Path | None = None,
) -> dict[str, Any]:
    """Independent-seed AB/BA paired confirmation (Base1 -> Cand1 -> Cand2 -> Base2)."""
    hdir = Path(out_dir) / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    hold_spec = TaskSpec.from_dict({**spec.to_dict(), "seed": spec.holdout_seed, "windows": max(2, spec.windows)})
    pool = ResidentHarnessPool(
        work_root=hdir,
        initial=initial_holdout,
        spec=hold_spec,
        corpus=corpus,
        task_path=task_path,
    )
    legs = [("base1", base_code), ("cand1", best_code), ("cand2", best_code), ("base2", base_code)]
    evals: dict[str, Any] = {}
    ref_eval = None
    try:
        for tag, code_path in legs:
            ldir = hdir / tag
            rc, dt, tail, err = pool.run_job(code_path=code_path, out_dir=ldir, timeout_s=480)
            if rc != 0:
                raise RuntimeError(f"holdout leg {tag} failed ({err}): {tail[-600:]}")
            ev = evaluate_code_run(ldir, reference=ref_eval, world_size=hold_spec.world_size, spec=hold_spec)
            if tag == "base1":
                ref_eval = ev
            evals[tag] = ev
            print(
                f"[v3:holdout] {tag} PASS ({dt:.1f}s): ms={ev['metrics']['step_ms']:.2f} "
                f"mfu={ev['metrics']['mfu_pct']:.2f}% peak={ev['metrics']['peak_gib']:.2f}GiB",
                flush=True,
            )
    finally:
        pool.close()

    b1 = evals["base1"]["metrics"]["step_ms"]
    c1 = evals["cand1"]["metrics"]["step_ms"]
    c2 = evals["cand2"]["metrics"]["step_ms"]
    b2 = evals["base2"]["metrics"]["step_ms"]
    fwd_gain = (b1 / c1 - 1.0) * 100.0
    rev_gain = (b2 / c2 - 1.0) * 100.0
    combined = (((b1 + b2) / 2.0) / ((c1 + c2) / 2.0) - 1.0) * 100.0
    confirmed = bool(fwd_gain > 1.0 and rev_gain > 1.0 and combined > 2.0)
    confirm = {
        "version": "rsi-v3-holdout-abba",
        "seed": hold_spec.seed,
        "world_size": hold_spec.world_size,
        "batch": hold_spec.batch,
        "grad_accum": hold_spec.grad_accum,
        "seq": hold_spec.seq,
        "dataset": hold_spec.dataset,
        "base_code": str(base_code.name),
        "best_code": str(best_code.name),
        "base_step_ms": round((b1 + b2) / 2.0, 3),
        "cand_step_ms": round((c1 + c2) / 2.0, 3),
        "base_mfu_pct": round((evals["base1"]["metrics"]["mfu_pct"] + evals["base2"]["metrics"]["mfu_pct"]) / 2.0, 3),
        "cand_mfu_pct": round((evals["cand1"]["metrics"]["mfu_pct"] + evals["cand2"]["metrics"]["mfu_pct"]) / 2.0, 3),
        "forward_gain_pct": round(fwd_gain, 3),
        "reverse_gain_pct": round(rev_gain, 3),
        "combined_gain_pct": round(combined, 3),
        "confirmed": confirmed,
        "legs": {k: v["metrics"] for k, v in evals.items()},
        "cand_verdicts": evals["cand1"]["verdicts"],
    }
    write_json(out_dir / "confirmation.json", confirm)
    return confirm
