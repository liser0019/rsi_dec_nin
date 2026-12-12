#!/usr/bin/env python3
"""Host-side T01 search, correctness gates, paired measurement, and replay."""

import argparse
import datetime as dt
import difflib
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from experiment.contract import BASELINE, BATCH, SEQ, STEPS, VERSION, WARMUP, identity, validate

ROOT = Path(__file__).resolve().parent
BASE = validate(BASELINE)
TOKENIZER = ROOT / "assets/qwen3-tokenizer"
MODEL_SIZES = ("0.6B", "1.7B")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    Path(f.name).replace(path)


def read(path):
    return json.loads(path.read_text())


def image(tag):
    raw = subprocess.check_output(["docker", "image", "inspect", tag])
    record = json.loads(raw)[0]
    return {"id": record["Id"], "labels": record["Config"]["Labels"]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_match(reference, actual):
    for key in ("device", "torch", "nparams", "data_sha256", "metrics", "samples"):
        if reference[key] != actual[key]:
            if key in ("metrics", "samples"):
                for left, right in zip(reference[key], actual[key]):
                    if left != right:
                        fields = [field for field in left if left[field] != right.get(field)]
                        raise ValueError(f"{key} differs: {', '.join(fields)}")
            raise ValueError(f"{key} differs from the reference")


def scores(pairs):
    steady = statistics.median(p["steady"] for p in pairs)
    e2e = statistics.median(p["e2e"] for p in pairs)
    return {"steady": steady, "e2e": e2e, "score": steady**0.8 * e2e**0.2}


class Campaign:
    recipe_identity = staticmethod(identity)
    worker_env = ()
    gpu_timeout = 240

    def __init__(self, folder, rounds, model_size=None):
        self.path = folder
        self.code = folder / "code"
        self.state_path = folder / "campaign.json"
        if self.state_path.exists():
            self.state = read(self.state_path)
            if self.state["rounds"] != rounds:
                raise ValueError("Resume with the same round budget")
            if model_size is not None and model_size != self.state.get("model_size", "0.6B"):
                raise ValueError("Resume with the same model size")
        else:
            model_size = model_size or "0.6B"
            if model_size not in MODEL_SIZES:
                raise ValueError(f"Unsupported model size: {model_size}")
            self.code.mkdir(parents=True, exist_ok=True)
            for name in ("worker.py", "contract.py", "propose.py"):
                shutil.copyfile(ROOT / "experiment" / name, self.code / name)
            shutil.copyfile(__file__, folder / "controller.py")
            manifest = read(TOKENIZER / "manifest.json")
            task = VERSION if model_size == "0.6B" else f"T01-qwen3-{model_size.lower()}-v1"
            if (BATCH, SEQ) != (2, 512):
                # A different batch size or sequence length is a different task.
                task += f"-b{BATCH}xs{SEQ}"
            self.state = dict(
                id=folder.name,
                task=task,
                model_size=model_size,
                rounds=rounds,
                phase="初始化",
                nodes=[],
                aa=[],
                steps=STEPS,
                warmup=WARMUP,
                batch=BATCH,
                seq=SEQ,
                tokenizer=manifest,
                code_sha256={p.name: sha(p) for p in self.code.glob("*.py")},
                controller_sha256=sha(Path(__file__)),
                agent=image("pretrain-infra/agent:local"),
                evaluator=image("pretrain-infra/evaluator:local"),
            )
        for name, digest in self.state["tokenizer"]["sha256"].items():
            if sha(TOKENIZER / name) != digest:
                raise ValueError(f"Changed tokenizer asset: {name}")
        if any(sha(self.code / name) != digest for name, digest in self.state["code_sha256"].items()):
            raise ValueError("Campaign runtime source has changed")
        # Original 0.6B snapshots use the same evaluation contract and did
        # not record model_size. Their frozen worker still handles replay.
        original_controller = "ba084225865663a7bf7bd73bed41131d2c693d1e9c0f2a169ef58d59d3b2202a"
        legacy = self.state["controller_sha256"] in (
            original_controller,
            "e5037f247d5649ffc93fc3b9e26f05f91c0ecbacb858f1739a7315a62a353ef6",
        )
        if sha(folder / "controller.py") != self.state["controller_sha256"]:
            raise ValueError("Archived controller has changed")
        if (not legacy and self.state["controller_sha256"] != sha(Path(__file__))) or sha(
            self.code / "contract.py"
        ) != sha(ROOT / "experiment/contract.py"):
            raise ValueError("Use a new campaign after changing the controller or contract")
        self.model_size = self.state.get("model_size", "0.6B")
        if (self.state.get("batch"), self.state.get("seq")) != (BATCH, SEQ):
            shape = f"{self.state.get('batch')}x{self.state.get('seq')}"
            raise ValueError(
                f"this experiment was run with T01_SHAPE={shape}; continue it with the same setting"
            )
        self.publish()

    def publish(self, phase=None):
        if phase is not None:
            self.state["phase"] = phase
        self.state["updated"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        write(self.state_path, self.state)
        write(ROOT / "site/data.json", self.state)

    def trial(self, name, recipe, mode="time", holdout=False, folder=None):
        out = self.path / "trials" / (folder or name)
        out.mkdir(parents=True, exist_ok=True)
        finished = out / f"{mode}-accepted.json"
        if finished.exists():
            previous = read(finished)
            if previous["recipe_hash"] != self.recipe_identity(recipe) or previous["holdout"] != holdout:
                raise ValueError("Cached trial identity mismatch")
            return previous
        write(out / "recipe.json", recipe)
        if os.environ.get("T01_IMPL") == "3":
            # T03 layers hooks on the incumbent's T02 plan; persist it alongside.
            base = getattr(self, "anchor_base_plan", None)
            if base is not None:
                write(out / "base_plan.json", base)
        container = "pretrain-run-" + uuid.uuid4().hex[:16]
        cmd = [
            "docker",
            "run",
            "--name",
            container,
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--device",
            "nvidia.com/gpu=0",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--shm-size",
            "1g",
            # exec on /tmp: Triton compiles GPU kernels to .so files there and must
            # be able to map them. The sandbox otherwise stays read-only.
            "--tmpfs",
            "/tmp:rw,exec,nosuid,nodev,mode=1777,size=3g",
            "-e",
            "TRITON_CACHE_DIR=/tmp/triton",
            "-e",
            "HOME=/tmp",
            "-e",
            f"T01_MODEL={self.model_size}",
            "-e",
            f"T01_SHAPE={BATCH}x{SEQ}",
            *self.worker_env,
            "-v",
            f"{self.code}:/lab:ro",
            "-v",
            f"{TOKENIZER}:/tokenizer:ro",
            "-v",
            f"{out}:/out",
            self.state["evaluator"]["id"],
            "python",
            "/lab/worker.py",
            "--mode",
            mode,
        ]
        if holdout:
            cmd.append("--holdout")
        print(f"{self.path.name} | {name} | {mode}", flush=True)
        then = time.perf_counter()
        try:
            with (out / f"{mode}.log").open("w") as log:
                subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, timeout=self.gpu_timeout, check=True
                )
        except BaseException:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
            raise
        duration = time.perf_counter() - then
        result = read(out / f"{mode}.json")
        if "model_size" in self.state and result.get("model") != f"Qwen3-{self.model_size}":
            raise ValueError("Training model does not match campaign")
        result.update(e2e_seconds=duration, holdout=holdout, artifact=f"trials/{out.name}/{mode}.json")
        first = 4 if mode == "resume" else 1
        last = {"time": STEPS, "audit": 6, "save": 3, "resume": 6, "profile": 6}[mode]
        steps = list(range(first, last + 1))
        if (
            result["recipe_hash"] != self.recipe_identity(recipe)
            or [m["step"] for m in result["metrics"]] != steps
        ):
            raise ValueError("Incorrect recipe or optimizer update count")
        if any(
            m["tokens"] != m["step"] * BATCH * SEQ or not math.isfinite(m["loss"] + m["grad_norm"])
            for m in result["metrics"]
        ):
            raise ValueError("Incorrect token count or nonfinite training trajectory")
        if mode in ("audit", "save", "resume") and len(result["samples"]) != len(steps):
            raise ValueError("Missing gradient/AdamW samples")
        if mode == "time" and not 0 < result["steady_seconds"] < duration:
            raise ValueError("Invalid synchronized timing boundary")
        write(finished, result)
        return result

    def pair(self, name, recipe, reverse):
        outputs = {}
        for side in ("CB" if reverse else "BC"):
            outputs[side] = self.trial(f"{name}-{side}", BASE if side == "B" else recipe)
        b, c = outputs["B"], outputs["C"]
        require_match(b, c)
        return dict(
            order="CB" if reverse else "BC",
            steady=b["steady_seconds"] / c["steady_seconds"],
            e2e=b["e2e_seconds"] / c["e2e_seconds"],
            b_seconds=b["steady_seconds"],
            c_seconds=c["steady_seconds"],
            b_e2e=b["e2e_seconds"],
            c_e2e=c["e2e_seconds"],
            b_artifact=b["artifact"],
            c_artifact=c["artifact"],
            peak_gib=c["peak_bytes"] / 2**30,
        )

    def propose(self, index):
        history = [
            {key: row.get(key) for key in ("id", "parent", "hypothesis", "recipe", "scout", "feedback")}
            for row in self.state["nodes"]
        ]
        raw = self.path / f"proposal-{index}.json"
        if raw.exists():
            return read(raw)
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,mode=1777,size=1g",
            "-e",
            f"T01_MODEL={self.model_size}",
            "-e",
            f"T01_SHAPE={BATCH}x{SEQ}",
            "-v",
            f"{self.code}:/lab:ro",
            "-v",
            f"{self.model_file}:/run/secrets/model_config:ro",
            self.state["agent"]["id"],
            "python",
            "/lab/propose.py",
        ]
        proc = subprocess.run(cmd, input=json.dumps(history), text=True, capture_output=True, timeout=120)
        if proc.returncode:
            raise RuntimeError(f"Model client failed: {proc.stderr.strip().splitlines()[-1:]}")
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        write(raw, data)
        return data

    def explore(self, ref, index):
        row = {"id": f"n{index:02d}", "status": "rejected", "scout": None}
        # A failed API call isn't an optimization step. Large campaigns can
        # resume the same round if the external service remains unavailable.
        msg = None
        if self.state["rounds"] >= 20:
            try:
                msg = self.propose(index)
            except (RuntimeError, subprocess.TimeoutExpired):
                msg = self.propose(index)
        try:
            if msg is None:
                msg = self.propose(index)
            payload = msg["proposal"]
            candidate = validate(payload["recipe"])
            parent = next(x for x in self.state["nodes"] if x["id"] == msg["parent"])
            row.update(
                parent=parent["id"],
                recipe=candidate,
                model=msg["model"],
                api_tokens=msg["usage"],
                hypothesis=str(payload["hypothesis"])[:800],
                hash=identity(candidate),
            )
            before = json.dumps(parent["recipe"], indent=2, sort_keys=True).splitlines(keepends=True)
            after = json.dumps(candidate, indent=2, sort_keys=True).splitlines(keepends=True)
            row["diff"] = "".join(
                difflib.unified_diff(before, after, fromfile=parent["id"], tofile=row["id"])
            )
            if any(x.get("hash") == row["hash"] for x in self.state["nodes"]):
                raise ValueError("Duplicate implementation")
            actual = self.trial(f"{row['id']}-audit", candidate, "audit")
            require_match(ref, actual)
            row["audit"] = actual["artifact"]
            pair = self.pair(f"{row['id']}-scout", candidate, reverse=index % 2 == 0)
            row.update(
                status="scout",
                scout=scores([pair])["score"],
                pair=pair,
                feedback="开发集校验通过；单对测速，尚未复验",
            )
        except (
            ValueError,
            SyntaxError,
            KeyError,
            StopIteration,
            RuntimeError,
            subprocess.SubprocessError,
        ) as exc:
            row["feedback"] = (
                str(exc)[:500]
                if not isinstance(exc, subprocess.SubprocessError)
                else "GPU run failed; see per-trial log"
            )
        self.state["nodes"].append(row)
        self.publish()

    def run(self):
        self.publish("基线与 A/A 校准")
        ref = self.trial("baseline-audit", BASE, "audit")
        self.state.update(
            device=ref["device"],
            nparams=ref["nparams"],
            torch=ref["torch"],
            dataset_sha256=ref["data_sha256"],
            reference_curve=ref["metrics"],
        )
        if not self.state["nodes"]:
            self.state["nodes"].append(
                dict(
                    id="baseline",
                    recipe=BASE,
                    hash=identity(BASE),
                    scout=1.0,
                    hypothesis="TorchTitan 标准 CE · selective AC · fused AdamW",
                    status="baseline",
                )
            )
        for index in range(len(self.state["aa"]), 4):
            self.state["aa"].append(self.pair(f"AA-{index+1}", BASE, index % 2 == 1))
            self.publish()
        self.state["noise"] = max(0.02, max(abs(scores([p])["score"] - 1) for p in self.state["aa"]))
        for index in range(len(self.state["nodes"]), self.state["rounds"] + 1):
            self.publish(f"外部模型与 GB10 迭代 {index}/{self.state['rounds']}")
            self.explore(ref, index)
        finalists = sorted(
            (r for r in self.state["nodes"] if r["status"] in ("scout", "verified", "inconclusive")),
            key=lambda r: r["scout"],
            reverse=True,
        )
        if finalists:
            row = finalists[0]
            candidate = row["recipe"]
            self.publish(f"独立复验 {row['id']}")
            try:
                pairs = [self.pair(f"final-{i+1}", candidate, i % 2 == 1) for i in range(4)]
                final = scores(pairs)
                row.update(formal=final, pairs=pairs)
                hold = self.trial("hold-baseline", BASE, "audit", True)
                test = self.trial("hold-candidate", candidate, "audit", True)
                require_match(hold, test)
                row["holdout"] = True
                part1 = self.trial("before-restart", candidate, "save", True, "hold-restart")
                part2 = self.trial("after-restart", candidate, "resume", True, "hold-restart")
                stitched = {
                    **part2,
                    "metrics": part1["metrics"] + part2["metrics"],
                    "samples": part1["samples"] + part2["samples"],
                }
                require_match(hold, stitched)
                row.update(
                    resume=True,
                    status="verified" if final["score"] > 1 + self.state["noise"] else "inconclusive",
                )
                row["feedback"] = "留出数据、跨进程续训、四对复验通过；" + (
                    "加速超过 A/A 门槛" if row["status"] == "verified" else "收益未超过 A/A 门槛"
                )
            except ValueError as exc:
                row.update(status="rejected", feedback=f"正式复验失败：{exc}")
        self.publish("已完成")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5, choices=range(1, 31))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--model-size", choices=MODEL_SIZES)
    parser.add_argument("--model-file", type=Path, default=ROOT.parent / "我的ai信息.md")
    args = parser.parse_args()
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with (runs / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = args.resume.resolve() if args.resume else Path(tempfile.mkdtemp(prefix="t01-", dir=runs))
        campaign = Campaign(folder, args.rounds, args.model_size)
        campaign.model_file = args.model_file.resolve(strict=True)
        try:
            campaign.run()
        except BaseException as exc:
            campaign.publish(f"已中断：{type(exc).__name__}")
            raise


if __name__ == "__main__":
    main()
