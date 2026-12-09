"""Serve the local dashboard and attach the most recent trusted worker progress."""

import argparse
import datetime as dt
import fcntl
import functools
import json
import os
import re
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
PAIR_NAMES = {
    "AA": "基线 A/A 校准",
    "final": "最优候选对原版",
    "parent-comparison": "最优候选对父代",
    "budget5-baseline": "前 5 轮首选对原版",
    "budget20-vs-5": "20 轮首选对前 5 轮首选",
}
TRIAL_NAMES = {
    "negative-missing-log-softmax": "错误实现拦截测试",
    "baseline-audit": "原版数值审计",
    "hold-baseline": "原版留出数据检查",
    "hold-candidate": "最优候选留出数据检查",
    "hold-restart": "最优候选断点续训",
    "budget5-hold-candidate": "前 5 轮首选留出数据检查",
    "budget5-restart": "前 5 轮首选断点续训",
}


def trial_label(name):
    if name == "profile-incumbent":
        return "阶段起点性能采样（不计分）"
    if name.startswith("gate-"):
        return "相对阶段起点复验 " + name.removeprefix("gate-")
    if name.startswith("control-direct-"):
        return "两种搜索方式同卡对跑 " + name.removeprefix("control-direct-")
    parts = name.rsplit("-", 2)
    if len(parts) == 3 and parts[0] in PAIR_NAMES and parts[1].isdigit():
        return f"{PAIR_NAMES[parts[0]]} · 第 {parts[1]}/4 对 · {parts[2]} 侧"
    return TRIAL_NAMES.get(name, name)


def live_data():
    state = json.loads((SITE / "data.json").read_text())
    if state.get("verification"):
        return state
    run_id = state["id"]
    if not re.fullmatch(r"t01-[a-zA-Z0-9_-]+", run_id):
        return state
    run = ROOT / "runs" / run_id
    if state["phase"] == "已完成":
        state["phase"] = (
            "搜索已结束，正在独立复核"
            if not (run / "verification.json").exists()
            else "复核已结束，正在导出报告"
        )
    logs = (run / "trials").glob("*/*.log")
    latest = max(logs, key=lambda p: p.stat().st_mtime_ns, default=None)
    if latest is None:
        return state
    with latest.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 12000))
        tail = re.sub(rb"\x1b\[[0-9;]*m", b"", stream.read())
    updated = dt.datetime.fromtimestamp(latest.stat().st_mtime).astimezone()
    completed = latest.with_name(latest.stem + "-accepted.json").is_file()
    steps = re.findall(rb"\bstep:\s*(\d+)\b", tail)
    total = {"time": state["steps"], "audit": 6, "save": 3, "resume": 6}.get(latest.stem)
    label = trial_label(latest.parent.name)
    if completed:
        detail = "这次运行已结束"
    elif b"Traceback (most recent call last)" in tail:
        detail = "日志记录到错误"
    elif steps and total:
        detail = f"训练步 {int(steps[-1])}/{total}"
    else:
        detail = "尚无训练步日志"
    # Also works with an already-open page that only knows phase and updated.
    state["phase"] += f" ｜ 最近任务：{label}，{detail}"
    state["updated"] = max(dt.datetime.fromisoformat(state["updated"]), updated).isoformat(timespec="seconds")
    return state


class Dashboard(SimpleHTTPRequestHandler):
    def json_response(self, status, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != "/continue":
            return self.json_response(404, {"error": "没有该操作"})
        port = self.server.server_port
        host = self.headers.get("Host")
        if (
            host not in (f"127.0.0.1:{port}", f"localhost:{port}")
            or self.headers.get("Origin") != f"http://{host}"
            or self.headers.get("X-Pretrain-Action") != "continue"
            or self.headers.get_content_type() != "application/json"
        ):
            return self.json_response(403, {"error": "仅支持从本机实验台发起操作"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512:
                raise ValueError("请求长度无效")
            self.connection.settimeout(5)
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict) or set(request) != {"source", "add", "control_rounds"}:
                raise ValueError("请求字段无效")
            source, count, controls = (request[k] for k in ("source", "add", "control_rounds"))
            if not isinstance(source, str) or not re.fullmatch(r"t01-[a-zA-Z0-9_-]{1,100}", source):
                raise ValueError("实验编号无效")
            if (
                type(count) is not int
                or not 1 <= count <= 30
                or type(controls) is not int
                or not 1 <= controls <= 10
            ):
                raise ValueError("追加轮数或对照预算无效")
            from stages import RUNS, stage_name

            parent = RUNS / source
            if parent.is_symlink() or not (parent / "report.html").is_file():
                raise ValueError("原实验尚未归档")
            data = json.loads((parent / "campaign.json").read_text())
            if data["id"] != source or data["phase"] != "已完成":
                raise ValueError("原实验尚未完成")
            target = stage_name(parent, len(data["nodes"]) - 1 + count)
            with (RUNS / ".campaign.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                existing = RUNS / target / "campaign.json"
                if existing.exists():
                    prior = json.loads(existing.read_text())
                    if prior["stage"]["comparison_rounds"] != controls:
                        raise ValueError("已有同编号阶段；请使用原来的对照预算")
                    if (RUNS / target / "report.html").exists() and prior["phase"] == "已完成":
                        return self.json_response(
                            200, {"id": target, "message": "该追加阶段已经完成", "url": f"/?run={target}"}
                        )
                with (RUNS / (target + ".log")).open("a") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(ROOT / "stages.py"),
                            "--from",
                            source,
                            "--add",
                            str(count),
                            "--control-rounds",
                            str(controls),
                        ],
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "PRETRAIN_LOCK_FD": str(lock.fileno())},
                        pass_fds=(lock.fileno(),),
                        start_new_session=True,
                    )
                threading.Thread(target=process.wait, daemon=True).start()
            return self.json_response(202, {"id": target, "message": "已提交，正在准备阶段快照", "url": "/"})
        except BlockingIOError:
            return self.json_response(409, {"error": "GPU 已有实验在运行；不会重复启动"})
        except (ValueError, KeyError, OSError) as exc:
            return self.json_response(400, {"error": str(exc)[:200]})

    def end_headers(self):
        # Browsers heuristically cache pages that carry Last-Modified but no
        # Cache-Control, so an updated dashboard would keep showing the old page.
        # Never cache anything served here; the page is tiny and re-fetched often.
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path != "/data.json":
            return super().do_GET()
        try:
            source = parse_qs(url.query).get("run")
            if source:
                if len(source) != 1 or not re.fullmatch(r"t01-[a-zA-Z0-9_-]{1,100}", source[0]):
                    return self.json_response(400, {"error": "实验编号无效"})
                parent = ROOT / "runs" / source[0]
                if parent.is_symlink() or not (parent / "report.html").is_file():
                    return self.json_response(404, {"error": "未找到已归档实验"})
                state = json.loads((parent / "campaign.json").read_text())
                state["verification"] = json.loads((parent / "verification.json").read_text())
            else:
                state = live_data()
        except (OSError, ValueError, KeyError):
            return self.send_error(503, "Experiment progress unavailable")
        self.json_response(200, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = functools.partial(Dashboard, directory=str(SITE))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server.serve_forever()
