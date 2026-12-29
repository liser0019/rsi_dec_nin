"""Pure data-driven, static-parsed RSI iteration acceptance report generator.

Parses campaign JSON artifacts directly (zero hardcoded prose, zero marketing copy, zero CDN):
  - Single campaign: `python3 -m rsi_v2.report_v2 --campaign <dir> --out <report.html>`
  - Auto-discover all campaigns under a directory: `python3 -m rsi_v2.report_v2 --scan <dir> --out <report.html>`

Supports any number of iterations (6, 10, 20, 50+ rounds) and automatically renders:
  1. 验收概览: 4 objective KPI cards + Round-vs-Performance line chart (MFU / tok/s / step_ms) + factual summary
  2. 逐轮明细: Filterable table of all rounds with auto-computed config diffs, expandable row details, and profiler splits
  3. 复测与收敛: Independent AB/BA holdout table + long-horizon (e.g. 200-step) Loss alignment curve & parameter metrics
"""
from __future__ import annotations

import argparse
import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rsi_v2.space import NATIVE_V2, compact_summary, normalize


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _diff_fields(parent_prog: dict[str, Any], child_prog: dict[str, Any]) -> list[str]:
    """Return concise factual parameter diffs relative to parent (pure data, zero prose)."""
    p = normalize(parent_prog)
    c = normalize(child_prog)
    out: list[str] = []
    if p["f"] != c["f"]:
        out.append(f"f={c['f']}")
    if p["b"] != c["b"]:
        out.append(f"b={c['b']}")
    for k in (
        "retain", "sum", "opt", "chunks", "attn", "rms", "add_rms",
        "rope", "swiglu", "fused_gate_up", "ce_mode", "recompute", "fast_clip", "mlp_patch",
    ):
        if p.get(k) != c.get(k):
            out.append(f"{k}:{p.get(k)}→{c.get(k)}")
    return out


def parse_campaign_dir(camp_dir: Path) -> dict[str, Any] | None:
    """Statically parse one RSI campaign folder into normalized report JSON."""
    camp_path = camp_dir / "campaign_v2.json"
    camp = _read_json(camp_path)
    if not camp:
        return None

    history = camp.get("history") or []
    logs = camp.get("logs") or []
    if not history:
        return None

    by_id = {r["id"]: r for r in history}
    log_by_round = {f"r{int(lg['round']):02d}": lg for lg in logs}

    native = by_id.get("native") or history[0]
    base_m = native.get("metrics") or {}
    base_ms = float(base_m.get("step_ms", 0.0))
    base_mfu = float(base_m.get("mfu_pct", 0.0))

    dyn_profiles = list(camp.get("dynamic_profiles") or [])
    dyn_by_round = {dp.get("captured_at_round"): dp for dp in dyn_profiles if dp.get("captured_at_round")}

    rounds: list[dict[str, Any]] = []
    best_score = 1.0
    best_mfu = base_mfu
    total_tokens = 0
    total_calls = 0
    total_rejected = 0

    for idx, row in enumerate(history):
        rid = row["id"]
        prog = normalize(row["program"])
        m = row.get("metrics") or {}
        sc = row.get("score")
        ok = bool(row.get("ok", sc is not None))
        lg = log_by_round.get(rid) or {}
        prop = lg.get("proposal") or {}
        attempts = prop.get("attempts") or []
        r_tokens = sum(int((a.get("usage") or {}).get("total_tokens", 0)) for a in attempts)
        r_rej = sum(1 for a in attempts if "rejected" in a)
        total_tokens += r_tokens
        total_calls += len(attempts)
        total_rejected += r_rej

        parent_id = row.get("parent") or prop.get("parent") or ("—" if rid == "native" else "native")
        parent_prog = (by_id.get(parent_id) or native).get("program", NATIVE_V2)
        diffs = [] if rid == "native" else _diff_fields(parent_prog, prog)

        mfu = float(m["mfu_pct"]) if "mfu_pct" in m else None
        step_ms = float(m["step_ms"]) if "step_ms" in m else None
        p95_ms = float(m["p95_ms"]) if "p95_ms" in m else None
        tok_s = float(m["tokens_s"]) if "tokens_s" in m else None
        peak_gib = float(m["peak_gib"]) if "peak_gib" in m else None
        res_gib = float(m["reserved_gib"]) if m.get("reserved_gib") else None

        fb = row.get("feedback") or ""
        finfo = row.get("failure") or {}
        is_best = False
        if rid == "native":
            status = "baseline"
        elif step_ms is not None and base_ms > 0 and step_ms > base_ms * 1.8:
            status = "outlier"
        elif sc is None:
            status = "oom" if (finfo.get("kind") == "npu_oom" or fb == "runtime_error") else "failed"
        elif not ok:
            status = "p95_warn" if fb == "p95_regression" else "failed"
        else:
            if float(sc) > best_score:
                best_score = float(sc)
                if mfu is not None:
                    best_mfu = max(best_mfu, mfu)
                is_best = True
                status = "improved"
            else:
                status = "passed"

        rounds.append({
            "index": idx,
            "id": rid,
            "status": status,
            "is_best": is_best,
            "tier": row.get("tier") or ("L1" if rid == "native" and prog["ce_mode"] == "eager" else "L2"),
            "parent": parent_id,
            "mode": prop.get("mode") or ("baseline" if rid == "native" else ""),
            "thinking": bool(prop.get("thinking_enabled", False)),
            "hypothesis": (prop.get("hypothesis") or "").strip(),
            "diffs": diffs,
            "compact_cfg": compact_summary(prog),
            "score": round(float(sc), 5) if sc is not None else None,
            "gain_pct": round((float(sc) - 1.0) * 100.0, 2) if sc is not None else None,
            "mfu_pct": round(mfu, 2) if mfu is not None else None,
            "frontier_mfu": round(best_mfu, 2),
            "step_ms": round(step_ms, 2) if step_ms is not None else None,
            "p95_ms": round(p95_ms, 2) if p95_ms is not None else None,
            "tokens_s": round(tok_s, 1) if tok_s is not None else None,
            "peak_gib": round(peak_gib, 2) if peak_gib is not None else None,
            "reserved_gib": round(res_gib, 2) if res_gib is not None else None,
            "stage_ms": m.get("stage_ms") or {},
            "tokens_used": r_tokens,
            "feedback": fb,
            "failure": finfo,
            "dyn_profiled": rid in dyn_by_round,
        })

    valid = [r for r in rounds if r["id"] != "native" and r["status"] in ("improved", "passed")]
    winner = max(valid, key=lambda r: r["score"]) if valid else rounds[0]

    # Auto-discover confirmation.json & long_converge.json inside camp_dir
    confirm = camp.get("holdout_confirmation") or _read_json(camp_dir / "confirmation.json") or _read_json(camp_dir / "holdout" / "confirmation.json")
    long_conv = _read_json(camp_dir / "long_converge.json")

    # Auto-parse dynamic profiler entries if present
    profiles = []
    for dp in dyn_profiles:
        ws = dp.get("wall_shares_pct") or {}
        if ws:
            profiles.append({
                "round": dp.get("captured_at_round", ""),
                "mfu_pct": dp.get("captured_mfu_pct"),
                "computing": round(float(ws.get("computing_pct", 0)), 2),
                "comm": round(float(ws.get("unoverlapped_comm_pct", 0)), 2),
                "free": round(float(ws.get("free_host_bubble_pct", 0)), 2),
                "top_ops": (dp.get("top_ops_ms") or [])[:5],
            })

    cfg = camp.get("config") or {}
    return {
        "id": camp_dir.name,
        "path": str(camp_dir),
        "config": {
            "rounds": max(0, len(rounds) - 1),
            "batch": cfg.get("batch", 1),
            "grad_accum": cfg.get("grad_accum", 1),
            "seq": cfg.get("seq", 2048),
            "dataset": cfg.get("dataset", "unknown"),
            "model": cfg.get("fast_model", "unknown"),
            "mem_limit_gib": float(cfg.get("memory_limit_gib", 91.75)),
            "allow_l2": bool(cfg.get("allow_l2", True)),
        },
        "base": rounds[0],
        "winner": winner,
        "rounds": rounds,
        "stats": {
            "total_rounds": max(0, len(rounds) - 1),
            "passed": len(valid),
            "improved": sum(1 for r in rounds if r["status"] == "improved"),
            "failed_or_oom": sum(1 for r in rounds if r["status"] in ("failed", "oom", "outlier", "p95_warn")),
            "total_tokens": total_tokens,
            "total_calls": total_calls,
            "total_rejected": total_rejected,
        },
        "profiles": profiles,
        "meta_evolution": camp.get("meta_evolution") or [],
        "confirmation": confirm,
        "long_converge": long_conv,
    }


def discover_campaigns(scan_root: Path) -> list[dict[str, Any]]:
    """Auto-discover every directory containing campaign_v2.json under scan_root."""
    found: list[dict[str, Any]] = []
    for cfile in sorted(scan_root.rglob("campaign_v2.json")):
        parsed = parse_campaign_dir(cfile.parent)
        if parsed:
            found.append(parsed)
    # Sort descending by best MFU so highest-performing campaign opens first
    found.sort(key=lambda c: float((c["winner"] or {}).get("mfu_pct") or 0.0), reverse=True)
    return found


def render_html(campaigns: list[dict[str, Any]]) -> str:
    payload = json.dumps({"campaigns": campaigns}, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__REPORT_DATA__", payload)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RSI 迭代验收报告</title>
<style>
:root{
  --bg:#f8fafc;--card:#ffffff;--soft:#f1f5f9;--line:#e2e8f0;
  --ink:#0f172a;--ink2:#334155;--muted:#64748b;--faint:#94a3b8;
  --red:#c8102e;--red-bg:#fff1f2;--red-line:#fecdd3;
  --green:#059669;--green-bg:#ecfdf5;--green-line:#a7f3d0;
  --blue:#2563eb;--amber:#d97706;--amber-bg:#fffbeb;
  --mono:ui-monospace,'SFMono-Regular',Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.6 -apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
.page{max-width:1100px;margin:0 auto;padding:28px 24px 64px}

header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;padding-bottom:18px;border-bottom:1px solid var(--line)}
.kicker{font:700 12px var(--mono);letter-spacing:.08em;color:var(--muted);text-transform:uppercase;margin-bottom:4px}
h1{margin:0;font-size:clamp(22px,3vw,28px);font-weight:800;letter-spacing:-.02em}
.meta{margin:6px 0 0;font-size:13.5px;color:var(--muted)}
select.pick{appearance:none;background:var(--card) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2.5'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 12px center;border:1px solid #cbd5e1;border-radius:10px;padding:8px 34px 8px 13px;font:600 13px var(--mono);color:var(--ink2);cursor:pointer}

.nav{display:flex;gap:6px;margin:20px 0 22px;background:var(--soft);padding:4px;border-radius:12px;width:fit-content}
.nav button{border:0;background:transparent;color:var(--muted);padding:9px 20px;border-radius:9px;font:700 14px inherit;cursor:pointer}
.nav button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 4px rgba(15,23,42,.08)}

.view{display:none}.view.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:24px 26px;margin-bottom:18px;box-shadow:0 1px 2px rgba(15,23,42,.03)}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.card h2{margin:0;font-size:17px;font-weight:750}
.sub{margin:3px 0 0;font-size:13px;color:var(--muted)}

/* 4 Clean KPI Cards */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px}
.kpi-lbl{font-size:13px;font-weight:600;color:var(--muted)}
.kpi-val{font:800 30px var(--mono);letter-spacing:-.02em;margin:6px 0 4px;color:var(--ink)}
.kpi-val small{font-size:14px;font-weight:600;color:var(--muted);margin-left:3px}
.kpi-sub{font-size:12.5px;color:var(--muted)}
.delta{display:inline-block;padding:1px 7px;border-radius:999px;font:700 11.5px var(--mono);background:var(--green-bg);color:var(--green);margin-left:4px}
.delta.warn{background:var(--amber-bg);color:var(--amber)}

/* Segmented Metric Switch */
.seg{display:inline-flex;background:var(--soft);border-radius:9px;padding:3px}
.seg button{border:0;background:transparent;color:var(--muted);padding:5px 12px;border-radius:7px;font:650 12.5px inherit;cursor:pointer}
.seg button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.07)}

.svg-box svg{display:block;width:100%;height:auto}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12.5px;color:var(--muted);margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}
.leg-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}

/* Factual Summary Grid */
.facts{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.fact{background:var(--soft);border-radius:11px;padding:12px 14px}
.fact span{display:block;font-size:12px;color:var(--muted)}
.fact strong{display:block;font:750 15px var(--mono);color:var(--ink);margin-top:3px}
.cfg-line{margin-top:14px;background:var(--soft);border-radius:10px;padding:10px 14px;font:12.5px/1.5 var(--mono);color:var(--ink2);word-break:break-word}

/* Tab 2: Clean Round Table */
.flt{display:flex;gap:6px;flex-wrap:wrap}
.flt button{border:1px solid var(--line);background:var(--card);color:var(--muted);padding:5px 12px;border-radius:999px;font:600 12.5px inherit;cursor:pointer}
.flt button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.tbl-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{text-align:left;font-size:12px;font-weight:700;color:var(--muted);padding:10px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:11px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th.num,td.num{text-align:right;font-family:var(--mono);white-space:nowrap}
tr.data-row{cursor:pointer}
tr.data-row:hover{background:#f8fafc}
tr.data-row.open{background:var(--red-bg)}
tr.detail-row td{background:var(--soft);padding:14px 16px;font-size:13px;color:var(--ink2)}
.diff-tag{display:inline-block;margin:1px 4px 1px 0;padding:1px 7px;border-radius:6px;font:600 11.5px var(--mono);background:var(--soft);color:var(--ink2)}
.st{display:inline-block;padding:2px 8px;border-radius:999px;font:700 11.5px inherit;white-space:nowrap}
.st-imp{background:var(--red-bg);color:var(--red)}
.st-ok{background:var(--green-bg);color:var(--green)}
.st-warn{background:var(--amber-bg);color:var(--amber)}
.st-base{background:var(--soft);color:var(--muted)}

/* Profiler Bars */
.pbar-row{margin:12px 0}
.pbar-top{display:flex;justify-content:space-between;font-size:13px;font-weight:650;margin-bottom:6px}
.pbar{height:24px;border-radius:8px;overflow:hidden;display:flex;background:var(--soft)}
.pseg{height:100%;display:flex;align-items:center;justify-content:center;color:#fff;font:700 11.5px var(--mono);white-space:nowrap}

/* Tab 3: Verification */
.v-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.v-box{background:var(--soft);border-radius:12px;padding:14px 16px}
.v-box span{font-size:12px;color:var(--muted);display:block}
.v-box strong{font:800 22px var(--mono);color:var(--ink);display:block;margin-top:4px}
.v-box em{font-style:normal;font-size:12px;color:var(--muted)}
.empty{padding:24px;text-align:center;color:var(--muted);background:var(--soft);border-radius:12px;font-size:13.5px}

.tip{position:fixed;pointer-events:none;background:rgba(15,23,42,.94);color:#fff;padding:8px 11px;border-radius:8px;font:12px/1.5 var(--mono);display:none;z-index:99;max-width:300px}

@media(max-width:900px){.kpis,.facts,.v-grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:560px){.kpis,.facts,.v-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="page">
  <header>
    <div>
      <div class="kicker">RSI Iteration Acceptance Report</div>
      <h1 id="title">RSI 迭代验收报告</h1>
      <p class="meta" id="metaLine"></p>
    </div>
    <select class="pick" id="campPick" aria-label="切换实验记录"></select>
  </header>

  <nav class="nav" role="tablist">
    <button class="on" data-tab="overview" type="button">验收概览</button>
    <button data-tab="rounds" type="button">逐轮明细</button>
    <button data-tab="verify" type="button">复测与收敛</button>
  </nav>

  <!-- TAB 1: ACCEPTANCE OVERVIEW + ROUND-PERFORMANCE LINE CHART -->
  <section class="view on" id="tab-overview">
    <div class="kpis" id="kpiRow"></div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2>轮次 – 性能迭代曲线</h2>
          <p class="sub">灰虚线为每轮实测值，红实线为累计最优前沿；悬停查看数值，点击节点定位至逐轮明细</p>
        </div>
        <div class="seg" id="metricSeg">
          <button class="on" data-m="mfu" type="button">MFU (%)</button>
          <button data-m="tok" type="button">吞吐 (tok/s)</button>
          <button data-m="ms" type="button">步时 (ms)</button>
        </div>
      </div>
      <div class="svg-box" id="lineChart"></div>
      <div class="legend">
        <span><span class="leg-dot" style="background:var(--red)"></span>累计最优前沿</span>
        <span><span class="leg-dot" style="background:#64748b"></span>各轮实测值</span>
        <span><span class="leg-dot" style="background:var(--amber)"></span>OOM / 异常轮次</span>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><h2>本次迭代汇总</h2></div>
      <div class="facts" id="factGrid"></div>
      <div class="cfg-line" id="bestCfg"></div>
    </div>
  </section>

  <!-- TAB 2: ALL ROUNDS TABLE + PROFILER -->
  <section class="view" id="tab-rounds">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>逐轮实测记录</h2>
          <p class="sub">点击任意行展开该轮完整配置、模型提出依据与阶段耗时</p>
        </div>
        <div class="flt" id="roundFlt">
          <button class="on" data-f="all" type="button">全部</button>
          <button data-f="improved" type="button">刷新最优</button>
          <button data-f="passed" type="button">通过</button>
          <button data-f="issue" type="button">未通过 / OOM</button>
        </div>
      </div>
      <div class="tbl-wrap" id="roundTable"></div>
    </div>

    <div class="card" id="profCard">
      <div class="card-head">
        <div>
          <h2>运行期性能画像变化（Dynamic Profiler）</h2>
          <p class="sub">自动采样记录的计算、未掩盖通信与空闲时间占比</p>
        </div>
      </div>
      <div id="profBars"></div>
    </div>
  </section>

  <!-- TAB 3: HOLDOUT & LONG CONVERGENCE -->
  <section class="view" id="tab-verify">
    <div class="card" id="holdoutCard"></div>
    <div class="card" id="convergeCard"></div>
  </section>
</div>
<div class="tip" id="tip"></div>

<script>
const DATA = __REPORT_DATA__;
const $ = id => document.getElementById(id);
const tip = $('tip');
let S = { idx: 0, tab: 'overview', metric: 'mfu', flt: 'all', openId: null };

const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmt = (v, d=2) => Number.isFinite(v) ? Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : '—';
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = 'block';
  tip.style.left = Math.max(8, Math.min(window.innerWidth - 310, ev.clientX + 12)) + 'px';
  tip.style.top = Math.max(8, Math.min(window.innerHeight - 110, ev.clientY + 12)) + 'px';
}
const hideTip = () => { tip.style.display = 'none'; };
const cur = () => DATA.campaigns[S.idx];

function switchTab(name) {
  S.tab = name;
  document.querySelectorAll('.nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('on', v.id === 'tab-' + name));
}

function initUI() {
  const sel = $('campPick');
  sel.innerHTML = DATA.campaigns.map((c, i) => {
    const mfu = c.winner && c.winner.mfu_pct != null ? `${fmt(c.winner.mfu_pct,2)}% MFU` : '';
    return `<option value="${i}">${esc(c.id)} · ${c.stats.total_rounds}轮 · ${mfu}</option>`;
  }).join('');
  sel.onchange = () => { S.idx = Number(sel.value); S.openId = null; S.flt = 'all'; render(); };

  document.querySelectorAll('.nav button').forEach(b => b.onclick = () => switchTab(b.dataset.tab));
  $('metricSeg').querySelectorAll('button').forEach(b => b.onclick = () => {
    S.metric = b.dataset.m;
    $('metricSeg').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    renderLineChart(cur());
  });
  $('roundFlt').querySelectorAll('button').forEach(b => b.onclick = () => {
    S.flt = b.dataset.f;
    $('roundFlt').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    renderTable(cur());
  });
}

function renderKPIs(c) {
  const b = c.base, w = c.winner, conf = c.confirmation;
  const mfuAdd = (w.mfu_pct != null && b.mfu_pct != null) ? (w.mfu_pct - b.mfu_pct) : null;
  const msPct = (w.step_ms != null && b.step_ms) ? ((w.step_ms / b.step_ms - 1) * 100) : null;
  const holdTxt = conf ? (conf.confirmed ? `复测通过 (+${fmt(conf.combined_gain_pct,2)}%)` : '复测未通过') : '未执行独立复测';
  const holdCls = conf && conf.confirmed ? 'delta' : 'delta warn';

  $('kpiRow').innerHTML = `
    <div class="kpi">
      <div class="kpi-lbl">最优 MFU（${esc(w.id)}）</div>
      <div class="kpi-val">${fmt(w.mfu_pct,2)}<small>%</small></div>
      <div class="kpi-sub">基线 ${fmt(b.mfu_pct,2)}% <span class="delta">${mfuAdd!=null?(mfuAdd>=0?'+':'')+fmt(mfuAdd,2)+' pp':'—'}</span></div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">稳态步时</div>
      <div class="kpi-val">${fmt(w.step_ms,2)}<small>ms</small></div>
      <div class="kpi-sub">基线 ${fmt(b.step_ms,2)} ms <span class="delta">${msPct!=null?fmt(msPct,1)+'%':'—'}</span></div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">双卡吞吐</div>
      <div class="kpi-val">${fmt(w.tokens_s,0)}<small>tok/s</small></div>
      <div class="kpi-sub">基线 ${fmt(b.tokens_s,0)} <span class="delta">${w.gain_pct!=null?'+'+fmt(w.gain_pct,2)+'%':'—'}</span></div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">峰值显存与验收状态</div>
      <div class="kpi-val">${fmt(w.peak_gib,2)}<small>/ ${fmt(c.config.mem_limit_gib,1)} GiB</small></div>
      <div class="kpi-sub"><span class="${holdCls}" style="margin-left:0">${esc(holdTxt)}</span></div>
    </div>`;
}

function renderLineChart(c) {
  const rows = c.rounds;
  const m = S.metric;
  const higherBetter = m !== 'ms';
  const getVal = r => m === 'mfu' ? r.mfu_pct : (m === 'tok' ? r.tokens_s : r.step_ms);
  const unit = m === 'mfu' ? '%' : (m === 'tok' ? ' tok/s' : ' ms');

  const W = 980, H = 310, pL = 62, pR = 26, pT = 26, pB = 38;
  const pW = W - pL - pR, pH = H - pT - pB;

  const clean = rows.filter(r => !['oom','failed','outlier'].includes(r.status)).map(getVal).filter(Number.isFinite);
  let yMin = Math.min(...clean), yMax = Math.max(...clean);
  const span = Math.max(m === 'mfu' ? 8 : 100, yMax - yMin);
  yMin = Math.max(0, yMin - span * 0.14);
  yMax = yMax + span * 0.14;

  const xP = i => pL + (rows.length <= 1 ? pW / 2 : (i / (rows.length - 1)) * pW);
  const yP = v => pT + pH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * pH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let k = 0; k <= 4; k++) {
    const v = yMin + (k / 4) * (yMax - yMin), y = yP(v);
    svg += `<line x1="${pL}" x2="${W-pR}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${pL-10}" y="${(y+4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#64748b" font-family="var(--mono)">${m==='mfu'?v.toFixed(0)+'%':v.toFixed(0)}</text>`;
  }

  // Raw valid measurement line (shows real per-round trajectory)
  const rawPts = [];
  rows.forEach((r, i) => {
    const v = getVal(r);
    if (Number.isFinite(v) && !['oom','failed','outlier'].includes(r.status)) {
      rawPts.push(`${xP(i).toFixed(1)},${yP(v).toFixed(1)}`);
    }
  });
  if (rawPts.length > 1) {
    svg += `<polyline points="${rawPts.join(' ')}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 3"/>`;
  }

  // Cumulative best-so-far frontier line
  let best = getVal(c.base);
  const fPts = rows.map((r, i) => {
    const v = getVal(r);
    if (Number.isFinite(v) && ['baseline','improved','passed'].includes(r.status)) {
      best = higherBetter ? Math.max(best, v) : Math.min(best, v);
    }
    return [xP(i), yP(best)];
  });
  if (fPts.length > 1) {
    const poly = fPts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    svg += `<defs><linearGradient id="fg" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#c8102e" stop-opacity=".12"/><stop offset="100%" stop-color="#c8102e" stop-opacity="0"/></linearGradient></defs>`;
    svg += `<polygon points="${pL},${pT+pH} ${poly} ${fPts[fPts.length-1][0].toFixed(1)},${pT+pH}" fill="url(#fg)"/>`;
    svg += `<polyline points="${poly}" fill="none" stroke="#c8102e" stroke-width="2.6" stroke-linejoin="round"/>`;
  }

  // Adaptive X-label stride so 10, 20, or 50+ rounds never overlap
  const stride = rows.length > 35 ? 5 : rows.length > 18 ? 2 : 1;

  rows.forEach((r, i) => {
    const cx = xP(i);
    const v = getVal(r);
    const isIssue = ['oom','failed','outlier'].includes(r.status);
    const cy = isIssue ? (pT + pH - 8) : yP(v ?? yMin);

    if (i === 0 || i === rows.length - 1 || i % stride === 0) {
      svg += `<text x="${cx.toFixed(1)}" y="${H-12}" text-anchor="middle" font-size="11.5" fill="#64748b" font-family="var(--mono)">${esc(r.id==='native'?'base':r.id)}</text>`;
    }

    if (isIssue) {
      svg += `<polygon points="${cx},${cy-6} ${cx+6},${cy+5} ${cx-6},${cy+5}" fill="#d97706" stroke="#fff" stroke-width="1.5"/>`;
    } else if (r.status === 'improved') {
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="#c8102e" stroke="#fff" stroke-width="2"/>`;
      // Label winner + major steps cleanly
      if (r.id === c.winner.id || rows.length <= 15) {
        const lbl = m === 'mfu' ? fmt(v, 1) + '%' : fmt(v, 0);
        svg += `<text x="${cx.toFixed(1)}" y="${(cy-11).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#c8102e" font-family="var(--mono)">${lbl}</text>`;
      }
    } else if (r.status === 'baseline') {
      svg += `<rect x="${(cx-4.5).toFixed(1)}" y="${(cy-4.5).toFixed(1)}" width="9" height="9" rx="2" fill="#334155" stroke="#fff" stroke-width="1.6"/>`;
    } else {
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#64748b" stroke="#fff" stroke-width="1.6"/>`;
    }
    svg += `<circle class="pt" data-rid="${esc(r.id)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="transparent" style="cursor:pointer"/>`;
  });
  svg += `</svg>`;
  $('lineChart').innerHTML = svg;

  $('lineChart').querySelectorAll('.pt').forEach(el => {
    const r = rows.find(x => x.id === el.dataset.rid);
    el.onmousemove = ev => {
      const v = getVal(r);
      const valLine = Number.isFinite(v) ? `${fmt(v, m==='mfu'?2:(m==='ms'?1:0))}${unit}` : r.status.toUpperCase();
      const diffLine = r.diffs.length ? r.diffs.slice(0, 4).join(', ') : '基线';
      showTip(ev, `<b>${esc(r.id)}</b> (${esc(r.status)})<br>${esc(valLine)} · 显存 ${fmt(r.peak_gib,1)} GiB<br>${esc(diffLine)}`);
    };
    el.onmouseleave = hideTip;
    el.onclick = () => { S.openId = r.id; S.flt = 'all'; switchTab('rounds'); renderTable(c); };
  });
}

function renderFacts(c) {
  const st = c.stats;
  $('factGrid').innerHTML = `
    <div class="fact"><span>有效通过 / 总轮次</span><strong>${st.passed} / ${st.total_rounds}</strong></div>
    <div class="fact"><span>刷新最优次数</span><strong>${st.improved} 次</strong></div>
    <div class="fact"><span>未通过 / OOM 轮次</span><strong>${st.failed_or_oom} 次</strong></div>
    <div class="fact"><span>API 调用与 Token</span><strong>${fmt(st.total_tokens,0)} tok (${st.total_calls} 次)</strong></div>`;
  $('bestCfg').textContent = `最优配置（${c.winner.id}）：${c.winner.compact_cfg}`;
}

function renderTable(c) {
  const statusMap = {
    baseline: ['基线', 'st-base'],
    improved: ['最优推进', 'st-imp'],
    passed: ['通过', 'st-ok'],
    p95_warn: ['P95 波动', 'st-warn'],
    outlier: ['时延异常', 'st-warn'],
    oom: ['OOM', 'st-warn'],
    failed: ['校验未通过', 'st-warn'],
  };
  const rows = c.rounds.filter(r => {
    if (S.flt === 'improved') return r.status === 'improved' || r.status === 'baseline';
    if (S.flt === 'passed') return ['baseline','improved','passed'].includes(r.status);
    if (S.flt === 'issue') return ['oom','failed','outlier','p95_warn'].includes(r.status);
    return true;
  });

  let html = `<table><thead><tr>
    <th>轮次</th><th>父代</th><th>相对父代配置变更</th>
    <th class="num">MFU</th><th class="num">步时 (ms)</th><th class="num">吞吐 (tok/s)</th><th class="num">显存 (GiB)</th><th>状态</th>
  </tr></thead><tbody>`;

  rows.forEach(r => {
    const [stLbl, stCls] = statusMap[r.status] || [r.status, 'st-base'];
    const isOpen = S.openId === r.id;
    const diffHtml = r.diffs.length
      ? r.diffs.map(d => `<span class="diff-tag">${esc(d)}</span>`).join('')
      : '<span style="color:var(--faint)">—</span>';
    const memTxt = r.peak_gib != null ? (r.reserved_gib ? `${fmt(r.peak_gib,1)} / ${fmt(r.reserved_gib,1)}` : fmt(r.peak_gib,1)) : '—';

    html += `<tr class="data-row ${isOpen?'open':''}" data-rid="${esc(r.id)}">
      <td style="font-family:var(--mono);font-weight:750">${esc(r.id)}${r.dyn_profiled?' *':''}</td>
      <td style="font-family:var(--mono);color:var(--muted)">${esc(r.parent)}</td>
      <td>${diffHtml}</td>
      <td class="num"><b>${r.mfu_pct!=null?fmt(r.mfu_pct,2)+'%':'—'}</b></td>
      <td class="num">${fmt(r.step_ms,1)}</td>
      <td class="num">${fmt(r.tokens_s,0)}</td>
      <td class="num">${memTxt}</td>
      <td><span class="st ${stCls}">${stLbl}</span></td>
    </tr>`;

    if (isOpen) {
      const sm = r.stage_ms || {};
      const stageStr = Object.keys(sm).length
        ? `前向 ${fmt(sm.forward_ms,1)}ms · 反向 ${fmt(sm.backward_ms,1)}ms · 裁剪 ${fmt(sm.clip_ms,1)}ms · 优化器 ${fmt(sm.optimizer_ms,1)}ms`
        : '无阶段拆分数据';
      const failStr = (r.failure && Object.keys(r.failure).length)
        ? `<div><b>失败信息：</b>${esc(JSON.stringify(r.failure))}</div>` : '';
      html += `<tr class="detail-row"><td colspan="8">
        <div><b>提案说明：</b>${esc(r.hypothesis || '—')}</div>
        <div style="margin-top:6px"><b>阶段耗时：</b>${esc(stageStr)} · <b>Token：</b>${fmt(r.tokens_used,0)} · <b>模式：</b>${esc(r.mode)}${r.thinking?' (深度思考)':''}</div>
        ${failStr}
        <div style="margin-top:6px;font-family:var(--mono);font-size:12px"><b>完整配置：</b>${esc(r.compact_cfg)}</div>
      </td></tr>`;
    }
  });
  html += `</tbody></table>`;
  $('roundTable').innerHTML = html;

  $('roundTable').querySelectorAll('tr.data-row').forEach(tr => tr.onclick = () => {
    S.openId = (S.openId === tr.dataset.rid) ? null : tr.dataset.rid;
    renderTable(c);
  });
}

function renderProfiler(c) {
  const ps = c.profiles || [];
  if (!ps.length) { $('profCard').style.display = 'none'; return; }
  $('profCard').style.display = 'block';
  $('profBars').innerHTML = ps.map(p => `
    <div class="pbar-row">
      <div class="pbar-top">
        <span>采样轮次：${esc(p.round)}（MFU ${fmt(p.mfu_pct,2)}%）</span>
        <span style="color:var(--muted);font-weight:500">计算 ${fmt(p.computing,1)}% · 未掩盖通信 ${fmt(p.comm,1)}% · 空闲 ${fmt(p.free,1)}%</span>
      </div>
      <div class="pbar">
        <div class="pseg" style="width:${p.computing}%;background:#2563eb">${p.computing>14?fmt(p.computing,1)+'%':''}</div>
        <div class="pseg" style="width:${p.comm}%;background:#c8102e">${p.comm>10?fmt(p.comm,1)+'%':''}</div>
        <div class="pseg" style="width:${Math.max(0.5,p.free)}%;background:#cbd5e1"></div>
      </div>
    </div>`).join('');
}

function renderVerify(c) {
  const conf = c.confirmation, lc = c.long_converge;

  if (conf) {
    const rank0 = (((conf.cand_verdicts || {}).final_state || {}).ranks || [])[0];
    const alignRow = rank0
      ? `<tr><td>全量参数对齐 (Step 36)</td><td class="num">—</td><td class="num">cos=${Number(rank0.param_cosine).toFixed(8)}</td><td class="num">L2_rel=${Number(rank0.param_l2_rel).toExponential(2)}</td></tr>`
      : '';
    $('holdoutCard').innerHTML = `
      <div class="card-head">
        <div>
          <h2>独立种子 AB/BA 复测（Seed ${esc(conf.seed)}）</h2>
          <p class="sub">对称交叉顺序 Base1 → Cand1 → Cand2 → Base2 · 验收结论：<b>${conf.confirmed ? '通过' : '未通过'}</b></p>
        </div>
      </div>
      <div class="v-grid">
        <div class="v-box"><span>综合提速</span><strong style="color:var(--green)">+${fmt(conf.combined_gain_pct,2)}%</strong><em>正序 +${fmt(conf.forward_gain_pct,2)}% / 反序 +${fmt(conf.reverse_gain_pct,2)}%</em></div>
        <div class="v-box"><span>复测 MFU</span><strong>${fmt(conf.cand_mfu_pct,2)}%</strong><em>基线 ${fmt(conf.base_mfu_pct,2)}%</em></div>
        <div class="v-box"><span>复测步时</span><strong>${fmt(conf.cand_step_ms,2)} ms</strong><em>基线 ${fmt(conf.base_step_ms,2)} ms</em></div>
        <div class="v-box"><span>P95 与峰值显存</span><strong>${fmt(conf.cand_p95_ms,1)} ms</strong><em>基线 P95 ${fmt(conf.base_p95_ms,1)} ms · ${fmt(conf.cand_peak_gib,2)} GiB</em></div>
      </div>
      <table><thead><tr><th>指标</th><th class="num">基线</th><th class="num">最优候选</th><th class="num">变化 / 校验</th></tr></thead><tbody>
        <tr><td>稳态步时 (ms)</td><td class="num">${fmt(conf.base_step_ms,2)}</td><td class="num">${fmt(conf.cand_step_ms,2)}</td><td class="num">${fmt((conf.cand_step_ms/conf.base_step_ms-1)*100,2)}%</td></tr>
        <tr><td>双卡吞吐 (tok/s)</td><td class="num">${fmt(conf.base_tokens_s,1)}</td><td class="num">${fmt(conf.cand_tokens_s,1)}</td><td class="num">+${fmt(conf.combined_gain_pct,2)}%</td></tr>
        <tr><td>MFU (%)</td><td class="num">${fmt(conf.base_mfu_pct,2)}%</td><td class="num">${fmt(conf.cand_mfu_pct,2)}%</td><td class="num">+${fmt(conf.cand_mfu_pct-conf.base_mfu_pct,2)} pp</td></tr>
        ${alignRow}
      </tbody></table>`;
  } else {
    $('holdoutCard').innerHTML = `<h2>独立种子 AB/BA 复测</h2><div class="empty">该实验目录未包含 confirmation.json</div>`;
  }

  if (lc && lc.baseline && lc.candidate) {
    const bCks = lc.baseline.checkpoints || [], cCks = lc.candidate.checkpoints || [], al = lc.alignment || {};
    const W = 980, H = 260, pL = 56, pR = 24, pT = 22, pB = 34;
    const pW = W - pL - pR, pH = H - pT - pB;
    const vals = [...bCks, ...cCks].map(x => x.loss);
    const yMin = Math.max(0, Math.min(...vals) - 0.5), yMax = Math.max(...vals) + 0.5;
    const maxS = Math.max(1, ...bCks.map(x => x.step));
    const xP = s => pL + (s / maxS) * pW, yP = v => pT + pH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * pH;

    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    for (let k = 0; k <= 4; k++) {
      const v = yMin + (k / 4) * (yMax - yMin), y = yP(v);
      svg += `<line x1="${pL}" x2="${W-pR}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#e2e8f0"/>`;
      svg += `<text x="${pL-10}" y="${(y+4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#64748b" font-family="var(--mono)">${v.toFixed(1)}</text>`;
    }
    for (let s = 0; s <= maxS; s += Math.max(20, Math.round(maxS / 5))) {
      const st = s === 0 ? 1 : s;
      svg += `<text x="${xP(st).toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="11.5" fill="#64748b" font-family="var(--mono)">step ${st}</text>`;
    }
    svg += `<polyline points="${bCks.map(x=>`${xP(x.step).toFixed(1)},${yP(x.loss).toFixed(1)}`).join(' ')}" fill="none" stroke="#64748b" stroke-width="2.4" stroke-dasharray="6 4"/>`;
    svg += `<polyline points="${cCks.map(x=>`${xP(x.step).toFixed(1)},${yP(x.loss).toFixed(1)}`).join(' ')}" fill="none" stroke="#c8102e" stroke-width="2.4"/>`;
    cCks.forEach((cc, i) => {
      svg += `<circle class="lpt" data-i="${i}" cx="${xP(cc.step).toFixed(1)}" cy="${yP(cc.loss).toFixed(1)}" r="10" fill="transparent" style="cursor:pointer"/>`;
    });
    svg += `</svg>`;

    $('convergeCard').innerHTML = `
      <div class="card-head">
        <div>
          <h2>长程收敛对齐（${lc.steps} 步 · Seed ${lc.seed}）</h2>
          <p class="sub">灰虚线：基线（${fmt(lc.baseline.sustained_step_ms,1)} ms / ${fmt(lc.baseline.sustained_mfu_pct,2)}% MFU）· 红实线：最优候选（${fmt(lc.candidate.sustained_step_ms,1)} ms / ${fmt(lc.candidate.sustained_mfu_pct,2)}% MFU）</p>
        </div>
      </div>
      <div class="v-grid">
        <div class="v-box"><span>持续提速</span><strong style="color:var(--green)">+${fmt(al.speedup_pct,2)}%</strong><em>${lc.steps} 步稳态中位数</em></div>
        <div class="v-box"><span>平均 Loss 相对误差</span><strong>${fmt((al.mean_loss_rel_diff||0)*100,3)}%</strong><em>最大 ${fmt((al.max_loss_rel_diff||0)*100,3)}%</em></div>
        <div class="v-box"><span>终步参数余弦</span><strong>${Number(al.step_final_param_cosine).toFixed(7)}</strong><em>Step ${lc.steps} 全量参数</em></div>
        <div class="v-box"><span>终步参数 L2 相对误差</span><strong>${Number(al.step_final_param_l2_rel).toExponential(2)}</strong><em>终步 Loss ${fmt(al.base_final_loss,3)} vs ${fmt(al.cand_final_loss,3)}</em></div>
      </div>
      <div class="svg-box">${svg}</div>`;
    $('convergeCard').querySelectorAll('.lpt').forEach(el => {
      const i = Number(el.dataset.i), bc = bCks[i], cc = cCks[i];
      const rel = Math.abs(cc.loss - bc.loss) / Math.max(Math.abs(bc.loss), 1e-12) * 100;
      el.onmousemove = ev => showTip(ev, `<b>Step ${cc.step}</b><br>Base: ${bc.loss.toFixed(5)} (${bc.block_median_ms}ms)<br>Cand: ${cc.loss.toFixed(5)} (${cc.block_median_ms}ms)<br>Rel Diff: ${rel.toFixed(3)}%`);
      el.onmouseleave = hideTip;
    });
  } else {
    $('convergeCard').innerHTML = `<h2>长程收敛对齐</h2><div class="empty">该实验目录未包含 long_converge.json</div>`;
  }
}

function render() {
  const c = cur();
  if (!c) return;
  $('title').textContent = `RSI 迭代验收报告 · ${c.id}`;
  $('metaLine').textContent = `Batch=${c.config.batch} · GradAccum=${c.config.grad_accum} · Seq=${c.config.seq} · 数据=${c.config.dataset} · 总轮次=${c.stats.total_rounds} · 模型=${c.config.model}`;
  renderKPIs(c);
  renderLineChart(c);
  renderFacts(c);
  renderTable(c);
  renderProfiler(c);
  renderVerify(c);
}

initUI();
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static-parsed RSI iteration acceptance report")
    parser.add_argument("--campaign", type=Path, default=None, help="Single campaign directory containing campaign_v2.json")
    parser.add_argument("--scan", type=Path, default=None, help="Directory to auto-discover all campaign_v2.json folders")
    parser.add_argument("--out", type=Path, default=None, help="Output HTML path")
    parser.add_argument("--sync-site", action="store_true", help="Also copy output to <repo>/site/index.html")
    parser.add_argument("--serve", action="store_true", help="Serve output locally on 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.campaign:
        parsed = parse_campaign_dir(args.campaign)
        if not parsed:
            raise FileNotFoundError(f"campaign_v2.json not found in {args.campaign}")
        campaigns = [parsed]
        out_path = args.out or (args.campaign / "report.html")
    else:
        scan_root = args.scan or (repo_root / "evidence" / "v2")
        campaigns = discover_campaigns(scan_root)
        if not campaigns:
            raise FileNotFoundError(f"no campaign_v2.json found under {scan_root}")
        out_path = args.out or (repo_root / "evidence" / "v2" / "index.html")

    html = render_html(campaigns)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated static RSI acceptance report: {out_path} ({len(html):,} bytes, {len(campaigns)} campaigns)")

    if args.sync_site:
        site_path = repo_root / "site" / "index.html"
        site_path.parent.mkdir(parents=True, exist_ok=True)
        site_path.write_text(html, encoding="utf-8")
        print(f"Synced report to: {site_path}")

    if args.serve:
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(out_path.parent))
        print(f"Serving at http://127.0.0.1:{args.port}/{out_path.name}")
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            server.serve_forever()


if __name__ == "__main__":
    main()
