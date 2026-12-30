"""Pure data-driven, static-parsed Code-Level RSI v3 Acceptance Report generator.

Zero hardcoded prose, zero marketing copy, zero external CDN.
Parses `campaign_v3.json`, `candidates/*.py`, and optional `confirmation.json` / `long_converge.json`
to render a clean 3-tab engineering acceptance report:
  1. 验收概览: 4 objective KPI cards + Round-vs-Performance line chart + factual summary
  2. 代码演化与 Diff: Filterable node table with expandable unified git diffs, errors, profiler & meta-evolution
  3. 复测与源码: Seed-8123 AB/BA holdout table + full winning AI-authored Python/Triton source code
"""
from __future__ import annotations

import argparse
import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _count_diff_lines(diff_text: str) -> tuple[int, int]:
    adds = dels = 0
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            adds += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            dels += 1
    return adds, dels


def parse_v3_dir(camp_dir: Path) -> dict[str, Any] | None:
    camp = _read_json(camp_dir / "campaign_v3.json")
    if not camp or not camp.get("nodes"):
        return None

    nodes = camp["nodes"]
    base = nodes[0]
    passing = [n for n in nodes if n.get("status") in ("baseline", "improved", "passed") and n.get("score") is not None]
    winner = max(passing, key=lambda n: float(n["score"])) if passing else base

    enriched_nodes = []
    total_tokens = 0
    for n in nodes:
        adds, dels = _count_diff_lines(n.get("diff_vs_parent", ""))
        total_tokens += int(n.get("tokens_used") or 0)
        enriched_nodes.append(dict(n, diff_add=adds, diff_del=dels))

    win_code = ""
    wpath = camp_dir / winner.get("code_file", "")
    if wpath.is_file():
        win_code = wpath.read_text(encoding="utf-8")

    confirm = camp.get("holdout_confirmation") or _read_json(camp_dir / "confirmation.json")
    long_conv = _read_json(camp_dir / "long_converge.json")
    ckpt_gate = camp.get("checkpoint_gate") or _read_json(camp_dir / "checkpoint_gate.json")

    cands = [n for n in nodes if n.get("status") != "baseline"]
    repairs = [n for n in cands if n.get("op_type") == "repair"]
    repairs_ok = [n for n in repairs if n.get("status") in ("improved", "passed")]
    crossovers = [n for n in cands if n.get("op_type") == "crossover"]
    triton_nodes = [n for n in cands if (n.get("ast_meta") or {}).get("triton_kernels")]

    profiles = []
    for dp in camp.get("dynamic_profiles") or []:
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
    seed_name = Path(str(cfg.get("seed_code") or "seed.py")).name
    return {
        "id": camp_dir.name,
        "seed_name": seed_name,
        "config": cfg,
        "base": base,
        "winner": winner,
        "winner_code": win_code,
        "nodes": enriched_nodes,
        "stats": {
            "total_nodes": len(cands),
            "passed": sum(1 for n in cands if n.get("status") in ("improved", "passed")),
            "improved": sum(1 for n in cands if n.get("status") == "improved"),
            "failed": sum(1 for n in cands if n.get("status") not in ("improved", "passed")),
            "repairs": len(repairs),
            "repairs_ok": len(repairs_ok),
            "crossovers": len(crossovers),
            "triton_nodes": len(triton_nodes),
            "total_tokens": total_tokens,
        },
        "profiles": profiles,
        "meta_evolution": camp.get("meta_evolution") or [],
        "confirmation": confirm,
        "long_converge": long_conv,
        "checkpoint_gate": ckpt_gate,
        "cost_accounting": camp.get("cost_accounting") or {},
        "doctor": camp.get("doctor") or {},
    }


def discover_v3_campaigns(scan_root: Path) -> list[dict[str, Any]]:
    found = []
    for f in sorted(scan_root.rglob("campaign_v3.json")):
        p = parse_v3_dir(f.parent)
        if p:
            found.append(p)
    found.sort(key=lambda c: float((c["winner"] or {}).get("mfu_pct") or 0.0), reverse=True)
    return found


def render_v3_html(campaigns: list[dict[str, Any]]) -> str:
    payload = json.dumps({"campaigns": campaigns}, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__V3_DATA__", payload)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RSI v3 代码级自演化验收报告</title>
<style>
:root{
  --bg:#f8fafc;--card:#ffffff;--soft:#f1f5f9;--line:#e2e8f0;
  --ink:#0f172a;--ink2:#334155;--muted:#64748b;--faint:#94a3b8;
  --red:#c8102e;--red-bg:#fff1f2;--green:#059669;--green-bg:#ecfdf5;
  --blue:#2563eb;--blue-bg:#eff6ff;--amber:#d97706;--amber-bg:#fffbeb;
  --mono:ui-monospace,'SFMono-Regular',Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.6 -apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
.page{max-width:1120px;margin:0 auto;padding:28px 24px 64px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;padding-bottom:18px;border-bottom:1px solid var(--line)}
.kicker{font:700 12px var(--mono);letter-spacing:.08em;color:var(--muted);text-transform:uppercase;margin-bottom:4px}
h1{margin:0;font-size:clamp(22px,3vw,28px);font-weight:800;letter-spacing:-.02em}
.meta{margin:6px 0 0;font-size:13.5px;color:var(--muted)}
select.pick{appearance:none;background:var(--card) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2.5'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 12px center;border:1px solid #cbd5e1;border-radius:10px;padding:8px 34px 8px 13px;font:600 13px var(--mono);color:var(--ink2);cursor:pointer}
.nav{display:flex;gap:6px;margin:20px 0 22px;background:var(--soft);padding:4px;border-radius:12px;width:fit-content}
.nav button{border:0;background:transparent;color:var(--muted);padding:9px 20px;border-radius:9px;font:700 14px inherit;cursor:pointer}
.nav button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 4px rgba(15,23,42,.08)}
.view{display:none}.view.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:24px 26px;margin-bottom:18px}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.card h2{margin:0;font-size:17px;font-weight:750}
.sub{margin:3px 0 0;font-size:13px;color:var(--muted)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px}
.kpi-lbl{font-size:13px;font-weight:600;color:var(--muted)}
.kpi-val{font:800 30px var(--mono);letter-spacing:-.02em;margin:6px 0 4px}
.kpi-val small{font-size:14px;font-weight:600;color:var(--muted);margin-left:3px}
.kpi-sub{font-size:12.5px;color:var(--muted)}
.delta{display:inline-block;padding:1px 7px;border-radius:999px;font:700 11.5px var(--mono);background:var(--green-bg);color:var(--green);margin-left:4px}
.delta.warn{background:var(--amber-bg);color:var(--amber)}
.seg{display:inline-flex;background:var(--soft);border-radius:9px;padding:3px}
.seg button{border:0;background:transparent;color:var(--muted);padding:5px 12px;border-radius:7px;font:650 12.5px inherit;cursor:pointer}
.seg button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.07)}
.svg-box svg{display:block;width:100%;height:auto}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12.5px;color:var(--muted);margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}
.leg-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
.facts{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}
.fact{background:var(--soft);border-radius:11px;padding:12px 14px}
.fact span{display:block;font-size:12px;color:var(--muted)}
.fact strong{display:block;font:750 15px var(--mono);color:var(--ink);margin-top:3px}
.flt{display:flex;gap:6px;flex-wrap:wrap}
.flt button{border:1px solid var(--line);background:var(--card);color:var(--muted);padding:5px 12px;border-radius:999px;font:600 12.5px inherit;cursor:pointer}
.flt button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.tbl-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{text-align:left;font-size:12px;font-weight:700;color:var(--muted);padding:10px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:11px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th.num,td.num{text-align:right;font-family:var(--mono);white-space:nowrap}
tr.data-row{cursor:pointer}tr.data-row:hover{background:#f8fafc}tr.data-row.open{background:var(--red-bg)}
tr.detail-row td{background:var(--soft);padding:16px}
.st{display:inline-block;padding:2px 8px;border-radius:999px;font:700 11.5px inherit;white-space:nowrap}
.st-imp{background:var(--red-bg);color:var(--red)}.st-ok{background:var(--green-bg);color:var(--green)}
.st-warn{background:var(--amber-bg);color:var(--amber)}.st-base{background:var(--soft);color:var(--muted)}
.op-tag{display:inline-block;padding:1px 7px;border-radius:6px;font:700 11px var(--mono);background:var(--blue-bg);color:var(--blue)}
.diff-pre{background:#0f172a;color:#e2e8f0;border-radius:10px;padding:14px;overflow-x:auto;font:12px/1.55 var(--mono);margin:10px 0 0;max-height:420px}
.dl-add{color:#6ee7b7}.dl-del{color:#fda4af}.dl-hdr{color:#93c5fd}
.code-pre{background:#0f172a;color:#e2e8f0;border-radius:12px;padding:18px;overflow:auto;font:12.5px/1.6 var(--mono);max-height:640px}
.pbar-row{margin:12px 0}.pbar-top{display:flex;justify-content:space-between;font-size:13px;font-weight:650;margin-bottom:6px}
.pbar{height:24px;border-radius:8px;overflow:hidden;display:flex;background:var(--soft)}
.pseg{height:100%;display:flex;align-items:center;justify-content:center;color:#fff;font:700 11.5px var(--mono)}
.meta-card{background:var(--soft);border-radius:12px;padding:14px 16px;margin-bottom:10px;font-size:13px}
.v-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.v-box{background:var(--soft);border-radius:12px;padding:14px 16px}
.v-box span{font-size:12px;color:var(--muted);display:block}
.v-box strong{font:800 22px var(--mono);display:block;margin-top:4px}
.v-box em{font-style:normal;font-size:12px;color:var(--muted)}
.empty{padding:24px;text-align:center;color:var(--muted);background:var(--soft);border-radius:12px;font-size:13.5px}
.tip{position:fixed;pointer-events:none;background:rgba(15,23,42,.94);color:#fff;padding:8px 11px;border-radius:8px;font:12px/1.5 var(--mono);display:none;z-index:99;max-width:320px}
@media(max-width:900px){.kpis,.facts,.v-grid{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body>
<div class="page">
  <header>
    <div>
      <div class="kicker">RSI v3 · Open-Ended Code-Level Acceptance Report</div>
      <h1 id="title">RSI v3 代码级自演化验收报告</h1>
      <p class="meta" id="metaLine"></p>
    </div>
    <select class="pick" id="campPick"></select>
  </header>

  <nav class="nav">
    <button class="on" data-tab="overview" type="button">验收概览</button>
    <button data-tab="code" type="button">代码演化与 Diff</button>
    <button data-tab="verify" type="button">复测与源码</button>
  </nav>

  <section class="view on" id="tab-overview">
    <div class="kpis" id="kpiRow"></div>
    <div class="card">
      <div class="card-head">
        <div>
          <h2>节点 – 性能迭代曲线</h2>
          <p class="sub">灰虚线为各有效代码节点实测值，红实线为累计最优前沿；点击节点查看对应源码 Diff</p>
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
        <span><span class="leg-dot" style="background:#64748b"></span>有效代码节点</span>
        <span><span class="leg-dot" style="background:var(--amber)"></span>编译 / OOM / 校验失败</span>
      </div>
    </div>
    <div class="card">
      <div class="card-head"><h2>本次代码演化汇总</h2></div>
      <div class="facts" id="factGrid"></div>
    </div>
  </section>

  <section class="view" id="tab-code">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>代码节点明细与 Unified Diff</h2>
          <p class="sub">点击任意行展开 AI 编写的真实代码 Diff、失败堆栈与阶段耗时（带 * 表示该节点触发了动态 Profiler）</p>
        </div>
        <div class="flt" id="nodeFlt">
          <button class="on" data-f="all" type="button">全部</button>
          <button data-f="improved" type="button">刷新最优</button>
          <button data-f="passed" type="button">通过</button>
          <button data-f="failed" type="button">失败 / 修复</button>
        </div>
      </div>
      <div class="tbl-wrap" id="nodeTable"></div>
    </div>
    <div class="card" id="profCard"><div class="card-head"><h2>运行期性能画像（Dynamic Profiler）</h2></div><div id="profBars"></div></div>
    <div class="card" id="metaCard"><div class="card-head"><h2>外层 Meta-LLM 策略演化记录</h2></div><div id="metaList"></div></div>
  </section>

  <section class="view" id="tab-verify">
    <div class="card" id="holdoutCard"></div>
    <div class="card" id="longCard" style="display:none"></div>
    <div class="card" id="ckptCard" style="display:none"></div>
    <div class="card">
      <div class="card-head">
        <div>
          <h2 id="winCodeTitle">最优候选完整源码</h2>
          <p class="sub">由模型自主生成并通过 AST 沙箱、CPU 双精度 AdamW 复演与全量 8.19B 参数同构校验</p>
        </div>
      </div>
      <pre class="code-pre" id="winCodePre"></pre>
    </div>
  </section>
</div>
<div class="tip" id="tip"></div>

<script>
const DATA = __V3_DATA__;
const $ = id => document.getElementById(id);
const tip = $('tip');
let S = { idx: 0, tab: 'overview', metric: 'mfu', flt: 'all', openId: null };
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmt = (v, d=2) => Number.isFinite(v) ? Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : '—';
const cur = () => DATA.campaigns[S.idx];
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = 'block';
  tip.style.left = Math.max(8, Math.min(window.innerWidth - 330, ev.clientX + 12)) + 'px';
  tip.style.top = Math.max(8, Math.min(window.innerHeight - 120, ev.clientY + 12)) + 'px';
}
const hideTip = () => { tip.style.display = 'none'; };

function switchTab(name) {
  S.tab = name;
  document.querySelectorAll('.nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('on', v.id === 'tab-' + name));
}

function colorDiff(diff) {
  if (!diff) return '（无 Diff）';
  return diff.split('\n').map(ln => {
    const e = esc(ln);
    if (ln.startsWith('+++') || ln.startsWith('---') || ln.startsWith('@@')) return `<span class="dl-hdr">${e}</span>`;
    if (ln.startsWith('+')) return `<span class="dl-add">${e}</span>`;
    if (ln.startsWith('-')) return `<span class="dl-del">${e}</span>`;
    return e;
  }).join('\n');
}

function initUI() {
  const sel = $('campPick');
  sel.innerHTML = DATA.campaigns.map((c, i) => `<option value="${i}">${esc(c.id)} · ${c.stats.total_nodes}节点 · ${fmt(c.winner.mfu_pct,2)}% MFU</option>`).join('');
  sel.onchange = () => { S.idx = Number(sel.value); S.openId = null; S.flt = 'all'; render(); };
  document.querySelectorAll('.nav button').forEach(b => b.onclick = () => switchTab(b.dataset.tab));
  $('metricSeg').querySelectorAll('button').forEach(b => b.onclick = () => {
    S.metric = b.dataset.m;
    $('metricSeg').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    renderChart(cur());
  });
  $('nodeFlt').querySelectorAll('button').forEach(b => b.onclick = () => {
    S.flt = b.dataset.f;
    $('nodeFlt').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    renderTable(cur());
  });
}

function renderKPIs(c) {
  const b = c.base, w = c.winner, conf = c.confirmation, lc = c.long_converge;
  const mfuAdd = (w.mfu_pct != null && b.mfu_pct != null) ? (w.mfu_pct - b.mfu_pct) : null;
  const gainPct = w.score ? (w.score - 1) * 100 : 0;
  const msPct = (w.step_ms && b.step_ms) ? ((w.step_ms / b.step_ms - 1) * 100) : null;
  const verifiedOk = Boolean((conf && conf.confirmed) || (lc && lc.converged));
  const holdTxt = conf
    ? (conf.confirmed ? `复测通过 (+${fmt(conf.combined_gain_pct,2)}%)` : '复测未通过')
    : (lc ? (lc.converged ? `${lc.steps}步长程通过 (+${fmt(lc.speedup_pct,2)}%)` : `${lc.steps}步长程未通过`) : '待独立复测');
  const sName = c.seed_name || 'seed.py';
  $('kpiRow').innerHTML = `
    <div class="kpi"><div class="kpi-lbl">初筛最优 MFU（${esc(w.id)}）</div><div class="kpi-val">${fmt(w.mfu_pct,2)}<small>%</small></div><div class="kpi-sub">起点 ${esc(sName)} ${fmt(b.mfu_pct,2)}% <span class="delta">${mfuAdd!=null?'+'+fmt(mfuAdd,2)+' pp':'—'}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">初筛稳态步时</div><div class="kpi-val">${fmt(w.step_ms,2)}<small>ms</small></div><div class="kpi-sub">起点 ${fmt(b.step_ms,2)} ms <span class="delta">${msPct!=null?fmt(msPct,1)+'%':'—'}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">双卡吞吐</div><div class="kpi-val">${fmt(w.tokens_s,0)}<small>tok/s</small></div><div class="kpi-sub">起点 ${fmt(b.tokens_s,0)} <span class="delta">+${fmt(gainPct,2)}%</span></div></div>
    <div class="kpi"><div class="kpi-lbl">峰值显存与复测</div><div class="kpi-val">${fmt(w.peak_gib,2)}<small>/ ${fmt(c.config.memory_limit_gib||91.75,1)} GiB</small></div><div class="kpi-sub"><span class="delta ${verifiedOk?'':'warn'}" style="margin-left:0">${esc(holdTxt)}</span></div></div>`;
}

function renderChart(c) {
  const rows = c.nodes;
  const m = S.metric, higher = m !== 'ms';
  const getV = r => m === 'mfu' ? r.mfu_pct : (m === 'tok' ? r.tokens_s : r.step_ms);
  const W = 1000, H = 300, pL = 62, pR = 26, pT = 26, pB = 38, pW = W-pL-pR, pH = H-pT-pB;
  const clean = rows.filter(r => ['baseline','improved','passed'].includes(r.status)).map(getV).filter(Number.isFinite);
  let yMin = Math.min(...clean), yMax = Math.max(...clean);
  const span = Math.max(m==='mfu'?8:100, yMax-yMin);
  yMin = Math.max(0, yMin - span*0.14); yMax = yMax + span*0.14;
  const xP = i => pL + (rows.length <= 1 ? pW/2 : i/(rows.length-1)*pW);
  const yP = v => pT + pH - ((v - yMin)/Math.max(1e-6, yMax-yMin))*pH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let k=0; k<=4; k++) {
    const v = yMin + k/4*(yMax-yMin), y = yP(v);
    svg += `<line x1="${pL}" x2="${W-pR}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${pL-10}" y="${(y+4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#64748b" font-family="var(--mono)">${m==='mfu'?v.toFixed(0)+'%':v.toFixed(0)}</text>`;
  }
  const rawPts = rows.map((r,i)=>['baseline','improved','passed'].includes(r.status)&&Number.isFinite(getV(r))?`${xP(i).toFixed(1)},${yP(getV(r)).toFixed(1)}`:null).filter(Boolean);
  if (rawPts.length > 1) svg += `<polyline points="${rawPts.join(' ')}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 3"/>`;
  let best = getV(c.base);
  const fPts = rows.map((r,i) => {
    const v = getV(r);
    if (Number.isFinite(v) && ['baseline','improved','passed'].includes(r.status)) best = higher ? Math.max(best, v) : Math.min(best, v);
    return [xP(i), yP(best)];
  });
  if (fPts.length > 1) {
    const poly = fPts.map(p=>`${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    svg += `<defs><linearGradient id="g3" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#c8102e" stop-opacity=".12"/><stop offset="100%" stop-color="#c8102e" stop-opacity="0"/></linearGradient></defs>`;
    svg += `<polygon points="${pL},${pT+pH} ${poly} ${fPts[fPts.length-1][0].toFixed(1)},${pT+pH}" fill="url(#g3)"/>`;
    svg += `<polyline points="${poly}" fill="none" stroke="#c8102e" stroke-width="2.6"/>`;
  }
  const stride = rows.length > 30 ? 4 : rows.length > 16 ? 2 : 1;
  rows.forEach((r,i) => {
    const cx = xP(i), v = getV(r), bad = !['baseline','improved','passed'].includes(r.status);
    const cy = bad ? (pT+pH-8) : yP(v ?? yMin);
    if (i===0 || i===rows.length-1 || i%stride===0) {
      svg += `<text x="${cx.toFixed(1)}" y="${H-12}" text-anchor="middle" font-size="11" fill="#64748b" font-family="var(--mono)">${esc(r.id)}</text>`;
    }
    if (bad) svg += `<polygon points="${cx},${cy-6} ${cx+6},${cy+5} ${cx-6},${cy+5}" fill="#d97706" stroke="#fff" stroke-width="1.5"/>`;
    else if (r.status==='improved') {
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="#c8102e" stroke="#fff" stroke-width="2"/>`;
      if (r.id===c.winner.id || rows.length<=16) svg += `<text x="${cx.toFixed(1)}" y="${(cy-11).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#c8102e" font-family="var(--mono)">${m==='mfu'?fmt(v,1)+'%':fmt(v,0)}</text>`;
    } else if (r.status==='baseline') svg += `<rect x="${(cx-4.5).toFixed(1)}" y="${(cy-4.5).toFixed(1)}" width="9" height="9" rx="2" fill="#334155" stroke="#fff" stroke-width="1.6"/>`;
    else svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#64748b" stroke="#fff" stroke-width="1.6"/>`;
    svg += `<circle class="pt" data-rid="${esc(r.id)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="transparent" style="cursor:pointer"/>`;
  });
  svg += `</svg>`;
  $('lineChart').innerHTML = svg;
  $('lineChart').querySelectorAll('.pt').forEach(el => {
    const r = rows.find(x => x.id === el.dataset.rid);
    el.onmousemove = ev => showTip(ev, `<b>${esc(r.id)}</b> (${esc(r.op_type)} · ${esc(r.status)})<br>MFU: ${fmt(r.mfu_pct,2)}% · ${fmt(r.step_ms,1)} ms · +${r.diff_add}/-${r.diff_del}行<br>${esc((r.rationale||'').slice(0,80))}`);
    el.onmouseleave = hideTip;
    el.onclick = () => { S.openId = r.id; S.flt = 'all'; switchTab('code'); renderTable(c); };
  });
}

function renderFacts(c) {
  const s = c.stats, cost = c.cost_accounting || {}, doc = c.doctor || {};
  const extra = cost.npu_card_hours_total != null ? `
    <div class="fact"><span>NPU 消耗（有效占比）</span><strong>${fmt(cost.npu_card_hours_total,3)} 卡·时 (${fmt(cost.productive_npu_share_pct,0)}%)</strong></div>
    <div class="fact"><span>异步重叠节省 / 噪声下限</span><strong>${fmt(cost.async_overlap_saved_s||0,1)}s / +${fmt(doc.adaptive_gain_floor_pct||0.15,2)}%</strong></div>` : '';
  $('factGrid').innerHTML = `
    <div class="fact"><span>有效通过 / 总节点</span><strong>${s.passed} / ${s.total_nodes}</strong></div>
    <div class="fact"><span>刷新最优次数</span><strong>${s.improved} 次</strong></div>
    <div class="fact"><span>自修复成功 / 尝试</span><strong>${s.repairs_ok} / ${s.repairs}</strong></div>
    <div class="fact"><span>含 Triton 算子节点</span><strong>${s.triton_nodes} 个</strong></div>
    <div class="fact"><span>总 Token 消耗</span><strong>${fmt(s.total_tokens,0)}</strong></div>${extra}`;
}

function renderTable(c) {
  const rows = c.nodes.filter(r => {
    if (S.flt==='improved') return r.status==='improved' || r.status==='baseline';
    if (S.flt==='passed') return ['baseline','improved','passed'].includes(r.status);
    if (S.flt==='failed') return !['baseline','improved','passed'].includes(r.status) || r.op_type==='repair';
    return true;
  });
  let html = `<table><thead><tr><th>节点</th><th>操作</th><th>父代</th><th>代码改动</th><th>Triton</th><th class="num">MFU</th><th class="num">步时(ms)</th><th class="num">显存(GiB)</th><th>状态</th></tr></thead><tbody>`;
  rows.forEach(r => {
    const open = S.openId === r.id;
    const stCls = r.status==='improved'?'st-imp':r.status==='passed'?'st-ok':r.status==='baseline'?'st-base':'st-warn';
    const tk = ((r.ast_meta||{}).triton_kernels||[]).join(', ') || '—';
    html += `<tr class="data-row ${open?'open':''}" data-rid="${esc(r.id)}">
      <td style="font-family:var(--mono);font-weight:750">${esc(r.id)}${r.dyn_profiled?' *':''}</td>
      <td><span class="op-tag">${esc(r.op_type)}</span></td>
      <td style="font-family:var(--mono);color:var(--muted)">${esc((r.parent_ids||[]).join('+')||'—')}</td>
      <td style="font-family:var(--mono)"><span style="color:var(--green)">+${r.diff_add}</span> / <span style="color:var(--red)">-${r.diff_del}</span></td>
      <td style="font-family:var(--mono);font-size:12px">${esc(tk)}</td>
      <td class="num"><b>${r.mfu_pct!=null?fmt(r.mfu_pct,2)+'%':'—'}</b></td>
      <td class="num">${fmt(r.step_ms,1)}</td>
      <td class="num">${r.peak_gib!=null?fmt(r.peak_gib,1):'—'}</td>
      <td><span class="st ${stCls}">${esc(r.status)}</span></td>
    </tr>`;
    if (open) {
      const errBlock = r.error && Object.keys(r.error).length
        ? `<div style="margin-top:8px;color:var(--red)"><b>错误记录 (${esc(r.error.kind||'')})：</b>${esc(r.error.message||'')}</div>` : '';
      const sm = r.stage_ms || {};
      const stStr = Object.keys(sm).length ? `前向 ${fmt(sm.forward_ms,1)}ms · 反向 ${fmt(sm.backward_ms,1)}ms · 裁剪与更新 ${fmt(sm.clip_step_ms,1)}ms` : '—';
      html += `<tr class="detail-row"><td colspan="9">
        <div><b>改动说明：</b>${esc(r.rationale||'—')}</div>
        <div style="margin-top:5px"><b>阶段耗时：</b>${esc(stStr)} · <b>文件：</b><code>${esc(r.code_file)}</code> · <b>Token：</b>${fmt(r.tokens_used,0)}</div>
        ${errBlock}
        <pre class="diff-pre">${colorDiff(r.diff_vs_parent)}</pre>
      </td></tr>`;
    }
  });
  html += `</tbody></table>`;
  $('nodeTable').innerHTML = html;
  $('nodeTable').querySelectorAll('tr.data-row').forEach(tr => tr.onclick = () => {
    S.openId = (S.openId === tr.dataset.rid) ? null : tr.dataset.rid;
    renderTable(c);
  });
}

function renderProfilerAndMeta(c) {
  const ps = c.profiles || [];
  $('profCard').style.display = ps.length ? 'block' : 'none';
  $('profBars').innerHTML = ps.map(p => `
    <div class="pbar-row">
      <div class="pbar-top"><span>节点 ${esc(p.round)} (MFU ${fmt(p.mfu_pct,2)}%)</span><span style="color:var(--muted)">计算 ${fmt(p.computing,1)}% · 未掩盖通信 ${fmt(p.comm,1)}% · 空闲 ${fmt(p.free,1)}%</span></div>
      <div class="pbar"><div class="pseg" style="width:${p.computing}%;background:#2563eb">${p.computing>14?fmt(p.computing,1)+'%':''}</div><div class="pseg" style="width:${p.comm}%;background:#c8102e">${p.comm>10?fmt(p.comm,1)+'%':''}</div><div class="pseg" style="width:${Math.max(0.5,p.free)}%;background:#cbd5e1"></div></div>
    </div>`).join('');

  const ms = c.meta_evolution || [];
  $('metaCard').style.display = ms.length ? 'block' : 'none';
  $('metaList').innerHTML = ms.map(st => {
    const tel = st.telemetry || {}, wf = st.strategy || {}, nxt = st.next_strategy;
    return `<div class="meta-card">
      <div><b>Stage ${st.stage} · Strategy v${wf.version}</b> ${st.pareto_decision?'· '+esc(st.pareto_decision):''} · 有效率 ${fmt((tel.valid_rate||0)*100,0)}% · 峰值 MFU ${fmt(tel.best_mfu_pct,2)}% · 修复 ${tel.repair_successes||0}/${tel.repair_attempts||0}</div>
      ${nxt?`<div style="margin-top:6px;color:var(--ink2)"><b>Meta-LLM 诊断 (v${wf.version}→v${nxt.version})：</b>${esc(nxt.diagnosis)}</div><pre style="margin:6px 0 0;white-space:pre-wrap;font:12px/1.5 var(--mono);color:var(--muted)">${esc(nxt.playbook)}</pre>`:''}
    </div>`;
  }).join('');
}

function renderVerify(c) {
  const conf = c.confirmation, lc = c.long_converge;
  $('holdoutCard').style.display = (!conf && lc && lc.checkpoints) ? 'none' : 'block';
  if (conf) {
    const fs = (conf.cand_verdicts || {}).final_state || {};
    $('holdoutCard').innerHTML = `
      <div class="card-head"><div><h2>独立种子 AB/BA 复测（Seed ${esc(conf.seed)}）</h2><p class="sub">Base1 → Cand1 → Cand2 → Base2 · 结论：<b>${conf.confirmed?'通过':'未通过'}</b></p></div></div>
      <div class="v-grid">
        <div class="v-box"><span>综合提速</span><strong style="color:var(--green)">+${fmt(conf.combined_gain_pct,2)}%</strong><em>正序 +${fmt(conf.forward_gain_pct,2)}% / 反序 +${fmt(conf.reverse_gain_pct,2)}%</em></div>
        <div class="v-box"><span>复测 MFU</span><strong>${fmt(conf.cand_mfu_pct,2)}%</strong><em>基线 ${fmt(conf.base_mfu_pct,2)}%</em></div>
        <div class="v-box"><span>复测步时</span><strong>${fmt(conf.cand_step_ms,2)} ms</strong><em>基线 ${fmt(conf.base_step_ms,2)} ms</em></div>
        <div class="v-box"><span>全量参数对齐</span><strong>${fs.param_cosine?Number(fs.param_cosine).toFixed(8):'—'}</strong><em>L2_rel=${fs.param_l2_rel?Number(fs.param_l2_rel).toExponential(2):'—'}</em></div>
      </div>`;
  } else {
    $('holdoutCard').innerHTML = `<h2>独立种子 AB/BA 复测</h2><div class="empty">该实验目录未包含 confirmation.json</div>`;
  }
  if (lc && lc.checkpoints) {
    $('longCard').style.display = 'block';
    const ckRows = lc.checkpoints.map(k => `<tr><td class="num">${k.step}</td><td class="num">${fmt(k.base_loss,5)}</td><td class="num">${fmt(k.cand_loss,5)}</td><td class="num">${fmt(k.loss_rel_pct,2)}%</td><td class="num">${fmt(k.base_ms,1)}</td><td class="num">${fmt(k.cand_ms,1)}</td><td class="num">${fmt(k.cand_peak_gib,2)}</td></tr>`).join('');
    $('longCard').innerHTML = `
      <div class="card-head"><div><h2>${lc.steps} 步真实语料长程收敛复核（Seed ${esc(lc.seed)}）</h2><p class="sub">${esc(lc.base_code)} vs ${esc(lc.cand_code)} · 结论：<b>${lc.converged?'通过':'未通过'}</b></p></div></div>
      <div class="v-grid">
        <div class="v-box"><span>${lc.steps} 步持续提速</span><strong style="color:var(--green)">+${fmt(lc.speedup_pct,2)}%</strong><em>${fmt(lc.base_steady_ms,1)} → ${fmt(lc.cand_steady_ms,1)} ms</em></div>
        <div class="v-box"><span>长程稳态 MFU</span><strong>${fmt(lc.cand_mfu_pct,2)}%</strong><em>基线 ${fmt(lc.base_mfu_pct,2)}%</em></div>
        <div class="v-box"><span>末步 Loss 对齐</span><strong>${fmt(lc.final_loss_rel_pct,2)}%</strong><em>均差 ${fmt(lc.mean_loss_rel_pct,2)}% (${fmt(lc.cand_final_loss,4)})</em></div>
        <div class="v-box"><span>Step-${lc.steps} 参数对齐</span><strong>${Number(lc.final_param_cosine).toFixed(8)}</strong><em>L2_rel=${Number(lc.final_param_l2_rel).toExponential(2)}</em></div>
      </div>
      <div class="tbl-wrap"><table><thead><tr><th class="num">Step</th><th class="num">基线 Loss</th><th class="num">候选 Loss</th><th class="num">相对差</th><th class="num">基线 ms</th><th class="num">候选 ms</th><th class="num">峰值 GiB</th></tr></thead><tbody>${ckRows}</tbody></table></div>`;
  } else {
    $('longCard').style.display = 'none';
  }
  const cg = c.checkpoint_gate;
  if (cg) {
    $('ckptCard').style.display = 'block';
    $('ckptCard').innerHTML = `
      <div class="card-head"><div><h2>Checkpoint 保存恢复与 HF 权重兼容门禁</h2><p class="sub">${esc(cg.code)} · Step ${cg.save_step} 保存 → 新进程 Step ${cg.resume_step} 续训 · 结论：<b>${cg.passed?'通过':'未通过'}</b></p></div></div>
      <div class="v-grid">
        <div class="v-box"><span>标准 HF strict 加载</span><strong style="color:${cg.canonical_hf_strict_load?'var(--green)':'var(--red)'}">${cg.canonical_hf_strict_load?'通过':'失败'}</strong><em>反合并: ${esc((cg.unmerge_rules||[]).join(', ')||'无')}</em></div>
        <div class="v-box"><span>续训步 Loss 相对差</span><strong>${Number(cg.loss_rel_diff||0).toExponential(2)}</strong><em>${fmt(cg.ref_next_loss,5)} vs ${fmt(cg.resumed_next_loss,5)}</em></div>
        <div class="v-box"><span>续训步梯度范数差</span><strong>${Number(cg.grad_norm_rel_diff||0).toExponential(2)}</strong><em>${fmt(cg.ref_next_grad_norm,4)} vs ${fmt(cg.resumed_next_grad_norm,4)}</em></div>
        <div class="v-box"><span>续训后全量参数余弦</span><strong>${Number(cg.post_resume_param_cosine||0).toFixed(8)}</strong><em>L2_rel=${Number(cg.post_resume_param_l2_rel||0).toExponential(2)}</em></div>
      </div>`;
  } else {
    $('ckptCard').style.display = 'none';
  }
  $('winCodeTitle').textContent = `最优候选完整源码（${c.winner.id} · ${c.winner.code_file}）`;
  $('winCodePre').textContent = c.winner_code || '（未找到源码文件）';
}

function render() {
  const c = cur(); if (!c) return;
  $('title').textContent = `RSI v3 代码级自演化验收报告 · ${c.id}`;
  $('metaLine').textContent = `起点=${c.seed_name||'seed.py'} · Batch=${c.config.batch} · GA=${c.config.grad_accum||1} · Seq=${c.config.seq} · 数据=${c.config.dataset} · 节点数=${c.stats.total_nodes} · 模型=${c.config.model}`;
  renderKPIs(c); renderChart(c); renderFacts(c); renderTable(c); renderProfilerAndMeta(c); renderVerify(c);
}
initUI(); render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static Code-Level RSI v3 acceptance report")
    parser.add_argument("--campaign", type=Path, default=None)
    parser.add_argument("--scan", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.campaign:
        parsed = parse_v3_dir(args.campaign)
        if not parsed:
            raise FileNotFoundError(f"campaign_v3.json not found in {args.campaign}")
        campaigns = [parsed]
        out_path = args.out or (args.campaign / "report.html")
    else:
        scan_root = args.scan or (repo_root / "evidence" / "v3")
        campaigns = discover_v3_campaigns(scan_root)
        if not campaigns:
            raise FileNotFoundError(f"no campaign_v3.json found under {scan_root}")
        out_path = args.out or (repo_root / "evidence" / "v3" / "index.html")

    html = render_v3_html(campaigns)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated RSI v3 code-diff report: {out_path} ({len(html):,} bytes, {len(campaigns)} campaigns)")

    if args.serve:
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(out_path.parent))
        print(f"Serving at http://127.0.0.1:{args.port}/{out_path.name}")
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            server.serve_forever()


if __name__ == "__main__":
    main()
