"""Self-hosted local web dashboard for Loop30 training & diagnostics (zero CDN dependencies).

Features:
  - Interactive hover crosshairs & exact readout tooltips on every chart
  - Multi-run comparison scoreboard (Stage 1 / Stage 2A / Stage 2B / custom kernel runs)
  - Toggleable X-axis (Cumulative FLOPs / Tokens / Steps / Wall-Clock), client-side EMA smoothing,
    Log-Y & "Clip Step-0 Spike" Y-axis controls
  - Dedicated Loop30 diagnostics: 16-gate openness (Pass 1/Pass 2 filter), Relative Residual Update,
    Cross-Pass Update Cosine Similarity (separate Y-axis), Gate Selectivity (std), and Pass-2 Local
    Attention Mass vs. Uniform Drowning Curve
  - Flagship 2D Pointer-Chasing Heatmap (raw accuracy OR Loop30 - Baseline delta mode!) & 4-Way Gate Ablation

Start on popos:
    uv run python -m hula.dashboard --runs-dir runs --port 8787

View on Mac via SSH tunnel:
    ssh -N -L 8787:127.0.0.1:8787 popos
    open http://localhost:8787
"""

from __future__ import annotations

import argparse
import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


def _read_jsonl(path: Path, max_points: int = 5000) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if len(rows) > max_points:
        step = max(1, len(rows) // max_points)
        sampled = rows[::step]
        if sampled[-1] is not rows[-1]:
            sampled.append(rows[-1])
        return sampled
    return rows


def _is_run_dir(d: Path) -> bool:
    return (d / "config.json").exists() or (d / "metrics.jsonl").exists() or (d / "evals.jsonl").exists()


def _iter_run_dirs(runs_dir: Path) -> list[tuple[str, Path]]:
    """Discover both flat legacy runs/<run>/ and multi-model runs/<arch>/<run>/ directories."""
    if not runs_dir.exists():
        return []
    found: list[tuple[str, Path]] = []
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        if _is_run_dir(d):
            found.append((d.name, d))
        else:
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and _is_run_dir(sub):
                    found.append((f"{d.name}/{sub.name}", sub))
    return found


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.exists():
        return []
    now = time.time()
    out: list[dict[str, Any]] = []
    for run_id, d in _iter_run_dirs(runs_dir):
        cfg_p = d / "config.json"
        metrics_p = d / "metrics.jsonl"
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        metrics = _read_jsonl(metrics_p)
        last = metrics[-1] if metrics else {}
        val_rows = [r for r in metrics if "val_loss" in r]
        best_val = min((r["val_loss"] for r in val_rows), default=None)
        last_val_row = val_rows[-1] if val_rows else {}
        arch = cfg.get("arch") or cfg.get("model", {}).get("arch") or (run_id.split("/")[0] if "/" in run_id else "loop30")
        total_steps = int(cfg.get("total_steps", 0) or 0)
        last_step = int(last.get("step", 0) or 0)
        if last.get("ts") is not None:
            last_ts = float(last["ts"])
        elif metrics_p.exists():
            last_ts = metrics_p.stat().st_mtime
        elif cfg_p.exists():
            last_ts = cfg_p.stat().st_mtime
        else:
            last_ts = d.stat().st_mtime
        age_sec = max(0.0, now - last_ts)

        if total_steps > 0 and last_step >= total_steps:
            status = "completed"
        elif (last_step > 0 and age_sec < 120.0) or (last_step == 0 and age_sec < 240.0):
            status = "active"
        else:
            status = "stopped"

        out.append(
            {
                "name": run_id,
                "arch": arch,
                "stage": cfg.get("stage", "custom"),
                "mode": cfg.get("model", {}).get("mode", "one_pass"),
                "status": status,
                "age_sec": age_sec,
                "last_ts": last_ts,
                "eta_sec": last.get("eta_sec"),
                "param_count": cfg.get("param_count", 0),
                "total_steps": total_steps,
                "last_step": last_step,
                "tokens_seen": last.get("tokens_seen", 0),
                "wall_sec": last.get("wall_sec", 0.0),
                "lr": last.get("lr"),
                "last_loss": last.get("train_loss_ema", last.get("train_loss", last.get("val_loss"))),
                "best_val": best_val,
                "last_val": last_val_row.get("val_loss"),
                "last_val_prose": last_val_row.get("val_loss_prose"),
                "last_val_code": last_val_row.get("val_loss_code"),
                "last_val_synth": last_val_row.get("val_loss_synth"),
                "tok_per_sec": last.get("tok_per_sec"),
                "tflops": last.get("tflops"),
                "vram_peak_mib": last.get("vram_peak_mib"),
                "gpu_temp_c": last.get("gpu_temp_c"),
                "gpu_power_w": last.get("gpu_power_w"),
                "gpu_util_pct": last.get("gpu_util_pct"),
                "gate_lr_mult": cfg.get("gate_lr_mult", 1.0),
                "gate_bias_lr_mult": cfg.get("gate_bias_lr_mult"),
                "created_at": cfg.get("created_at", d.stat().st_mtime),
            }
        )
    out.sort(key=lambda r: (0 if r["status"] == "active" else 1, -r["created_at"]))
    return out


def load_run_payload(runs_dir: Path, run_name: str) -> dict[str, Any] | None:
    root = runs_dir.resolve()
    d = (runs_dir / run_name).resolve()
    if root not in d.parents or not d.exists() or not d.is_dir():
        return None
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    metrics = _read_jsonl(d / "metrics.jsonl")
    evals = _read_jsonl(d / "evals.jsonl")
    return {"name": run_name, "config": cfg, "metrics": metrics, "evals": evals}


def list_inspections(runs_dir: Path) -> list[dict[str, Any]]:
    """Discover all X-Ray inspection reports (`inspect/<step>/<tier>/report.json`) under runs/."""
    if not runs_dir.exists():
        return []
    root = runs_dir.resolve()
    found: list[dict[str, Any]] = []
    for rp in sorted(root.rglob("inspect/*/*/report.json")):
        try:
            rel = str(rp.relative_to(root))
            data = json.loads(rp.read_text(encoding="utf-8"))
            meta = data.get("meta", {})
            du = data.get("dead_units", {}).get("totals", {})
            jac = data.get("jacobian", {})
            found.append(
                {
                    "id": rel,
                    "run": str(rp.parents[3].relative_to(root)),
                    "arch": meta.get("arch", "unknown"),
                    "mode": meta.get("mode", ""),
                    "step": meta.get("step", 0),
                    "tier": meta.get("tier", rp.parent.name),
                    "ts": meta.get("ts", rp.stat().st_mtime),
                    "dead_frac": du.get("mlp_dead_frac"),
                    "spectral_radius": jac.get("mean_spectral_radius"),
                }
            )
        except Exception:
            continue
    found.sort(key=lambda r: r["ts"], reverse=True)
    return found


def load_inspection_report(runs_dir: Path, report_id: str) -> dict[str, Any] | None:
    root = runs_dir.resolve()
    p = (runs_dir / report_id).resolve()
    if root not in p.parents or not p.is_file() or p.name != "report.json":
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


XRAY_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Hula — X-Ray Inspector</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, ui-monospace, monospace; background: #0a0e17; color: #e6edf7; font-size: 12px; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 16px; background: #111827; border-bottom: 1px solid #26334d; }
  select, a, button { background: #182236; color: #e6edf7; border: 1px solid #26334d; border-radius: 6px; padding: 5px 10px; font-size: 12px; text-decoration: none; cursor: pointer; }
  .diff-bar { display: none; padding: 10px 16px; background: #0f1626; border-bottom: 1px solid #26334d; overflow-x: auto; }
  table { border-collapse: collapse; font-size: 12px; width: 100%; max-width: 1100px; }
  th, td { padding: 4px 10px; border-bottom: 1px solid #26334d; text-align: left; }
  th { color: #8ea0bd; }
  iframe { width: 100%; height: calc(100vh - 50px); border: none; display: block; }
</style>
</head>
<body>
<div class="bar">
  <a href="/">← Mission Control</a>
  <b>Primary X-Ray:</b>
  <select id="rep-sel"></select>
  <b>Compare With:</b>
  <select id="cmp-sel"><option value="">(none)</option></select>
</div>
<div id="diff-bar" class="diff-bar"></div>
<iframe id="frame"></iframe>
<script>
async function boot() {
  const res = await fetch('/api/inspections');
  const items = await res.json();
  const sel = document.getElementById('rep-sel');
  const cmp = document.getElementById('cmp-sel');
  if (!items.length) {
    sel.innerHTML = '<option>No inspection reports yet — run shared.inspection.runner</option>';
    return;
  }
  const opts = items.map(r => `<option value="${r.id}">${r.run} [${r.arch} ${r.mode}] step=${r.step} (${r.tier}) ρ=${(r.spectral_radius||0).toFixed(2)}</option>`).join('');
  sel.innerHTML = opts;
  cmp.innerHTML = '<option value="">(none)</option>' + opts;
  if (items.length >= 2) cmp.value = items[1].id;

  async function renderDiff() {
    const aId = sel.value, bId = cmp.value;
    const box = document.getElementById('diff-bar');
    if (!aId || !bId || aId === bId) { box.style.display = 'none'; return; }
    const [ra, rb] = await Promise.all([
      fetch('/api/inspection/' + encodeURIComponent(aId)).then(r => r.json()),
      fetch('/api/inspection/' + encodeURIComponent(bId)).then(r => r.json()),
    ]);
    const row = (lbl, va, vb) => `<tr><td>${lbl}</td><td><b>${va}</b></td><td>${vb}</td></tr>`;
    const fmtP = x => x == null ? '—' : (x * 100).toFixed(1) + '%';
    const fmtF = x => x == null ? '—' : x.toFixed(4);
    const pruneAt = (r, target) => {
      const pc = (r.dead_units || {}).pruning_curve || [];
      const m = pc.find(x => Math.abs(x.prune_frac - target) < 0.04);
      return m ? ((m.delta_loss >= 0 ? '+' : '') + m.delta_loss.toFixed(4)) : '—';
    };
    box.style.display = 'block';
    box.innerHTML = `<table>
      <tr><th>Metric</th><th>Primary: ${ra.meta.arch} (${ra.meta.mode})</th><th>Compare: ${rb.meta.arch} (${rb.meta.mode})</th></tr>
      ${row('Parameters', ra.meta.param_count.toLocaleString(), rb.meta.param_count.toLocaleString())}
      ${row('Val Loss (scan batches)', fmtF(ra.dead_units.base_val_loss), fmtF(rb.dead_units.base_val_loss))}
      ${row('Dead MLP Neurons', fmtP(ra.dead_units.totals.mlp_dead_frac), fmtP(rb.dead_units.totals.mlp_dead_frac))}
      ${row('Low-Taylor MLP Neurons (<1% med)', fmtP(ra.dead_units.totals.mlp_low_importance_frac), fmtP(rb.dead_units.totals.mlp_low_importance_frac))}
      ${row('Verified Prune 20% ΔLoss', pruneAt(ra, 0.20), pruneAt(rb, 0.20))}
      ${row('Verified Prune 50% ΔLoss', pruneAt(ra, 0.50), pruneAt(rb, 0.50))}
      ${row('Core Jacobian ρ(J_F)', fmtF(ra.jacobian.mean_spectral_radius), fmtF(rb.jacobian.mean_spectral_radius))}
      ${row('Expansive Modes |λ|>1.05', fmtP(ra.jacobian.mean_expansive_frac), fmtP(rb.jacobian.mean_expansive_frac))}
    </table>`;
  }
  const load = () => {
    document.getElementById('frame').src = '/xray/view/' + encodeURIComponent(sel.value);
    renderDiff();
  };
  sel.onchange = load;
  cmp.onchange = renderDiff;
  load();
}
boot();
</script>
</body>
</html>
"""


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Hula — Loop30 Mission Control</title>
<style>
  :root {
    --bg: #0a0e17; --panel: #111827; --panel2: #182236; --border: #26334d;
    --text: #e6edf7; --muted: #8ea0bd; --accent: #58a6ff; --green: #3fb950;
    --amber: #d29922; --red: #f85149; --purple: #bc8cff; --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, ui-monospace, monospace;
         background: var(--bg); color: var(--text); font-size: 13px; }
  header { position: sticky; top: 0; z-index: 20; display: flex; flex-wrap: wrap; align-items: center;
           justify-content: space-between; gap: 10px; padding: 10px 18px;
           background: rgba(17, 24, 39, 0.96); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 15px; letter-spacing: 0.3px; display: flex; align-items: center; gap: 8px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.pulse { animation: pulse 1.6s ease-in-out infinite; }
  .dot.idle { background: #5a6a85; box-shadow: none; animation: none; }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.45; transform: scale(0.85); } }
  .live-banner { background: linear-gradient(135deg, rgba(22, 66, 40, 0.55), rgba(17, 24, 39, 0.96));
                 border: 1px solid rgba(63, 185, 80, 0.65); border-radius: 10px; padding: 12px 16px;
                 box-shadow: 0 0 18px rgba(63, 185, 80, 0.12); }
  .live-banner.idle { background: var(--panel); border-color: var(--border); box-shadow: none; padding: 9px 14px; }
  .live-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .live-title { display: flex; flex-wrap: wrap; align-items: center; gap: 9px; font-size: 14px; font-weight: 700; }
  .live-stats { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; font-size: 12px; color: var(--muted); }
  .live-stats b { color: var(--text); }
  .badge { display: inline-flex; align-items: center; gap: 5px; padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.3px; }
  .badge-live { background: rgba(63, 185, 80, 0.2); color: #56d364; border: 1px solid rgba(63, 185, 80, 0.6); }
  .badge-done { background: rgba(88, 166, 255, 0.14); color: #79c0ff; border: 1px solid rgba(88, 166, 255, 0.35); }
  .badge-stop { background: rgba(210, 153, 34, 0.15); color: #e3b341; border: 1px solid rgba(210, 153, 34, 0.4); }
  .pill.live-pill { border-color: rgba(63, 185, 80, 0.75); box-shadow: 0 0 8px rgba(63, 185, 80, 0.2); }
  tr.live-row { background: rgba(63, 185, 80, 0.11); }
  tr.live-row td:first-child { font-weight: 700; color: #7ee787; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, button, label { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
                          border-radius: 6px; padding: 4px 8px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  label { display: inline-flex; align-items: center; gap: 5px; }
  input[type=range] { width: 76px; accent-color: var(--accent); }
  .container { padding: 14px 18px 28px; display: flex; flex-direction: column; gap: 14px; max-width: 1700px; margin: 0 auto; }
  .strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi .k { color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .v { font-size: 18px; font-weight: 700; margin-top: 3px; }
  .kpi .s { color: var(--muted); font-size: 11px; margin-top: 2px; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; position: relative; }
  .card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
  .card-head h2 { margin: 0; font-size: 13px; color: var(--text); }
  .sub { color: var(--muted); font-size: 11px; }
  .canvas-wrap { position: relative; }
  canvas { width: 100%; height: 260px; display: block; background: #0c1220; border-radius: 6px; cursor: crosshair; }
  .tooltip { position: absolute; pointer-events: none; display: none; background: rgba(10, 14, 23, 0.94);
             border: 1px solid var(--accent); border-radius: 6px; padding: 6px 9px; font-size: 11px;
             line-height: 1.45; z-index: 15; white-space: nowrap; box-shadow: 0 4px 14px rgba(0,0,0,0.45); }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px; font-size: 11px; color: var(--muted); }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .run-pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill { padding: 4px 9px; border-radius: 999px; border: 1px solid var(--border);
          background: var(--panel2); font-size: 11px; cursor: pointer; user-select: none; }
  .pill.active { border-color: var(--accent); background: #193052; color: #fff; }
  .pill .dot-sm { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 5px; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px; }
  th, td { border: 1px solid var(--border); padding: 5px 8px; text-align: right; }
  th { background: var(--panel2); color: var(--muted); font-weight: 600; }
  td:first-child, th:first-child { text-align: left; }
  tr.primary-row { background: rgba(88, 166, 255, 0.10); }
  .hm-cell { text-align: center; font-weight: 600; }
  .prog-bar { height: 6px; background: #1c263d; border-radius: 4px; overflow: hidden; margin-top: 6px; }
  .prog-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--cyan)); width: 0%; }
  .tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; background: #1c2942; color: var(--cyan); }
</style>
</head>
<body>
<header>
  <div>
    <h1><span class="dot" id="live-dot"></span>Project Hula &mdash; Loop30 Mission Control</h1>
    <div class="sub" id="kernel-line">Watching runs/...</div>
  </div>
  <div class="controls">
    <label>Primary: <select id="primary-run"></select></label>
    <label>Baseline: <select id="baseline-run"></select></label>
    <label>X-Axis:
      <select id="x-axis">
        <option value="cumulative_flops">Cumulative FLOPs</option>
        <option value="tokens_seen">Tokens Seen</option>
        <option value="step">Steps</option>
        <option value="wall_sec">Wall-Clock (min)</option>
      </select>
    </label>
    <label>Loss:
      <select id="loss-metric">
        <option value="val_loss">Val Loss (Overall)</option>
        <option value="train_loss_ema">Train Loss (EMA)</option>
        <option value="train_loss">Train Loss (Raw)</option>
        <option value="val_loss_prose">Val Loss (Prose)</option>
        <option value="val_loss_code">Val Loss (Code)</option>
        <option value="val_loss_synth">Val Loss (Synth)</option>
      </select>
    </label>
    <label title="Client-side exponential smoothing">Smooth: <input type="range" id="smooth" min="0" max="0.92" step="0.04" value="0" /><span id="smooth-val">0.00</span></label>
    <label><input type="checkbox" id="clip-step0" checked /> Clip Step-0</label>
    <label><input type="checkbox" id="follow-live" checked /> Follow Active</label>
    <label><input type="checkbox" id="auto-refresh" checked /> Live</label>
    <button id="refresh-btn">Refresh</button>
    <a href="/xray" style="background:var(--panel2);color:var(--cyan);border:1px solid var(--border);border-radius:6px;padding:4px 9px;font-size:12px;text-decoration:none;">X-Ray →</a>
  </div>
</header>

<div class="container">
  <div class="live-banner idle" id="live-banner">
    <div class="live-top">
      <div class="live-title" id="live-title">Checking active training runs...</div>
      <div id="live-actions"></div>
    </div>
    <div class="live-stats" id="live-stats"></div>
    <div class="prog-bar" id="live-prog-wrap" style="display:none; height:8px; margin-top:8px;"><div class="prog-fill" id="live-prog" style="background:linear-gradient(90deg, var(--green), var(--cyan));"></div></div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>Runs Comparison Scoreboard &amp; Overlay Selector</h2>
      <span class="sub" id="run-count">0 runs</span>
    </div>
    <div class="run-pills" id="run-pills"></div>
    <div id="scoreboard-box"></div>
  </div>

  <div class="strip">
    <div class="kpi"><div class="k">Primary Run / Step</div><div class="v" id="kpi-step">-</div><div class="prog-bar"><div class="prog-fill" id="kpi-prog"></div></div></div>
    <div class="kpi"><div class="k">Loss (Val / Train EMA)</div><div class="v" id="kpi-loss">-</div><div class="s" id="kpi-loss-sub">-</div></div>
    <div class="kpi"><div class="k">Throughput &amp; MFU</div><div class="v" id="kpi-tps">-</div><div class="s" id="kpi-tflops">-</div></div>
    <div class="kpi"><div class="k">RTX 5070 Ti VRAM</div><div class="v" id="kpi-vram">-</div><div class="s" id="kpi-vram-sub">-</div></div>
    <div class="kpi"><div class="k">GPU Temp / Power</div><div class="v" id="kpi-pwr">-</div><div class="s" id="kpi-util">-</div></div>
    <div class="kpi"><div class="k">Elapsed / ETA</div><div class="v" id="kpi-eta">-</div><div class="s" id="kpi-lr">-</div></div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head"><h2>Multi-Run Loss Comparison</h2><span class="sub" id="loss-sub">-</span></div>
      <div class="canvas-wrap"><canvas id="c-loss"></canvas><div class="tooltip" id="tt-loss"></div></div>
      <div class="legend" id="leg-loss"></div>
    </div>
    <div class="card">
      <div class="card-head"><h2>Pass-2 Local Attention Mass vs. Context Position</h2><span class="sub">vs. uniform drowning-out curve (50% &rarr; 5.9%)</span></div>
      <div class="canvas-wrap"><canvas id="c-local-mass"></canvas><div class="tooltip" id="tt-local-mass"></div></div>
      <div class="legend" id="leg-local-mass"></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head">
        <h2>Loop30 16-Gate Openness &mdash; Mean &sigma;(w&top;z + b)</h2>
        <select id="gate-filter">
          <option value="p2">Pass 2 Only (8 gates)</option>
          <option value="all">All 16 Gates (P1 + P2)</option>
          <option value="p1">Pass 1 Only (8 gates)</option>
        </select>
      </div>
      <div class="canvas-wrap"><canvas id="c-gates"></canvas><div class="tooltip" id="tt-gates"></div></div>
      <div class="legend" id="leg-gates"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <h2>Pass-2 Relative Residual Update &amp; Cross-Pass Cosine</h2>
        <select id="upd-mode">
          <option value="rel_update">Relative Update: RMS(gF(z)) / RMS(x)</option>
          <option value="p1_p2_cos">Cross-Pass Cosine: cos(u1, u2)</option>
          <option value="std">Gate Selectivity: Std Across Tokens</option>
          <option value="w_norm">Gate Vector Norm: ||w||&#8322;</option>
          <option value="bias">Gate Scalar Bias: b</option>
        </select>
      </div>
      <div class="canvas-wrap"><canvas id="c-rel-upd"></canvas><div class="tooltip" id="tt-rel-upd"></div></div>
      <div class="legend" id="leg-rel-upd"></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head"><h2>Residual Stream RMS Norms Across Blocks &amp; Passes</h2><span class="sub">Detects recurrent blowup or collapse</span></div>
      <div class="canvas-wrap"><canvas id="c-resid"></canvas><div class="tooltip" id="tt-resid"></div></div>
      <div class="legend" id="leg-resid"></div>
    </div>
    <div class="card">
      <div class="card-head"><h2>Optimization Stability (Per-Group Grad Norms)</h2><span class="sub">embed / in_out / core / gates</span></div>
      <div class="canvas-wrap"><canvas id="c-grads"></canvas><div class="tooltip" id="tt-grads"></div></div>
      <div class="legend" id="leg-grads"></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head"><h2>Evaluation</h2>
        <select id="eval-suite" aria-label="Evaluation suite">
          <option value="">Latest</option><option value="quick">Quick</option><option value="mid">Mid</option>
        </select>
      </div>
      <div id="suite-scores" class="sub"></div>
      <h2>Gate ablation</h2>
      <div id="ablation-box" class="sub">No eval results logged yet.</div>
    </div>
    <div class="card">
      <div class="card-head">
        <h2>Flagship 2D Pointer-Chasing Accuracy Heatmap</h2>
        <select id="hm-mode">
          <option value="delta">Delta (Primary &minus; Baseline)</option>
          <option value="raw">Primary Raw Accuracy</option>
        </select>
      </div>
      <div id="heatmap-box" class="sub">No pointer-chasing grid eval logged yet.</div>
    </div>
  </div>
</div>

<script>
const PALETTE = ["#58a6ff","#3fb950","#f78166","#d29922","#bc8cff","#39c5cf","#ff7b72","#79c0ff","#56d364","#e3b341","#d2a8ff","#ffa657"];
let allRuns = [];
let selectedRuns = new Set();
let runCache = {};
const chartMeta = {};

function savePrefs() {
  try {
    localStorage.setItem("hula_prefs", JSON.stringify({
      xAxis: document.getElementById("x-axis").value,
      lossMetric: document.getElementById("loss-metric").value,
      smooth: document.getElementById("smooth").value,
      clipStep0: document.getElementById("clip-step0").checked,
      gateFilter: document.getElementById("gate-filter").value,
      updMode: document.getElementById("upd-mode").value,
      hmMode: document.getElementById("hm-mode").value,
    }));
  } catch (_) {}
}
function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem("hula_prefs") || "{}");
    if (p.xAxis) document.getElementById("x-axis").value = p.xAxis;
    if (p.lossMetric) document.getElementById("loss-metric").value = p.lossMetric;
    if (p.smooth !== undefined) {
      document.getElementById("smooth").value = p.smooth;
      document.getElementById("smooth-val").textContent = Number(p.smooth).toFixed(2);
    }
    if (p.clipStep0 !== undefined) document.getElementById("clip-step0").checked = p.clipStep0;
    if (p.gateFilter) document.getElementById("gate-filter").value = p.gateFilter;
    if (p.updMode) document.getElementById("upd-mode").value = p.updMode;
    if (p.hmMode) document.getElementById("hm-mode").value = p.hmMode;
  } catch (_) {}
}

function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const a = Math.abs(v);
  if (a >= 1e15) return (v/1e15).toFixed(2) + " PF";
  if (a >= 1e12) return (v/1e12).toFixed(2) + " T";
  if (a >= 1e9)  return (v/1e9).toFixed(2) + " B";
  if (a >= 1e6)  return (v/1e6).toFixed(1) + " M";
  if (a >= 1e3)  return (v/1e3).toFixed(1) + " k";
  return Number(v).toFixed(a < 0.01 && a > 0 ? 5 : 4);
}
function fmtDur(sec) {
  if (!sec || sec < 0) return "-";
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  const h = Math.floor(m / 60);
  return h > 0 ? `${h}h ${m%60}m` : `${m}m ${s}s`;
}
function smoothPts(pts, alpha) {
  if (!alpha || alpha <= 0 || pts.length <= 2) return pts;
  let ema = 0, w = 0;
  return pts.map(([x, y]) => {
    ema = alpha * ema + (1 - alpha) * y;
    w = alpha * w + (1 - alpha);
    return [x, ema / w];
  });
}

function drawLineChart(canvasId, legendId, tooltipId, seriesList, opts = {}) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.floor(rect.height * dpr);
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 56, r: 16, t: 14, b: 28 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  const valid = seriesList.filter(s => s.pts && s.pts.length > 0);
  document.getElementById(legendId).innerHTML = valid
    .map(s => `<span class="leg-item"><span class="swatch" style="background:${s.color}"></span>${s.label}</span>`).join("");

  if (valid.length === 0) {
    ctx.fillStyle = "#6e7f9c"; ctx.font = "12px monospace";
    ctx.fillText("Waiting for telemetry...", pad.l + 10, pad.t + 30);
    chartMeta[canvasId] = null;
    return;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const s of valid) {
    for (const [x, y] of s.pts) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  }
  if (opts.yMin !== undefined) minY = opts.yMin;
  if (opts.yMax !== undefined) maxY = opts.yMax;
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 0.05; maxY += 0.05; }
  const yPad = (maxY - minY) * 0.07;
  if (opts.yMin === undefined) minY -= yPad;
  if (opts.yMax === undefined) maxY += yPad;

  const sx = x => pad.l + ((x - minX) / (maxX - minX)) * plotW;
  const sy = y => pad.t + plotH - ((y - minY) / (maxY - minY)) * plotH;

  ctx.strokeStyle = "#1d2942"; ctx.lineWidth = 1;
  ctx.fillStyle = "#8ea0bd"; ctx.font = "10px monospace";
  for (let i = 0; i <= 4; i++) {
    const gy = pad.t + (plotH * i) / 4;
    const val = maxY - ((maxY - minY) * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(W - pad.r, gy); ctx.stroke();
    ctx.fillText(fmtNum(val), 4, gy + 3);
  }
  if (opts.xLabels) {
    opts.xLabels.forEach((lbl, idx) => {
      const gx = sx(idx);
      ctx.fillText(lbl, Math.max(pad.l, gx - 18), H - 8);
    });
  } else {
    for (let i = 0; i <= 4; i++) {
      const gx = pad.l + (plotW * i) / 4;
      const val = minX + ((maxX - minX) * i) / 4;
      ctx.fillText(fmtNum(val), gx - 18, H - 8);
    }
  }

  for (const s of valid) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.9;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    s.pts.forEach(([x, y], i) => {
      const px = sx(x), py = sy(y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    if (s.pts.length <= 24) {
      ctx.fillStyle = s.color;
      s.pts.forEach(([x, y]) => {
        ctx.beginPath(); ctx.arc(sx(x), sy(y), 2.5, 0, Math.PI * 2); ctx.fill();
      });
    }
  }
  ctx.setLineDash([]);

  chartMeta[canvasId] = { valid, minX, maxX, minY, maxY, pad, plotW, plotH, W, H, opts, tooltipId, legendId };
  if (!canvas.dataset.boundHover) {
    canvas.dataset.boundHover = "1";
    canvas.addEventListener("mousemove", ev => handleHover(canvasId, ev));
    canvas.addEventListener("mouseleave", () => {
      const m = chartMeta[canvasId];
      if (m) document.getElementById(m.tooltipId).style.display = "none";
    });
  }
}

function handleHover(canvasId, ev) {
  const m = chartMeta[canvasId];
  if (!m) return;
  const canvas = document.getElementById(canvasId);
  const rect = canvas.getBoundingClientRect();
  const mx = ev.clientX - rect.left;
  const tt = document.getElementById(m.tooltipId);
  if (mx < m.pad.l || mx > m.W - m.pad.r) { tt.style.display = "none"; return; }
  const targetX = m.minX + ((mx - m.pad.l) / m.plotW) * (m.maxX - m.minX);
  const lines = [];
  const xLabel = m.opts.xLabels ? (m.opts.xLabels[Math.round(targetX)] || Math.round(targetX)) : fmtNum(targetX);
  lines.push(`<b>X: ${xLabel}</b>`);
  for (const s of m.valid) {
    let best = s.pts[0], bestD = Math.abs(s.pts[0][0] - targetX);
    for (const p of s.pts) {
      const d = Math.abs(p[0] - targetX);
      if (d < bestD) { bestD = d; best = p; }
    }
    lines.push(`<span style="color:${s.color}">&#9632;</span> ${s.label}: <b>${fmtNum(best[1])}</b>`);
  }
  tt.innerHTML = lines.join("<br/>");
  tt.style.display = "block";
  const left = mx + 14 + tt.offsetWidth > m.W ? Math.max(4, mx - tt.offsetWidth - 14) : mx + 14;
  tt.style.left = `${left}px`;
  tt.style.top = `10px`;
}

function getXVal(row, axis) {
  if (axis === "wall_sec") return (row.wall_sec || 0) / 60.0;
  return row[axis] ?? row.step ?? 0;
}

function fmtAge(sec) {
  if (sec === null || sec === undefined) return "-";
  if (sec < 60) return `${Math.round(sec)}s ago`;
  if (sec < 3600) return `${Math.round(sec / 60)}m ago`;
  return `${(sec / 3600).toFixed(1)}h ago`;
}

function statusBadge(r) {
  if (r.status === "active") return `<span class="badge badge-live"><span class="dot pulse" style="width:6px;height:6px;"></span>LIVE &middot; ${fmtAge(r.age_sec)}</span>`;
  if (r.status === "completed") return `<span class="badge badge-done">DONE</span>`;
  return `<span class="badge badge-stop">STOPPED</span>`;
}

function renderActiveBanner() {
  const banner = document.getElementById("live-banner");
  const title = document.getElementById("live-title");
  const actions = document.getElementById("live-actions");
  const stats = document.getElementById("live-stats");
  const progWrap = document.getElementById("live-prog-wrap");
  const progFill = document.getElementById("live-prog");
  const hdrDot = document.getElementById("live-dot");

  const activeRuns = allRuns.filter(r => r.status === "active");
  if (activeRuns.length === 0) {
    banner.className = "live-banner idle";
    hdrDot.className = "dot idle";
    const latest = allRuns[0];
    title.innerHTML = `<span class="badge badge-done">IDLE</span><span style="font-weight:500;color:var(--muted);">No training run currently active${latest ? ` &mdash; latest completed: <b style="color:var(--text)">${latest.name}</b> (${fmtAge(latest.age_sec)})` : ""}</span>`;
    actions.innerHTML = "";
    stats.innerHTML = "";
    progWrap.style.display = "none";
    return;
  }

  const r = activeRuns[0];
  const pct = r.total_steps > 0 ? Math.min(100, (100 * r.last_step) / r.total_steps) : 0;
  banner.className = "live-banner";
  hdrDot.className = "dot pulse";
  const stageLabel = r.last_step === 0 ? "compiling / step 0" : `step ${r.last_step.toLocaleString()} / ${r.total_steps.toLocaleString()} (${pct.toFixed(1)}%)`;
  title.innerHTML = `<span class="badge badge-live"><span class="dot pulse" style="width:7px;height:7px;"></span>TRAINING NOW</span>`
    + `<span>${r.name}</span>`
    + `<span class="sub">(${r.mode} &middot; ${stageLabel} &middot; updated ${fmtAge(r.age_sec)})</span>`
    + (activeRuns.length > 1 ? `<span class="tag">+${activeRuns.length - 1} other active</span>` : "");

  const primaryName = document.getElementById("primary-run").value;
  actions.innerHTML = primaryName !== r.name
    ? `<button id="btn-focus-live">Focus in Charts</button>`
    : `<span class="sub" style="color:#7ee787;">Showing in primary charts</span>`;
  const btn = document.getElementById("btn-focus-live");
  if (btn) {
    btn.onclick = async () => {
      document.getElementById("follow-live").checked = true;
      document.getElementById("primary-run").value = r.name;
      selectedRuns.add(r.name);
      await fetchNeeded();
      renderAll();
    };
  }

  stats.innerHTML =
    `<span>Tokens: <b>${fmtNum(r.tokens_seen)}</b></span>`
    + `<span>Loss: <b>${r.last_loss != null ? r.last_loss.toFixed(4) : "-"}</b>${r.last_val != null ? ` (val ${r.last_val.toFixed(4)})` : ""}</span>`
    + `<span>Speed: <b>${r.tok_per_sec ? (r.tok_per_sec/1e3).toFixed(1)+"k tok/s" : "-"}</b>${r.tflops ? ` (${r.tflops.toFixed(1)} TF/s)` : ""}</span>`
    + `<span>GPU: <b>${r.gpu_temp_c != null ? r.gpu_temp_c.toFixed(0)+"°C" : "-"} / ${r.gpu_power_w != null ? r.gpu_power_w.toFixed(0)+"W" : "-"}</b>${r.vram_peak_mib ? ` &middot; ${(r.vram_peak_mib/1024).toFixed(2)} GiB` : ""}</span>`
    + `<span>Elapsed / ETA: <b>${fmtDur(r.wall_sec)} / ${fmtDur(r.eta_sec)}</b></span>`;
  progWrap.style.display = "block";
  progFill.style.width = `${pct.toFixed(1)}%`;
}

function renderScoreboard(primaryName) {
  const box = document.getElementById("scoreboard-box");
  if (!allRuns.length) { box.innerHTML = ""; return; }
  let html = "<table><tr><th>Run</th><th>Status</th><th>Mode</th><th>Steps</th><th>Tokens</th><th>Best Val</th><th>Last Val (P / C / S)</th><th>Tok/s</th><th>TF/s</th><th>Peak VRAM</th><th>Wall</th></tr>";
  allRuns.forEach(r => {
    const classes = [];
    if (r.status === "active") classes.push("live-row");
    if (r.name === primaryName) classes.push("primary-row");
    const pcs = r.last_val !== null && r.last_val !== undefined
      ? `${r.last_val.toFixed(4)} (${r.last_val_prose?.toFixed(2) ?? "-"} / ${r.last_val_code?.toFixed(2) ?? "-"} / ${r.last_val_synth?.toFixed(2) ?? "-"})`
      : "-";
    const gtag = (r.gate_lr_mult && r.gate_lr_mult > 1) ? ` <span class="tag">${r.gate_lr_mult}x/${r.gate_bias_lr_mult ?? r.gate_lr_mult}x</span>` : "";
    html += `<tr class="${classes.join(" ")}"><td>${r.name}${gtag}</td><td>${statusBadge(r)}</td><td>${r.mode}</td><td>${r.last_step}/${r.total_steps}</td><td>${fmtNum(r.tokens_seen)}</td>`
      + `<td>${r.best_val !== null && r.best_val !== undefined ? r.best_val.toFixed(4) : "-"}</td>`
      + `<td>${pcs}</td>`
      + `<td>${r.tok_per_sec ? (r.tok_per_sec/1e3).toFixed(1)+"k" : "-"}</td>`
      + `<td>${r.tflops ? r.tflops.toFixed(1) : "-"}</td>`
      + `<td>${r.vram_peak_mib ? (r.vram_peak_mib/1024).toFixed(2)+" GiB" : "-"}</td>`
      + `<td>${fmtDur(r.wall_sec)}</td></tr>`;
  });
  html += "</table>";
  box.innerHTML = html;
}

function renderAll() {
  savePrefs();
  const axis = document.getElementById("x-axis").value;
  const lossMetric = document.getElementById("loss-metric").value;
  const smoothAlpha = Number(document.getElementById("smooth").value);
  const clipStep0 = document.getElementById("clip-step0").checked;
  const gateFilter = document.getElementById("gate-filter").value;
  const updMode = document.getElementById("upd-mode").value;
  const hmMode = document.getElementById("hm-mode").value;
  const primaryName = document.getElementById("primary-run").value;
  const baselineName = document.getElementById("baseline-run").value;

  renderActiveBanner();
  renderScoreboard(primaryName);
  const chosen = [...selectedRuns].filter(n => runCache[n]);
  document.getElementById("loss-sub").textContent = `${lossMetric} vs ${axis}${smoothAlpha > 0 ? ` (smooth=${smoothAlpha.toFixed(2)})` : ""}`;

  // 1. Multi-run loss overlay
  const lossSeries = chosen.map((name, idx) => {
    let rows = (runCache[name].metrics || []).filter(r => r[lossMetric] !== undefined);
    if (clipStep0 && rows.length > 2 && rows[0].step === 0 && rows[0][lossMetric] > rows[1][lossMetric] + 1.5) {
      rows = rows.slice(1);
    }
    const pts = smoothPts(rows.map(r => [getXVal(r, axis), r[lossMetric]]), smoothAlpha);
    return { label: name, color: PALETTE[idx % PALETTE.length], pts };
  });
  drawLineChart("c-loss", "leg-loss", "tt-loss", lossSeries);

  const primary = runCache[primaryName];
  if (!primary) return;
  const cfg = primary.config || {};
  const rows = primary.metrics || [];
  const last = rows[rows.length - 1] || {};
  const totalSteps = cfg.total_steps || 1;

  const kmap = cfg.resolved_kernels ? Object.entries(cfg.resolved_kernels).map(([k,v])=>`${k}:${v}`).join(" | ") : "";
  document.getElementById("kernel-line").textContent =
    `Primary: ${primaryName} (${cfg.model?.mode || "?"} | ${(cfg.param_count||0).toLocaleString()} params)   ${kmap}`;

  const step = last.step || 0;
  document.getElementById("kpi-step").textContent = `${step} / ${totalSteps}`;
  document.getElementById("kpi-prog").style.width = `${Math.min(100, (100 * step) / totalSteps).toFixed(1)}%`;
  const lastVal = [...rows].reverse().find(r => r.val_loss !== undefined)?.val_loss;
  const trLoss = last.train_loss_ema ?? last.train_loss;
  document.getElementById("kpi-loss").textContent = `${lastVal !== undefined ? lastVal.toFixed(4) : "-"} / ${trLoss !== undefined ? trLoss.toFixed(4) : "-"}`;
  document.getElementById("kpi-loss-sub").textContent = `tokens: ${fmtNum(last.tokens_seen || 0)} | flops: ${fmtNum(last.cumulative_flops || 0)}`;
  document.getElementById("kpi-tps").textContent = last.tok_per_sec ? `${(last.tok_per_sec/1e3).toFixed(1)}k tok/s` : "-";
  document.getElementById("kpi-tflops").textContent = last.tflops ? `${last.tflops.toFixed(1)} TFLOP/s (${(last.tflops/176*100).toFixed(1)}% MFU)` : "-";
  document.getElementById("kpi-vram").textContent = last.vram_peak_mib ? `${(last.vram_peak_mib/1024).toFixed(2)} GiB` : "-";
  document.getElementById("kpi-vram-sub").textContent = last.vram_alloc_mib ? `live ${(last.vram_alloc_mib/1024).toFixed(2)} / ${(last.vram_total_mib/1024).toFixed(1)} GiB` : "-";
  document.getElementById("kpi-pwr").textContent = last.gpu_temp_c ? `${last.gpu_temp_c.toFixed(0)}°C / ${last.gpu_power_w?.toFixed(0)}W` : "-";
  document.getElementById("kpi-util").textContent = last.gpu_util_pct !== undefined ? `GPU util ${last.gpu_util_pct.toFixed(0)}% (cap ${last.gpu_power_limit_w?.toFixed(0)}W)` : "-";
  document.getElementById("kpi-eta").textContent = `${fmtDur(last.wall_sec)} / ETA ${fmtDur(last.eta_sec)}`;
  document.getElementById("kpi-lr").textContent = last.lr ? `LR ${last.lr.toExponential(2)} | grad ${last.grad_norm?.toFixed(2) ?? "-"}` : "-";

  // 2. Pass-2 local attention mass vs context position
  const massRow = [...rows].reverse().find(r => r.local_attn_mass && r.local_attn_mass.bin_labels);
  if (massRow) {
    const m = massRow.local_attn_mass;
    const ms = [{
      label: "Uniform baseline (drowning curve)",
      color: "#8ea0bd", dash: [5, 4], width: 2.0,
      pts: m.uniform_baseline.map((y, i) => [i, y]),
    }];
    Object.entries(m.layers || {}).forEach(([lname, lval], idx) => {
      ms.push({ label: `Core ${lname}`, color: PALETTE[idx % PALETTE.length], pts: lval.mean_by_bin.map((y, i) => [i, y]) });
    });
    drawLineChart("c-local-mass", "leg-local-mass", "tt-local-mass", ms, { yMin: 0, yMax: 0.65, xLabels: m.bin_labels });
  } else {
    drawLineChart("c-local-mass", "leg-local-mass", "tt-local-mass", []);
  }

  // 3. 16-gate openness & selected secondary gate diagnostic (clean single Y-axis!)
  const gateRows = rows.filter(r => r.gates && Object.keys(r.gates).length > 0);
  if (gateRows.length > 0) {
    const allKeys = Object.keys(gateRows[gateRows.length - 1].gates).sort();
    const showKeys = gateFilter === "p2" ? allKeys.filter(k => k.includes("_p2_"))
                   : gateFilter === "p1" ? allKeys.filter(k => k.includes("_p1_")) : allKeys;
    const meanSeries = showKeys.map((k, i) => ({
      label: k,
      color: PALETTE[i % PALETTE.length],
      dash: k.includes("_p1_") && gateFilter === "all" ? [4, 3] : [],
      pts: smoothPts(gateRows.map(r => [getXVal(r, axis), r.gates[k]?.mean]).filter(p => p[1] !== undefined), smoothAlpha),
    }));
    drawLineChart("c-gates", "leg-gates", "tt-gates", meanSeries);

    const p2Keys = allKeys.filter(k => k.includes("_p2_"));
    const updSeries = p2Keys.map((k, i) => ({
      label: k,
      color: PALETTE[i % PALETTE.length],
      pts: smoothPts(gateRows.map(r => [getXVal(r, axis), r.gates[k]?.[updMode]]).filter(p => p[1] !== undefined), smoothAlpha),
    }));
    drawLineChart("c-rel-upd", "leg-rel-upd", "tt-rel-upd", updSeries);
  } else {
    drawLineChart("c-gates", "leg-gates", "tt-gates", []);
    drawLineChart("c-rel-upd", "leg-rel-upd", "tt-rel-upd", []);
  }

  // 4. Residual RMS norms across blocks/passes
  const residRows = rows.filter(r => r.resid_rms && Object.keys(r.resid_rms).length > 0);
  if (residRows.length > 0) {
    const rKeys = Object.keys(residRows[residRows.length - 1].resid_rms);
    const residSeries = rKeys.map((rk, i) => ({
      label: rk,
      color: PALETTE[i % PALETTE.length],
      pts: residRows.map(r => [getXVal(r, axis), r.resid_rms[rk]]).filter(p => p[1] !== undefined),
    }));
    drawLineChart("c-resid", "leg-resid", "tt-resid", residSeries);
  } else {
    drawLineChart("c-resid", "leg-resid", "tt-resid", []);
  }

  // 5. Per-group grad norms
  const gradKeys = ["embed", "in_out", "core", "gates"];
  const gradSeries = gradKeys.map((gk, i) => ({
    label: gk, color: PALETTE[i],
    pts: smoothPts(rows.filter(r => r.grad_groups && r.grad_groups[gk] !== undefined)
      .map(r => [getXVal(r, axis), r.grad_groups[gk]]), smoothAlpha),
  }));
  drawLineChart("c-grads", "leg-grads", "tt-grads", gradSeries);

  // 6. 4-Way Gate Ablation
  const evals = primary.evals || [];
  const suite = document.getElementById("eval-suite").value;
  const lastEval = evals.findLast(e => !suite || e.suite === suite);
  const baseEval = runCache[baselineName]?.evals?.findLast(e =>
    e.suite === lastEval?.suite && e.version === lastEval?.version &&
    e.manifest_hash === lastEval?.manifest_hash && e.tokenizer === lastEval?.tokenizer);
  const scores = document.getElementById("suite-scores");
  scores.replaceChildren();
  if (lastEval?.suite) {
    const label = document.createElement("p");
    label.textContent = `${lastEval.suite} · step ${lastEval.step} · ${lastEval.elapsed_s.toFixed(1)} s · ${lastEval.manifest_hash.slice(0,8)}` +
      (baseEval ? ` · baseline step ${baseEval.step}` : " · no matching baseline");
    scores.append(label);
    const table = document.createElement("table");
    const headings = table.insertRow();
    for (const title of ["Measure", "Primary", "Baseline"]) headings.insertCell().textContent = title;
    for (const [name, key, field] of [
      ["8–10 hops","deep"], ["2–4 hops","shallow"], ["Synthetic ID","synth/id"],
      ["Synthetic OOD","synth/ood"], ["bAbI","babi"], ["Gym","gym"], ["Final word","lambada"],
      ["Grammar","blimp"], ["HellaSwag","hellaswag","acc_norm"], ["Next line","code"],
      ["Python parse","python","parse"], ["Python pass@1","python","pass_at_1"]]) {
      const row = table.insertRow();
      row.insertCell().textContent = name;
      for (const result of [lastEval,baseEval]) {
        const value = result?.metrics?.[key]?.[field || "accuracy"];
        row.insertCell().textContent = value == null ? "—" : (100*value).toFixed(1)+"%";
      }
    }
    scores.append(table);
  }
  const ablBox = document.getElementById("ablation-box");
  if (lastEval?.suite && lastEval.gate_ablation) {
    let html = "<table><tr><th>Condition</th><th>Grid accuracy</th><th>Answer loss</th></tr>";
    for (const [mode,v] of Object.entries(lastEval.gate_ablation)) {
      html += `<tr><td>${mode}</td><td>${(100*v.accuracy).toFixed(1)}%</td><td>${v.answer_loss.toFixed(4)}</td></tr>`;
    }
    ablBox.innerHTML = html + "</table>";
  } else if (lastEval && lastEval.gate_ablation) {
    const baseLoss = lastEval.gate_ablation.normal_learned?.val_loss;
    let html = "<table><tr><th>Config</th><th>Val Loss</th><th>&Delta; vs Normal</th><th>ID EM</th><th>OOD EM</th></tr>";
    for (const [mode, v] of Object.entries(lastEval.gate_ablation)) {
      const d = (baseLoss !== undefined && v.val_loss !== undefined) ? (v.val_loss - baseLoss) : null;
      const dStr = d === null ? "-" : (d >= 0 ? `+${d.toFixed(4)}` : d.toFixed(4));
      html += `<tr><td>${mode}</td><td>${v.val_loss?.toFixed(4) ?? "-"}</td><td>${dStr}</td>`
        + `<td>${v.id_em !== undefined ? (v.id_em*100).toFixed(1)+"%" : "-"}</td>`
        + `<td>${v.ood_em !== undefined ? (v.ood_em*100).toFixed(1)+"%" : "-"}</td></tr>`;
    }
    html += "</table>";
    ablBox.innerHTML = html;
  } else {
    ablBox.innerHTML = `<span class="sub">No gate ablation logged for ${primaryName} yet.</span>`;
  }

  // 7. 2D Pointer-Chasing Heatmap (Raw OR Primary - Baseline Delta!)
  const hmBox = document.getElementById("heatmap-box");
  if (lastEval && lastEval.pointer_grid && Object.keys(lastEval.pointer_grid).length > 0) {
    const g = lastEval.pointer_grid;
    const bg = (hmMode === "delta" && baseEval && baseEval.pointer_grid) ? baseEval.pointer_grid : null;
    const lengths = Object.keys(g).sort((a,b) => Number(a)-Number(b));
    const hops = Object.keys(g[lengths[0]]).sort((a,b) => Number(a)-Number(b));
    const titleNote = bg ? `<div class="sub">Showing ${primaryName} &minus; ${baselineName}</div>` : `<div class="sub">Showing ${primaryName} raw EM</div>`;
    let html = titleNote + "<table><tr><th>Len \\ Hops</th>" + hops.map(h => `<th>${h} hops</th>`).join("") + "</tr>";
    for (const L of lengths) {
      html += `<tr><td>${L} tok</td>`;
      for (const h of hops) {
        const acc = g[L][h];
        if (bg && bg[L] && bg[L][h] !== undefined) {
          const delta = acc - bg[L][h];
          const color = delta >= 0 ? `rgba(63,185,80,${Math.min(0.75, Math.abs(delta)*2.5).toFixed(2)})`
                                   : `rgba(248,81,73,${Math.min(0.75, Math.abs(delta)*2.5).toFixed(2)})`;
          const sign = delta >= 0 ? "+" : "";
          html += `<td class="hm-cell" style="background:${color}">${sign}${(delta*100).toFixed(1)}%</td>`;
        } else {
          const color = `rgba(63, 185, 80, ${(acc * 0.65).toFixed(2)})`;
          html += `<td class="hm-cell" style="background:${color}">${(acc*100).toFixed(1)}%</td>`;
        }
      }
      html += "</tr>";
    }
    html += "</table>";
    hmBox.innerHTML = html;
  } else {
    hmBox.innerHTML = `<span class="sub">No pointer-chasing grid eval logged for ${primaryName} yet.</span>`;
  }
}

async function poll() {
  const res = await fetch("/api/runs");
  allRuns = await res.json();
  document.getElementById("run-count").textContent = `${allRuns.length} run(s)`;
  if (selectedRuns.size === 0 && allRuns.length > 0) {
    allRuns.slice(0, 4).forEach(r => selectedRuns.add(r.name));
  }

  // Update Primary & Baseline dropdowns (auto-follow active run when checked)
  const pSel = document.getElementById("primary-run");
  const bSel = document.getElementById("baseline-run");
  const followLive = document.getElementById("follow-live").checked;
  const activeRun = allRuns.find(r => r.status === "active");
  const prevP = pSel.value, prevB = bSel.value;
  pSel.innerHTML = allRuns.map(r => `<option value="${r.name}">${r.status === "active" ? "● LIVE " : ""}${r.name}</option>`).join("");
  bSel.innerHTML = allRuns.map(r => `<option value="${r.name}">${r.name}</option>`).join("");
  if (followLive && activeRun) {
    pSel.value = activeRun.name;
    selectedRuns.add(activeRun.name);
  } else if (prevP && allRuns.some(r => r.name === prevP)) {
    pSel.value = prevP;
  } else {
    const first2p = allRuns.find(r => r.mode === "two_pass_gated");
    if (first2p) pSel.value = first2p.name;
  }
  if (prevB && allRuns.some(r => r.name === prevB)) bSel.value = prevB;
  else {
    const firstCtrl = allRuns.find(r => r.stage === "stage2b") || allRuns.find(r => r.mode === "one_pass");
    if (firstCtrl) bSel.value = firstCtrl.name;
  }

  const pillsEl = document.getElementById("run-pills");
  pillsEl.innerHTML = allRuns.map((r, idx) => {
    const act = selectedRuns.has(r.name) ? "active" : "";
    const liveCls = r.status === "active" ? "live-pill" : "";
    const liveTag = r.status === "active" ? ` <b style="color:#56d364;">LIVE</b>` : "";
    const col = PALETTE[idx % PALETTE.length];
    return `<span class="pill ${act} ${liveCls}" data-name="${r.name}"><span class="dot-sm" style="background:${col}"></span>${r.name}${liveTag} [${r.last_step}/${r.total_steps}]</span>`;
  }).join("");
  pillsEl.querySelectorAll(".pill").forEach(el => {
    el.onclick = async () => {
      const n = el.dataset.name;
      if (selectedRuns.has(n)) selectedRuns.delete(n); else selectedRuns.add(n);
      await fetchNeeded();
      renderAll();
    };
  });

  await fetchNeeded();
  renderAll();
}

async function fetchNeeded() {
  const need = new Set([...selectedRuns, document.getElementById("primary-run").value, document.getElementById("baseline-run").value]);
  await Promise.all([...need].filter(Boolean).map(async name => {
    const r = await fetch(`/api/run/${encodeURIComponent(name)}`);
    if (r.ok) runCache[name] = await r.json();
  }));
}

loadPrefs();
["x-axis","loss-metric","clip-step0","gate-filter","upd-mode","hm-mode","eval-suite"].forEach(id => {
  document.getElementById(id).onchange = renderAll;
});
document.getElementById("primary-run").onchange = async () => {
  // Manual Primary selection pauses auto-follow until re-enabled
  document.getElementById("follow-live").checked = false;
  await fetchNeeded();
  renderAll();
};
document.getElementById("baseline-run").onchange = async () => { await fetchNeeded(); renderAll(); };
document.getElementById("follow-live").onchange = poll;
document.getElementById("smooth").oninput = e => {
  document.getElementById("smooth-val").textContent = Number(e.target.value).toFixed(2);
  renderAll();
};
document.getElementById("refresh-btn").onclick = poll;
window.addEventListener("resize", renderAll);

poll();
setInterval(() => { if (document.getElementById("auto-refresh").checked) poll(); }, 2500);
</script>
</body>
</html>
"""


def make_handler(runs_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/xray" or parsed.path == "/xray/":
                body = XRAY_INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/inspections":
                self._send_json(list_inspections(runs_dir))
                return
            if parsed.path.startswith("/api/inspection/"):
                rep_id = unquote(parsed.path[len("/api/inspection/") :])
                rep = load_inspection_report(runs_dir, rep_id)
                if rep is None:
                    self._send_json({"error": "not found"}, status=404)
                else:
                    self._send_json(rep)
                return
            if parsed.path.startswith("/xray/view/"):
                from shared.inspection.html_export import XRAY_HTML_TEMPLATE

                rep_id = unquote(parsed.path[len("/xray/view/") :])
                rep = load_inspection_report(runs_dir, rep_id)
                if rep is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                payload = json.dumps(rep, allow_nan=False).replace("</", "<\\/")
                body = XRAY_HTML_TEMPLATE.replace("__REPORT_JSON__", payload).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/runs":
                self._send_json(list_runs(runs_dir))
                return
            if parsed.path.startswith("/api/run/"):
                run_name = unquote(parsed.path[len("/api/run/") :])
                payload = load_run_payload(runs_dir, run_name)
                if payload is None:
                    self._send_json({"error": "not found"}, status=404)
                else:
                    self._send_json(payload)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Loop30 Live Training Dashboard")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runs_dir))
    print(f"Loop30 Dashboard listening on http://{args.host}:{args.port} (watching {runs_dir.resolve()})")
    print(f"SSH tunnel from Mac: ssh -N -L {args.port}:{args.host}:{args.port} popos")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
