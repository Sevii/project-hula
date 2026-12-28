"""Standalone zero-dependency HTML X-Ray report generator (for offline viewing & PNG export)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


XRAY_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Hula — Model X-Ray Report</title>
<style>
  :root {
    --bg: #0a0e17; --panel: #111827; --panel2: #182236; --border: #26334d;
    --text: #e6edf7; --muted: #8ea0bd; --accent: #58a6ff; --green: #3fb950;
    --amber: #d29922; --red: #f85149; --purple: #bc8cff; --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, ui-monospace, monospace;
         background: var(--bg); color: var(--text); font-size: 13px; padding: 16px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
           padding: 12px 16px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 14px; }
  h1 { margin: 0; font-size: 16px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
          background: var(--panel2); border: 1px solid var(--border); color: var(--cyan); margin-left: 6px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi .lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .val { font-size: 18px; font-weight: 700; margin-top: 4px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .card-hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
  .card-hdr h2 { margin: 0; font-size: 14px; color: var(--text); }
  select, button { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 4px 8px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  canvas { width: 100%; height: 280px; display: block; background: #0d1320; border-radius: 6px; border: 1px solid var(--border); }
  .tokens { line-height: 2.0; padding: 10px; background: #0d1320; border: 1px solid var(--border);
            border-radius: 6px; font-family: ui-monospace, monospace; font-size: 12px; word-wrap: break-word; }
  .tok { display: inline-block; padding: 1px 3px; margin: 1px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.06); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 5px 8px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .muted { color: var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title">Project Hula — Model X-Ray</h1>
    <div id="subtitle" class="muted" style="margin-top:4px;font-size:11px;"></div>
  </div>
  <div id="badges"></div>
</header>
<div class="kpis" id="kpis"></div>
<div class="grid">
  <div class="card">
    <div class="card-hdr">
      <h2>1. Logit Lens &amp; Per-Token Loop Effort</h2>
      <div>
        <select id="probe-sel"></select>
        <select id="sig-sel"><option value="resid_rel">Resid Effort</option><option value="kl">KL Shift</option></select>
        <button onclick="dlCanvas('c-lens','logit_lens.png')">PNG</button>
      </div>
    </div>
    <div id="tok-strip" class="tokens" style="margin-bottom:10px;"></div>
    <canvas id="c-lens"></canvas>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h2>2. Dead Capacity &amp; Verified Pruning Curve</h2>
      <button onclick="dlCanvas('c-dead','dead_capacity.png')">PNG</button>
    </div>
    <canvas id="c-dead"></canvas>
    <div id="prune-tbl" style="margin-top:8px;"></div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h2>3. Core Jacobian J_F(h) Eigenvalues (Unit Circle)</h2>
      <button onclick="dlCanvas('c-jac','jacobian_eigs.png')">PNG</button>
    </div>
    <canvas id="c-jac"></canvas>
    <div id="jac-note" class="muted" style="margin-top:6px;font-size:11px;"></div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h2>4. Spectral Effective Rank (W &amp; ΔW) + Activation PCA</h2>
      <div>
        <select id="spec-mode">
          <option value="pca">Activation PCA (Stages)</option>
          <option value="weights">Weight Rel. Effective Rank</option>
          <option value="delta">ΔW Update Effective Rank</option>
        </select>
        <button onclick="dlCanvas('c-spec','spectral_rank.png')">PNG</button>
      </div>
    </div>
    <canvas id="c-spec"></canvas>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h2>5. Attention Head Atlas &amp; Causal Knockout</h2>
      <div>
        <select id="atlas-mode">
          <option value="atlas">Entropy vs Distance</option>
          <option value="knockout">Head Knockout ΔLoss</option>
        </select>
        <button onclick="dlCanvas('c-atlas','head_atlas.png')">PNG</button>
      </div>
    </div>
    <canvas id="c-atlas"></canvas>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h2>6. Cross-Round Pointer-Hop Attention &amp; Attribution</h2>
      <div>
        <select id="hop-sel"></select>
        <button onclick="dlCanvas('c-hop','hop_tracer.png')">PNG</button>
      </div>
    </div>
    <canvas id="c-hop"></canvas>
    <div id="attr-tbl" style="margin-top:8px;"></div>
  </div>
</div>

<script>
const REPORT = __REPORT_JSON__;

function dlCanvas(id, fname) {
  const c = document.getElementById(id);
  const a = document.createElement('a');
  a.download = fname;
  a.href = c.toDataURL('image/png');
  a.click();
}

function prepCanvas(id) {
  const c = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  c.width = Math.max(300, Math.round(r.width * dpr));
  c.height = Math.max(220, Math.round(r.height * dpr));
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#0d1320';
  ctx.fillRect(0, 0, r.width, r.height);
  return { ctx, w: r.width, h: r.height };
}

function renderHeader() {
  const m = REPORT.meta || {};
  document.getElementById('title').textContent = `Project Hula X-Ray — ${m.arch || 'model'} (${m.mode || ''})`;
  document.getElementById('subtitle').textContent = `${m.ckpt || ''} | step=${m.step || 0} | tier=${m.tier || ''} | elapsed=${(m.elapsed_s||0).toFixed(1)}s`;
  const du = (REPORT.dead_units || {}).totals || {};
  const jac = REPORT.jacobian || {};
  const kpis = [
    ['Params', (m.param_count || 0).toLocaleString()],
    ['Val Loss', ((REPORT.dead_units || {}).base_val_loss || 0).toFixed(4)],
    ['Dead MLP Neurons', `${du.mlp_dead || 0} (${((du.mlp_dead_frac||0)*100).toFixed(1)}%)`],
    ['Low-Taylor MLP', `${((du.mlp_low_importance_frac||0)*100).toFixed(1)}%`],
    ['Jacobian ρ(J_F)', (jac.mean_spectral_radius || 0).toFixed(3)],
    ['Expansive |λ|>1.05', `${((jac.mean_expansive_frac||0)*100).toFixed(1)}%`],
  ];
  document.getElementById('kpis').innerHTML = kpis.map(([l,v]) => `<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div></div>`).join('');
}

function renderProbe() {
  const probes = (REPORT.logit_lens || {}).probes || [];
  if (!probes.length) return;
  const idx = Number(document.getElementById('probe-sel').value || 0);
  const sig = document.getElementById('sig-sel').value;
  const p = probes[idx];
  let vals = sig === 'kl' ? p.loop_effort.kl : (sig === 'resid_rel' ? p.loop_effort.resid_rel : (p.token_signals[sig] || p.loop_effort.resid_rel));
  const mx = Math.max(1e-6, ...vals);
  document.getElementById('tok-strip').innerHTML = p.tokens.map((t, i) => {
    const v = vals[i] || 0;
    const a = Math.min(0.85, 0.08 + 0.77 * (v / mx));
    const safe = t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/\n/g,'↵');
    return `<span class="tok" title="${sig}=${v.toFixed(4)}" style="background:rgba(88,166,255,${a.toFixed(2)})">${safe}</span>`;
  }).join('') + ` <span class="pill">target="${p.target_tok}" | flip=${(p.loop_effort.top1_flip_frac*100).toFixed(1)}%</span>`;

  // Plot P(target) and entropy across stages
  const { ctx, w, h } = prepCanvas('c-lens');
  const tr = p.final_pos_trace;
  const pad = { l: 48, r: 48, t: 22, b: 56 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxEnt = Math.max(1.0, ...tr.map(x => x.entropy));
  ctx.strokeStyle = '#26334d'; ctx.strokeRect(pad.l, pad.t, pw, ph);
  // Target prob line (green)
  ctx.strokeStyle = '#3fb950'; ctx.lineWidth = 2; ctx.beginPath();
  tr.forEach((pt, i) => {
    const x = pad.l + (i / Math.max(1, tr.length - 1)) * pw;
    const y = pad.t + ph * (1 - Math.min(1, pt.target_prob));
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  // Entropy line (amber)
  ctx.strokeStyle = '#d29922'; ctx.lineWidth = 2; ctx.beginPath();
  tr.forEach((pt, i) => {
    const x = pad.l + (i / Math.max(1, tr.length - 1)) * pw;
    const y = pad.t + ph * (1 - pt.entropy / maxEnt);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#8ea0bd'; ctx.font = '10px monospace';
  tr.forEach((pt, i) => {
    const x = pad.l + (i / Math.max(1, tr.length - 1)) * pw;
    ctx.save(); ctx.translate(x, h - pad.b + 10); ctx.rotate(0.5);
    ctx.fillText(pt.stage, 0, 0); ctx.restore();
  });
  ctx.fillStyle = '#3fb950'; ctx.fillText(`P("${p.target_tok}") [0..1]`, pad.l, 14);
  ctx.fillStyle = '#d29922'; ctx.fillText(`Entropy [0..${maxEnt.toFixed(1)}]`, w - 160, 14);
}

function renderDead() {
  const { ctx, w, h } = prepCanvas('c-dead');
  const mlps = (REPORT.dead_units || {}).mlp_blocks || {};
  const keys = Object.keys(mlps);
  const pad = { l: 42, r: 16, t: 24, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const cols = { active: '#3fb950', sparse_specialist: '#58a6ff', constant_bias: '#d29922', nullspace_active: '#bc8cff', dead: '#f85149' };
  const order = ['active', 'sparse_specialist', 'constant_bias', 'nullspace_active', 'dead'];
  const bw = pw / Math.max(1, keys.length) * 0.65;
  keys.forEach((k, i) => {
    const c = mlps[k].counts;
    const tot = Math.max(1, mlps[k].n_units);
    const x = pad.l + (i + 0.5) * (pw / keys.length) - bw / 2;
    let y = pad.t + ph;
    order.forEach(cat => {
      const frac = (c[cat] || 0) / tot;
      const bh = frac * ph;
      ctx.fillStyle = cols[cat];
      ctx.fillRect(x, y - bh, bw, bh);
      y -= bh;
    });
    ctx.fillStyle = '#8ea0bd'; ctx.font = '10px monospace';
    ctx.fillText(k, x, h - 14);
  });
  let lx = pad.l;
  order.forEach(cat => { ctx.fillStyle = cols[cat]; ctx.fillText(cat, lx, 14); lx += cat.length * 6.5 + 10; });

  const pc = (REPORT.dead_units || {}).pruning_curve || [];
  if (pc.length) {
    document.getElementById('prune-tbl').innerHTML = '<table><tr><th>Pruned %</th><th>Val Loss</th><th>Δ Loss</th></tr>' +
      pc.map(r => `<tr><td>${(r.prune_frac*100).toFixed(1)}%</td><td>${r.val_loss.toFixed(4)}</td><td>${r.delta_loss >= 0 ? '+' : ''}${r.delta_loss.toFixed(4)}</td></tr>`).join('') + '</table>';
  }
}

function renderJacobian() {
  const { ctx, w, h } = prepCanvas('c-jac');
  const jac = REPORT.jacobian || {};
  const pts = jac.eigenvalue_scatter || [];
  const cx = w / 2, cy = h / 2;
  const maxR = Math.max(1.3, ...pts.map(([re,im]) => Math.hypot(re,im)));
  const rad = Math.min(w, h) * 0.40;
  const sc = rad / maxR;
  // Axes & unit circle |λ| = 1
  ctx.strokeStyle = '#26334d'; ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();
  ctx.strokeStyle = '#39c5cf'; ctx.setLineDash([4,4]); ctx.beginPath(); ctx.arc(cx, cy, sc, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  pts.forEach(([re, im]) => {
    const mag = Math.hypot(re, im);
    ctx.fillStyle = mag > 1.05 ? '#f85149' : (mag < 0.95 ? '#58a6ff' : '#3fb950');
    ctx.beginPath(); ctx.arc(cx + re * sc, cy - im * sc, 2.5, 0, Math.PI * 2); ctx.fill();
  });
  ctx.fillStyle = '#8ea0bd'; ctx.font = '11px monospace';
  ctx.fillText(`Unit circle |λ|=1 (cyan) | max |λ|=${(jac.mean_spectral_radius||0).toFixed(3)}`, 10, 16);
  let note = `Expansive (>1.05): ${((jac.mean_expansive_frac||0)*100).toFixed(1)}% | Contractive (<0.95): ${((jac.mean_contractive_frac||0)*100).toFixed(1)}%`;
  if (jac.mean_probe_rayleigh_gain != null) note += ` | Probe Rayleigh gain: ${jac.mean_probe_rayleigh_gain.toFixed(3)}x`;
  document.getElementById('jac-note').textContent = note;
}

function renderSpectral() {
  const { ctx, w, h } = prepCanvas('c-spec');
  const mode = document.getElementById('spec-mode').value;
  if (mode === 'pca') {
    const stages = (REPORT.activation_pca || {}).stages || [];
    const pad = { l: 48, r: 20, t: 24, b: 50 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    if (!stages.length) return;
    const maxR = Math.max(10, ...stages.map(s => s.eff_rank));
    ctx.strokeStyle = '#26334d'; ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.strokeStyle = '#58a6ff'; ctx.lineWidth = 2; ctx.beginPath();
    stages.forEach((s, i) => {
      const x = pad.l + (i / Math.max(1, stages.length - 1)) * pw;
      const y = pad.t + ph * (1 - s.eff_rank / maxR);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
    stages.forEach((s, i) => {
      const x = pad.l + (i / Math.max(1, stages.length - 1)) * pw;
      const y = pad.t + ph * (1 - s.eff_rank / maxR);
      ctx.fillStyle = s.is_loop_checkpoint ? '#3fb950' : '#58a6ff';
      ctx.beginPath(); ctx.arc(x, y, s.is_loop_checkpoint ? 4.5 : 3, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#8ea0bd'; ctx.font = '10px monospace';
      ctx.save(); ctx.translate(x, h - pad.b + 10); ctx.rotate(0.5); ctx.fillText(s.stage, 0, 0); ctx.restore();
    });
    ctx.fillStyle = '#58a6ff'; ctx.fillText(`Residual Activation Effective Rank (max=${maxR.toFixed(1)})`, pad.l, 14);
    return;
  }
  const dict = mode === 'delta' ? ((REPORT.spectral || {}).delta_weights || {}) : ((REPORT.spectral || {}).weights || {});
  const entries = Object.entries(dict).filter(([k]) => !k.includes('tok_emb'));
  if (!entries.length) {
    ctx.fillStyle = '#8ea0bd'; ctx.fillText(mode === 'delta' ? 'Pass --base-ckpt to compute ΔW SVD' : 'No weight SVD data', 16, 40);
    return;
  }
  const pad = { l: 42, r: 14, t: 24, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const bw = Math.max(3, pw / entries.length - 1.5);
  ctx.strokeStyle = '#26334d'; ctx.strokeRect(pad.l, pad.t, pw, ph);
  entries.forEach(([k, v], i) => {
    const rr = v.rel_rank || 0;
    const x = pad.l + i * (pw / entries.length);
    const bh = rr * ph;
    ctx.fillStyle = k.includes('core_blocks') ? '#3fb950' : (k.includes('controller') ? '#bc8cff' : '#58a6ff');
    ctx.fillRect(x, pad.t + ph - bh, bw, bh);
  });
  ctx.fillStyle = '#8ea0bd'; ctx.font = '10px monospace';
  ctx.fillText(`${mode === 'delta' ? 'ΔW' : 'W'} Relative Effective Rank [0..1] across ${entries.length} matrices (Green=Core, Purple=Ctrl)`, pad.l, 14);
}

function renderAtlas() {
  const { ctx, w, h } = prepCanvas('c-atlas');
  const mode = document.getElementById('atlas-mode').value;
  if (mode === 'knockout') {
    const ko = (REPORT.dead_units || {}).head_knockout_delta_loss || {};
    const blocks = Object.keys(ko);
    if (!blocks.length) {
      ctx.fillStyle = '#8ea0bd'; ctx.fillText('Run --tier deep for causal head knockout ΔLoss heatmap', 16, 40);
      return;
    }
    const nh = Math.max(...blocks.map(b => ko[b].length));
    const pad = { l: 54, r: 14, t: 24, b: 28 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const cw = pw / Math.max(1, nh), ch = ph / Math.max(1, blocks.length);
    const maxD = Math.max(1e-4, ...blocks.flatMap(b => ko[b].map(v => Math.abs(v))));
    blocks.forEach((b, bi) => {
      ko[b].forEach((v, hi) => {
        const a = Math.min(1, Math.abs(v) / maxD);
        ctx.fillStyle = v >= 0 ? `rgba(248,81,73,${(0.12 + 0.85*a).toFixed(2)})` : `rgba(63,185,80,${(0.12 + 0.85*a).toFixed(2)})`;
        ctx.fillRect(pad.l + hi * cw + 1, pad.t + bi * ch + 1, cw - 2, ch - 2);
        ctx.fillStyle = '#e6edf7'; ctx.font = '9px monospace';
        ctx.fillText((v >= 0 ? '+' : '') + v.toFixed(3), pad.l + hi * cw + 3, pad.t + bi * ch + ch / 2 + 3);
      });
      ctx.fillStyle = '#8ea0bd'; ctx.font = '10px monospace';
      ctx.fillText(b, 6, pad.t + bi * ch + ch / 2 + 3);
    });
    for (let hi = 0; hi < nh; hi++) { ctx.fillStyle = '#8ea0bd'; ctx.fillText(`h${hi}`, pad.l + hi * cw + 6, h - 10); }
    ctx.fillStyle = '#f85149'; ctx.fillText(`Head Knockout ΔVal Loss (Red = Important, Green = Hurts/Redundant)`, pad.l, 14);
    return;
  }
  const atlas = (REPORT.logit_lens || {}).head_atlas || [];
  if (!atlas.length) return;
  const pad = { l: 48, r: 16, t: 22, b: 32 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxD = Math.max(1, ...atlas.map(a => a.distance));
  const maxE = Math.max(1, ...atlas.map(a => a.entropy));
  ctx.strokeStyle = '#26334d'; ctx.strokeRect(pad.l, pad.t, pw, ph);
  atlas.forEach(a => {
    const x = pad.l + (a.distance / maxD) * pw;
    const y = pad.t + ph * (1 - a.entropy / maxE);
    ctx.fillStyle = a.bos_sink > 0.5 ? '#f85149' : (a.layer.startsWith('in') ? '#58a6ff' : (a.layer.startsWith('out') ? '#bc8cff' : '#3fb950'));
    ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
  });
  ctx.fillStyle = '#8ea0bd'; ctx.font = '10px monospace';
  ctx.fillText(`X: Mean Distance [0..${maxD.toFixed(1)}] | Y: Entropy [0..${maxE.toFixed(1)}] | Red: BOS sink >50%`, pad.l, 14);
}

function renderHop() {
  const { ctx, w, h } = prepCanvas('c-hop');
  const probes = ((REPORT.logit_lens || {}).probes || []).filter(p => p.hop_trace);
  if (!probes.length) return;
  const p = probes[Number(document.getElementById('hop-sel').value || 0)];
  const ht = p.hop_trace;
  const rounds = ht.rounds, spans = ht.spans;
  const pad = { l: 54, r: 14, t: 24, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const cw = pw / Math.max(1, spans.length), ch = ph / Math.max(1, rounds.length);
  rounds.forEach((r, ri) => {
    spans.forEach((s, si) => {
      const v = (ht.max_head_mass[r] || {})[s] || 0;
      const a = Math.min(1, v * 1.4);
      ctx.fillStyle = `rgba(63,185,80,${a.toFixed(2)})`;
      ctx.fillRect(pad.l + si * cw + 1, pad.t + ri * ch + 1, cw - 2, ch - 2);
      ctx.fillStyle = '#e6edf7'; ctx.font = '10px monospace';
      ctx.fillText((v * 100).toFixed(0) + '%', pad.l + si * cw + 4, pad.t + ri * ch + ch / 2 + 3);
    });
    ctx.fillStyle = '#8ea0bd'; ctx.fillText(r, 8, pad.t + ri * ch + ch / 2 + 3);
  });
  spans.forEach((s, si) => { ctx.fillStyle = '#8ea0bd'; ctx.fillText(s, pad.l + si * cw + 4, h - 12); });
  ctx.fillStyle = '#3fb950'; ctx.fillText(`Max-Head Attention Mass from '=' onto Hops (${p.id})`, pad.l, 14);

  const attr = REPORT.submodule_attribution || {};
  if (attr.type === 'probeloop_u_slice_attribution') {
    document.getElementById('attr-tbl').innerHTML = '<table><tr><th>Round</th><th>rms(U)</th><th>Drop u</th><th>Drop s_new</th><th>Drop s</th></tr>' +
      attr.rounds.map(r => `<tr><td>R${r.round}</td><td>${r.u_full_rms.toFixed(4)}</td><td><b>${r.drop_u_diff.toFixed(4)}</b></td><td>${r.drop_snew_diff.toFixed(4)}</td><td>${r.drop_s_diff.toFixed(4)}</td></tr>`).join('') + '</table>';
  }
}

function init() {
  renderHeader();
  const probes = (REPORT.logit_lens || {}).probes || [];
  const psel = document.getElementById('probe-sel');
  psel.innerHTML = probes.map((p, i) => `<option value="${i}">${p.id} (${p.domain})</option>`).join('');
  if (probes.length) {
    const ssel = document.getElementById('sig-sel');
    Object.keys(probes[0].token_signals || {}).forEach(k => { ssel.innerHTML += `<option value="${k}">${k}</option>`; });
  }
  const hprobes = probes.filter(p => p.hop_trace);
  document.getElementById('hop-sel').innerHTML = hprobes.map((p, i) => `<option value="${i}">${p.id}</option>`).join('');
  psel.onchange = renderProbe;
  document.getElementById('sig-sel').onchange = renderProbe;
  document.getElementById('spec-mode').onchange = renderSpectral;
  document.getElementById('atlas-mode').onchange = renderAtlas;
  document.getElementById('hop-sel').onchange = renderHop;
  renderProbe(); renderDead(); renderJacobian(); renderSpectral(); renderAtlas(); renderHop();
}
init();
window.addEventListener('resize', () => { renderProbe(); renderDead(); renderJacobian(); renderSpectral(); renderAtlas(); renderHop(); });
</script>
</body>
</html>
"""


def write_standalone_html(report: dict[str, Any], out_path: Path) -> Path:
    """Write a self-contained offline HTML X-Ray viewer embedding `report` JSON."""
    payload = json.dumps(report, allow_nan=False).replace("</", "<\\/")
    html = XRAY_HTML_TEMPLATE.replace("__REPORT_JSON__", payload)
    out_path.write_text(html, encoding="utf-8")
    return out_path
