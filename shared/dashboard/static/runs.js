/* Multi-architecture Runs & Charts Mission Control view */

window.HULA_RUNS = (() => {
  const { PALETTE, fmtNum, fmtDur, fmtAge, escHtml } = window.HULA;
  let allRuns = [];
  let selectedRuns = new Set();
  let selectedArch = "all";
  let runCache = {};
  const chartMeta = {};

  const DEFAULT_METRICS = [
    "val_loss", "train_loss_ema", "train_loss",
    "val_loss_prose", "val_loss_code", "val_loss_synth",
  ];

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
        arch: selectedArch,
      }));
    } catch (_) {}
  }

  function loadPrefs() {
    try {
      const p = JSON.parse(localStorage.getItem("hula_prefs") || "{}");
      if (p.xAxis) document.getElementById("x-axis").value = p.xAxis;
      if (p.smooth !== undefined) {
        document.getElementById("smooth").value = p.smooth;
        document.getElementById("smooth-val").textContent = Number(p.smooth).toFixed(2);
      }
      if (p.clipStep0 !== undefined) document.getElementById("clip-step0").checked = p.clipStep0;
      if (p.gateFilter) document.getElementById("gate-filter").value = p.gateFilter;
      if (p.updMode) document.getElementById("upd-mode").value = p.updMode;
      if (p.hmMode) document.getElementById("hm-mode").value = p.hmMode;
      if (p.arch) selectedArch = p.arch;
      return p.lossMetric || "val_loss";
    } catch (_) {
      return "val_loss";
    }
  }

  let desiredMetric = loadPrefs();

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
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    canvas.height = Math.floor(rect.height * dpr);
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 56, r: 16, t: 14, b: 28 };
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

    const valid = seriesList.filter(s => s.pts && s.pts.length > 0);
    document.getElementById(legendId).innerHTML = valid
      .map(s => `<span class="leg-item"><span class="swatch" style="background:${s.color}"></span>${escHtml(s.label)}</span>`).join("");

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
        ctx.fillText(lbl, Math.max(pad.l, sx(idx) - 18), H - 8);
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

    chartMeta[canvasId] = { valid, minX, maxX, minY, maxY, pad, plotW, plotH, W, H, opts, tooltipId };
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
      lines.push(`<span style="color:${s.color}">&#9632;</span> ${escHtml(s.label)}: <b>${fmtNum(best[1])}</b>`);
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

  function statusBadge(r) {
    if (r.status === "active") return `<span class="badge badge-live"><span class="dot pulse" style="width:6px;height:6px;"></span>LIVE &middot; ${fmtAge(r.age_sec)}</span>`;
    if (r.status === "completed") return `<span class="badge badge-done">DONE</span>`;
    return `<span class="badge badge-stop">STOPPED</span>`;
  }

  function filteredRuns() {
    if (selectedArch === "all") return allRuns;
    return allRuns.filter(r => r.arch === selectedArch);
  }

  function refreshMetricSelector() {
    const sel = document.getElementById("loss-metric");
    const cur = sel.value || desiredMetric || "val_loss";
    const keySet = new Set(DEFAULT_METRICS);
    for (const r of allRuns) {
      for (const k of (r.available_metrics || [])) keySet.add(k);
    }
    const keys = [...keySet];
    sel.innerHTML = keys.map(k => `<option value="${escHtml(k)}">${escHtml(k)}</option>`).join("");
    sel.value = keys.includes(cur) ? cur : "val_loss";
    desiredMetric = sel.value;
  }

  function renderArchPills() {
    const archs = ["all", ...new Set(allRuns.map(r => r.arch).filter(Boolean))];
    if (!archs.includes(selectedArch)) selectedArch = "all";
    const el = document.getElementById("arch-pills");
    el.innerHTML = archs.map(a =>
      `<span class="pill ${selectedArch === a ? "active" : ""}" data-arch="${escHtml(a)}">${escHtml(a)}</span>`
    ).join("");
    el.querySelectorAll(".pill").forEach(p => {
      p.onclick = () => {
        selectedArch = p.dataset.arch;
        renderArchPills();
        renderRunPills();
        renderAll();
      };
    });
  }

  function renderRunPills() {
    const visible = filteredRuns();
    document.getElementById("run-count").textContent = `${visible.length} / ${allRuns.length} run(s)`;
    const pillsEl = document.getElementById("run-pills");
    pillsEl.innerHTML = visible.map((r, idx) => {
      const act = selectedRuns.has(r.name) ? "active" : "";
      const liveCls = r.status === "active" ? "live-pill" : "";
      const liveTag = r.status === "active" ? ` <b style="color:#56d364;">LIVE</b>` : "";
      const col = PALETTE[idx % PALETTE.length];
      return `<span class="pill ${act} ${liveCls}" data-name="${escHtml(r.name)}"><span class="dot-sm" style="background:${col}"></span>${escHtml(r.name)}${liveTag} [${r.last_step}/${r.total_steps}]</span>`;
    }).join("");
    pillsEl.querySelectorAll(".pill").forEach(el => {
      el.onclick = async () => {
        const n = el.dataset.name;
        if (selectedRuns.has(n)) selectedRuns.delete(n); else selectedRuns.add(n);
        await fetchNeeded();
        renderAll();
      };
    });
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
      title.innerHTML = `<span class="badge badge-done">IDLE</span><span style="font-weight:500;color:var(--muted);">No training run currently active${latest ? ` &mdash; latest: <b style="color:var(--text)">${escHtml(latest.name)}</b> (${fmtAge(latest.age_sec)})` : ""}</span>`;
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
      + `<span>${escHtml(r.name)}</span>`
      + `<span class="sub">(${escHtml(r.arch)} &middot; ${stageLabel} &middot; updated ${fmtAge(r.age_sec)})</span>`;

    const primaryName = document.getElementById("primary-run").value;
    actions.innerHTML = primaryName !== r.name
      ? `<button id="btn-focus-live">Focus in Charts</button>`
      : `<span class="sub" style="color:#7ee787;">Showing in primary charts</span>`;
    const btn = document.getElementById("btn-focus-live");
    if (btn) {
      btn.onclick = () => focusRun(r.name);
    }

    stats.innerHTML =
      `<span>Tokens: <b>${fmtNum(r.tokens_seen)}</b></span>`
      + `<span>Loss: <b>${r.last_loss != null ? r.last_loss.toFixed(4) : "-"}</b>${r.last_val != null ? ` (val ${r.last_val.toFixed(4)})` : ""}</span>`
      + `<span>Speed: <b>${r.tok_per_sec ? (r.tok_per_sec / 1e3).toFixed(1) + "k tok/s" : "-"}</b>${r.tflops ? ` (${r.tflops.toFixed(1)} TF/s)` : ""}</span>`
      + `<span>GPU: <b>${r.gpu_temp_c != null ? r.gpu_temp_c.toFixed(0) + "°C" : "-"} / ${r.gpu_power_w != null ? r.gpu_power_w.toFixed(0) + "W" : "-"}</b>${r.vram_peak_mib ? ` &middot; ${(r.vram_peak_mib / 1024).toFixed(2)} GiB` : ""}</span>`
      + `<span>Elapsed / ETA: <b>${fmtDur(r.wall_sec)} / ${fmtDur(r.eta_sec)}</b></span>`;
    progWrap.style.display = "block";
    progFill.style.width = `${pct.toFixed(1)}%`;
  }

  function renderScoreboard(primaryName) {
    const box = document.getElementById("scoreboard-box");
    const visible = filteredRuns();
    if (!visible.length) { box.innerHTML = `<div class="sub">No runs found.</div>`; return; }
    let html = "<table><tr><th>Run</th><th>Arch</th><th>Status</th><th>Steps</th><th>Tokens</th><th>Best Val</th><th>Last Val</th><th>Tok/s</th><th>TF/s</th><th>Peak VRAM</th><th>Wall</th></tr>";
    visible.forEach(r => {
      const classes = [];
      if (r.status === "active") classes.push("live-row");
      if (r.name === primaryName) classes.push("primary-row");
      const qtag = r.queue_job && r.queue_job.pueue_id != null
        ? ` <span class="tag" title="Queued via hula-q">q#${r.queue_job.pueue_id}</span>` : "";
      html += `<tr class="${classes.join(" ")}">
        <td>${escHtml(r.name)}${qtag}</td>
        <td><span class="tag">${escHtml(r.arch)}</span></td>
        <td>${statusBadge(r)}</td>
        <td>${r.last_step}/${r.total_steps}</td>
        <td>${fmtNum(r.tokens_seen)}</td>
        <td>${r.best_val != null ? r.best_val.toFixed(4) : "-"}</td>
        <td>${r.last_val != null ? r.last_val.toFixed(4) : "-"}</td>
        <td>${r.tok_per_sec ? (r.tok_per_sec / 1e3).toFixed(1) + "k" : "-"}</td>
        <td>${r.tflops ? r.tflops.toFixed(1) : "-"}</td>
        <td>${r.vram_peak_mib ? (r.vram_peak_mib / 1024).toFixed(2) + " GiB" : "-"}</td>
        <td>${fmtDur(r.wall_sec)}</td>
      </tr>`;
    });
    html += "</table>";
    box.innerHTML = html;
  }

  function renderAll() {
    savePrefs();
    const axis = document.getElementById("x-axis").value;
    const lossMetric = document.getElementById("loss-metric").value || "val_loss";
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

    const kmap = cfg.resolved_kernels ? Object.entries(cfg.resolved_kernels).map(([k, v]) => `${k}:${v}`).join(" | ") : "";
    document.getElementById("kernel-line").textContent =
      `Primary: ${primaryName} (${cfg.arch || cfg.stage || "?"} | ${(cfg.param_count || 0).toLocaleString()} params) ${kmap}`;

    const step = last.step || 0;
    document.getElementById("kpi-step").textContent = `${step} / ${totalSteps}`;
    document.getElementById("kpi-prog").style.width = `${Math.min(100, (100 * step) / totalSteps).toFixed(1)}%`;
    const lastVal = [...rows].reverse().find(r => r.val_loss !== undefined)?.val_loss;
    const trLoss = last.train_loss_ema ?? last.train_loss;
    document.getElementById("kpi-loss").textContent = `${lastVal !== undefined ? lastVal.toFixed(4) : "-"} / ${trLoss !== undefined ? trLoss.toFixed(4) : "-"}`;
    document.getElementById("kpi-loss-sub").textContent = `tokens: ${fmtNum(last.tokens_seen || 0)} | flops: ${fmtNum(last.cumulative_flops || 0)}`;
    document.getElementById("kpi-tps").textContent = last.tok_per_sec ? `${(last.tok_per_sec / 1e3).toFixed(1)}k tok/s` : "-";
    document.getElementById("kpi-tflops").textContent = last.tflops ? `${last.tflops.toFixed(1)} TFLOP/s (${(last.tflops / 176 * 100).toFixed(1)}% MFU)` : "-";
    document.getElementById("kpi-vram").textContent = last.vram_peak_mib ? `${(last.vram_peak_mib / 1024).toFixed(2)} GiB` : "-";
    document.getElementById("kpi-vram-sub").textContent = last.vram_alloc_mib ? `live ${(last.vram_alloc_mib / 1024).toFixed(2)} / ${(last.vram_total_mib / 1024).toFixed(1)} GiB` : "-";
    document.getElementById("kpi-pwr").textContent = last.gpu_temp_c ? `${last.gpu_temp_c.toFixed(0)}°C / ${last.gpu_power_w?.toFixed(0)}W` : "-";
    document.getElementById("kpi-util").textContent = last.gpu_util_pct !== undefined ? `GPU util ${last.gpu_util_pct.toFixed(0)}% (cap ${last.gpu_power_limit_w?.toFixed(0)}W)` : "-";
    document.getElementById("kpi-eta").textContent = `${fmtDur(last.wall_sec)} / ETA ${fmtDur(last.eta_sec)}`;
    document.getElementById("kpi-lr").textContent = last.lr ? `LR ${last.lr.toExponential(2)} | grad ${last.grad_norm?.toFixed(2) ?? "-"}` : "-";

    // Multi-exit validation curves (Mantis-Turbo / Trapdoor-24M)
    const exitKeys = [...new Set(rows.flatMap(r => Object.keys(r)).filter(k => /^val_loss_[cr]\d+$/.test(k)))].sort();
    const exitsCard = document.getElementById("card-exits");
    if (exitKeys.length > 0) {
      exitsCard.style.display = "block";
      const exitSeries = exitKeys.map((ek, idx) => ({
        label: ek,
        color: PALETTE[idx % PALETTE.length],
        pts: smoothPts(rows.filter(r => r[ek] !== undefined).map(r => [getXVal(r, axis), r[ek]]), smoothAlpha),
      }));
      drawLineChart("c-exits", "leg-exits", "tt-exits", exitSeries);
    } else {
      exitsCard.style.display = "none";
    }

    // Pass-2 local attention mass (Loop30; auto-hide when absent and multi-exit is shown)
    const massRow = [...rows].reverse().find(r => r.local_attn_mass && r.local_attn_mass.bin_labels);
    const localMassCard = document.getElementById("card-local-mass");
    if (massRow) {
      localMassCard.style.display = "block";
      const m = massRow.local_attn_mass;
      const ms = [{
        label: "Uniform baseline",
        color: "#8ea0bd", dash: [5, 4], width: 2.0,
        pts: m.uniform_baseline.map((y, i) => [i, y]),
      }];
      Object.entries(m.layers || {}).forEach(([lname, lval], idx) => {
        ms.push({ label: `Core ${lname}`, color: PALETTE[idx % PALETTE.length], pts: lval.mean_by_bin.map((y, i) => [i, y]) });
      });
      drawLineChart("c-local-mass", "leg-local-mass", "tt-local-mass", ms, { yMin: 0, yMax: 0.65, xLabels: m.bin_labels });
    } else {
      localMassCard.style.display = exitKeys.length > 0 ? "none" : "block";
      drawLineChart("c-local-mass", "leg-local-mass", "tt-local-mass", []);
    }

    // Gate openness & relative residual update (auto-hide when absent)
    const gateRows = rows.filter(r => r.gates && Object.keys(r.gates).length > 0);
    const gateRowEl = document.getElementById("row-loop30-gates");
    if (gateRows.length > 0) {
      gateRowEl.style.display = "grid";
      const allKeys = Object.keys(gateRows[gateRows.length - 1].gates).sort();
      const showKeys = gateFilter === "p2" ? allKeys.filter(k => k.includes("_p2_"))
                     : gateFilter === "p1" ? allKeys.filter(k => k.includes("_p1_")) : allKeys;
      const meanSeries = showKeys.map((k, i) => ({
        label: k, color: PALETTE[i % PALETTE.length],
        dash: k.includes("_p1_") && gateFilter === "all" ? [4, 3] : [],
        pts: smoothPts(gateRows.map(r => [getXVal(r, axis), r.gates[k]?.mean]).filter(p => p[1] !== undefined), smoothAlpha),
      }));
      drawLineChart("c-gates", "leg-gates", "tt-gates", meanSeries);

      const p2Keys = allKeys.filter(k => k.includes("_p2_"));
      const updSeries = p2Keys.map((k, i) => ({
        label: k, color: PALETTE[i % PALETTE.length],
        pts: smoothPts(gateRows.map(r => [getXVal(r, axis), r.gates[k]?.[updMode]]).filter(p => p[1] !== undefined), smoothAlpha),
      }));
      drawLineChart("c-rel-upd", "leg-rel-upd", "tt-rel-upd", updSeries);
    } else {
      gateRowEl.style.display = "none";
    }

    // Residual RMS norms
    const residRows = rows.filter(r => r.resid_rms && Object.keys(r.resid_rms).length > 0);
    if (residRows.length > 0) {
      const rKeys = Object.keys(residRows[residRows.length - 1].resid_rms);
      const residSeries = rKeys.map((rk, i) => ({
        label: rk, color: PALETTE[i % PALETTE.length],
        pts: residRows.map(r => [getXVal(r, axis), r.resid_rms[rk]]).filter(p => p[1] !== undefined),
      }));
      drawLineChart("c-resid", "leg-resid", "tt-resid", residSeries);
    } else {
      drawLineChart("c-resid", "leg-resid", "tt-resid", []);
    }

    // Per-group grad norms (dynamic keys so controllers / gear_b / experts appear automatically!)
    const gradRows = rows.filter(r => r.grad_groups && Object.keys(r.grad_groups).length > 0);
    const gradKeys = gradRows.length > 0 ? Object.keys(gradRows[gradRows.length - 1].grad_groups) : ["embed", "in_out", "core", "gates"];
    const gradSeries = gradKeys.map((gk, i) => ({
      label: gk, color: PALETTE[i % PALETTE.length],
      pts: smoothPts(gradRows.filter(r => r.grad_groups[gk] !== undefined).map(r => [getXVal(r, axis), r.grad_groups[gk]]), smoothAlpha),
    }));
    drawLineChart("c-grads", "leg-grads", "tt-grads", gradSeries);

    // Evaluations & heatmap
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
      label.textContent = `${lastEval.suite} · step ${lastEval.step} · ${lastEval.elapsed_s.toFixed(1)} s · ${lastEval.manifest_hash.slice(0, 8)}` +
        (baseEval ? ` · baseline step ${baseEval.step}` : " · no matching baseline");
      scores.append(label);
      const table = document.createElement("table");
      const headings = table.insertRow();
      for (const title of ["Measure", "Primary", "Baseline"]) headings.insertCell().textContent = title;
      for (const [name, key, field] of [
        ["8–10 hops", "deep"], ["2–4 hops", "shallow"], ["Synthetic ID", "synth/id"],
        ["Synthetic OOD", "synth/ood"], ["bAbI", "babi"], ["Gym", "gym"], ["Final word", "lambada"],
        ["Grammar", "blimp"], ["HellaSwag", "hellaswag", "acc_norm"], ["Next line", "code"],
        ["Python parse", "python", "parse"], ["Python pass@1", "python", "pass_at_1"]]) {
        const row = table.insertRow();
        row.insertCell().textContent = name;
        for (const result of [lastEval, baseEval]) {
          const value = result?.metrics?.[key]?.[field || "accuracy"];
          row.insertCell().textContent = value == null ? "—" : (100 * value).toFixed(1) + "%";
        }
      }
      scores.append(table);
    }

    const ablBox = document.getElementById("ablation-box");
    if (lastEval?.suite && lastEval.gate_ablation) {
      let html = "<table><tr><th>Condition</th><th>Grid accuracy</th><th>Answer loss</th></tr>";
      for (const [mode, v] of Object.entries(lastEval.gate_ablation)) {
        html += `<tr><td>${escHtml(mode)}</td><td>${(100 * v.accuracy).toFixed(1)}%</td><td>${v.answer_loss.toFixed(4)}</td></tr>`;
      }
      ablBox.innerHTML = html + "</table>";
    } else if (lastEval && lastEval.gate_ablation) {
      const baseLoss = lastEval.gate_ablation.normal_learned?.val_loss;
      let html = "<table><tr><th>Config</th><th>Val Loss</th><th>&Delta; vs Normal</th><th>ID EM</th><th>OOD EM</th></tr>";
      for (const [mode, v] of Object.entries(lastEval.gate_ablation)) {
        const d = (baseLoss !== undefined && v.val_loss !== undefined) ? (v.val_loss - baseLoss) : null;
        const dStr = d === null ? "-" : (d >= 0 ? `+${d.toFixed(4)}` : d.toFixed(4));
        html += `<tr><td>${escHtml(mode)}</td><td>${v.val_loss?.toFixed(4) ?? "-"}</td><td>${dStr}</td>`
          + `<td>${v.id_em !== undefined ? (v.id_em * 100).toFixed(1) + "%" : "-"}</td>`
          + `<td>${v.ood_em !== undefined ? (v.ood_em * 100).toFixed(1) + "%" : "-"}</td></tr>`;
      }
      ablBox.innerHTML = html + "</table>";
    } else {
      ablBox.innerHTML = `<span class="sub">No gate ablation logged for ${escHtml(primaryName)} yet.</span>`;
    }

    const hmBox = document.getElementById("heatmap-box");
    if (lastEval && lastEval.pointer_grid && Object.keys(lastEval.pointer_grid).length > 0) {
      const g = lastEval.pointer_grid;
      const bg = (hmMode === "delta" && baseEval && baseEval.pointer_grid) ? baseEval.pointer_grid : null;
      const lengths = Object.keys(g).sort((a, b) => Number(a) - Number(b));
      const hops = Object.keys(g[lengths[0]]).sort((a, b) => Number(a) - Number(b));
      const titleNote = bg ? `<div class="sub">Showing ${escHtml(primaryName)} &minus; ${escHtml(baselineName)}</div>` : `<div class="sub">Showing ${escHtml(primaryName)} raw EM</div>`;
      let html = titleNote + "<table><tr><th>Len \\ Hops</th>" + hops.map(h => `<th>${h} hops</th>`).join("") + "</tr>";
      for (const L of lengths) {
        html += `<tr><td>${L} tok</td>`;
        for (const h of hops) {
          const acc = g[L][h];
          if (bg && bg[L] && bg[L][h] !== undefined) {
            const delta = acc - bg[L][h];
            const color = delta >= 0
              ? `rgba(63,185,80,${Math.min(0.75, Math.abs(delta) * 2.5).toFixed(2)})`
              : `rgba(248,81,73,${Math.min(0.75, Math.abs(delta) * 2.5).toFixed(2)})`;
            html += `<td class="hm-cell" style="background:${color}">${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}%</td>`;
          } else {
            html += `<td class="hm-cell" style="background:rgba(63,185,80,${(acc * 0.65).toFixed(2)})">${(acc * 100).toFixed(1)}%</td>`;
          }
        }
        html += "</tr>";
      }
      hmBox.innerHTML = html + "</table>";
    } else {
      hmBox.innerHTML = `<span class="sub">No pointer-chasing grid eval logged for ${escHtml(primaryName)} yet.</span>`;
    }
  }

  async function fetchNeeded() {
    const need = new Set([
      ...selectedRuns,
      document.getElementById("primary-run").value,
      document.getElementById("baseline-run").value,
    ]);
    await Promise.all([...need].filter(Boolean).map(async name => {
      const r = await fetch(`/api/run/${encodeURIComponent(name)}`);
      if (r.ok) runCache[name] = await r.json();
    }));
  }

  async function focusRun(runName) {
    document.getElementById("follow-live").checked = false;
    selectedArch = "all";
    renderArchPills();
    selectedRuns.add(runName);
    const pSel = document.getElementById("primary-run");
    if (allRuns.some(r => r.name === runName)) {
      pSel.value = runName;
    }
    await fetchNeeded();
    renderRunPills();
    renderAll();
  }

  async function poll() {
    try {
      const res = await fetch("/api/runs");
      if (!res.ok) return;
      allRuns = await res.json();
      if (selectedRuns.size === 0 && allRuns.length > 0) {
        allRuns.slice(0, 4).forEach(r => selectedRuns.add(r.name));
      }

      refreshMetricSelector();
      renderArchPills();

      const pSel = document.getElementById("primary-run");
      const bSel = document.getElementById("baseline-run");
      const followLive = document.getElementById("follow-live").checked;
      const activeRun = allRuns.find(r => r.status === "active");
      const prevP = pSel.value, prevB = bSel.value;

      pSel.innerHTML = allRuns.map(r => `<option value="${escHtml(r.name)}">${r.status === "active" ? "● LIVE " : ""}${escHtml(r.name)}</option>`).join("");
      bSel.innerHTML = allRuns.map(r => `<option value="${escHtml(r.name)}">${escHtml(r.name)}</option>`).join("");

      if (followLive && activeRun) {
        pSel.value = activeRun.name;
        selectedRuns.add(activeRun.name);
      } else if (prevP && allRuns.some(r => r.name === prevP)) {
        pSel.value = prevP;
      } else if (allRuns.length > 0) {
        pSel.value = allRuns[0].name;
      }

      if (prevB && allRuns.some(r => r.name === prevB)) {
        bSel.value = prevB;
      } else {
        const firstCtrl = allRuns.find(r => r.stage === "stage2b") || allRuns.find(r => r.mode === "one_pass") || allRuns[1] || allRuns[0];
        if (firstCtrl) bSel.value = firstCtrl.name;
      }

      renderRunPills();
      await fetchNeeded();
      if (window.HULA.getActiveTab() === "runs") renderAll();
    } catch (_) {}
  }

  window.addEventListener("DOMContentLoaded", () => {
    ["x-axis", "loss-metric", "clip-step0", "gate-filter", "upd-mode", "hm-mode", "eval-suite"].forEach(id => {
      document.getElementById(id).onchange = () => {
        if (id === "loss-metric") desiredMetric = document.getElementById(id).value;
        renderAll();
      };
    });
    document.getElementById("primary-run").onchange = async () => {
      document.getElementById("follow-live").checked = false;
      await fetchNeeded();
      renderAll();
    };
    document.getElementById("baseline-run").onchange = async () => {
      await fetchNeeded();
      renderAll();
    };
    document.getElementById("follow-live").onchange = poll;
    document.getElementById("smooth").oninput = e => {
      document.getElementById("smooth-val").textContent = Number(e.target.value).toFixed(2);
      renderAll();
    };
    window.addEventListener("resize", () => {
      if (window.HULA.getActiveTab() === "runs") renderAll();
    });
  });

  return { poll, renderAll, focusRun };
})();
