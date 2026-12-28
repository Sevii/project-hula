/* Canvas charts and model-specific evaluations. */
window.HULA_CHARTS = (() => {
  const { PALETTE, fmtNum, escHtml } = window.HULA;
  const chartMeta = {};

  function tick(value, span) {
    if (Math.abs(value) >= 10000) return fmtNum(value);
    if (span < 0.001) return value.toExponential(2);
    return value.toLocaleString("en-US", {maximumFractionDigits: Math.max(0, 2 - Math.floor(Math.log10(span)))});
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
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 59, r: 25, t: 15, b: 32 };
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

    const valid = seriesList.map(s => ({...s, pts: s.pts.filter(p => p.every(Number.isFinite))}))
      .filter(s => s.pts.length);
    document.getElementById(tooltipId).style.display = "none";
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

    ctx.strokeStyle = "#29323f"; ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.fillStyle = "#9caabc"; ctx.font = "11px system-ui";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const gy = pad.t + (plotH * i) / 4;
      const val = maxY - ((maxY - minY) * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(W - pad.r, gy); ctx.stroke();
      ctx.fillText(opts.rate ? (100 * val).toFixed(1) + "%" : tick(val, maxY - minY), pad.l - 12, gy + 4);
    }
    ctx.textAlign = "center";
    if (opts.xLabels) {
      opts.xLabels.forEach((lbl, idx) => {
        ctx.fillText(lbl, Math.max(pad.l, sx(idx)), H - 8);
      });
    } else {
      const target = (maxX - minX) / Math.max(2, Math.floor(plotW / 88));
      const unit = 10 ** Math.floor(Math.log10(target));
      const spacing = [1, 2, 2.5, 5, 10].find(n => n * unit >= target) * unit;
      const interval = opts.steps ? Math.ceil(spacing) : spacing;
      const start = Math.ceil(minX / interval) * interval;
      for (let i = 0; i <= 30; i++) {
        const val = start + i * interval;
        if (val > maxX) break;
        ctx.fillText(opts.steps ? val.toLocaleString() : tick(val, maxX - minX), sx(val), H - 7);
      }
    }

    for (const s of valid) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2; ctx.lineJoin = "round";
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      s.pts.forEach(([x, y], i) => {
        const px = sx(x), py = sy(y);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      if (opts.area && valid.length === 1) {
        const gradient = ctx.createLinearGradient(0, pad.t, 0, pad.t + plotH);
        gradient.addColorStop(0, s.color + "3b");
        gradient.addColorStop(1, s.color + "02");
        ctx.lineTo(sx(s.pts.at(-1)[0]), pad.t + plotH);
        ctx.lineTo(sx(s.pts[0][0]), pad.t + plotH);
        ctx.closePath();
        ctx.fillStyle = gradient;
        ctx.fill();
        const [x, y] = s.pts.at(-1);
        ctx.fillStyle = s.color;
        ctx.beginPath(); ctx.arc(sx(x), sy(y), 4, 0, Math.PI * 2); ctx.fill();
      }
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

    for (const s of m.valid) {
      let best = s.pts[0], bestD = Math.abs(s.pts[0][0] - targetX);
      for (const p of s.pts) {
        const d = Math.abs(p[0] - targetX);
        if (d < bestD) { bestD = d; best = p; }
      }
      const x = m.opts.xLabels?.[best[0]] ?? fmtNum(best[0]);
      const y = m.opts.rate ? (100 * best[1]).toFixed(2) + "%" : fmtNum(best[1]);
      lines.push(`<span style="color:${s.color}">&#9632;</span> ${escHtml(s.label)} · ${escHtml(x)} &nbsp;<b>${y}</b>`);
    }
    tt.innerHTML = lines.join("<br/>");
    tt.style.display = "block";
    const left = mx + 14 + tt.offsetWidth > m.W ? Math.max(4, mx - tt.offsetWidth - 14) : mx + 14;
    tt.style.left = `${left}px`;
    tt.style.top = `10px`;
  }

  function getXVal(row, axis) {
    if (axis === "wall_sec") return row.wall_sec / 60.0;
    return row[axis];
  }

  function diagnostics(rows, axis, smoothAlpha) {
    const gateFilter = document.getElementById("gate-filter").value;
    const updMode = document.getElementById("upd-mode").value;
    // Multi-exit validation curves (Mantis-Turbo / Trapdoor-24M)
    const exitKeys = [...new Set(rows.flatMap(r => Object.keys(r)).filter(k => /^val_loss_(?:c|r|rb|p)\d+$/.test(k)))].sort();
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
      localMassCard.style.display = "none";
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
    document.getElementById("c-resid").closest(".card").hidden = !residRows.length;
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
    document.getElementById("c-grads").closest(".card").hidden = !gradRows.length;
    const gradKeys = gradRows.length > 0 ? Object.keys(gradRows[gradRows.length - 1].grad_groups) : ["embed", "in_out", "core", "gates"];
    const gradSeries = gradKeys.map((gk, i) => ({
      label: gk, color: PALETTE[i % PALETTE.length],
      pts: smoothPts(gradRows.filter(r => r.grad_groups[gk] !== undefined).map(r => [getXVal(r, axis), r.grad_groups[gk]]), smoothAlpha),
    }));
    drawLineChart("c-grads", "leg-grads", "tt-grads", gradSeries);

  }

  function evaluation(primaryName, primary, baselineName, baseline) {
    // Evaluations & heatmap
    const hmMode = document.getElementById("hm-mode").value;
    const evals = primary.evals || [];
    const suite = document.getElementById("eval-suite").value;
    const lastEval = evals.findLast(e => !suite || e.suite === suite);
    const baseEval = baseline?.evals?.findLast(e =>
      e.suite === lastEval?.suite && e.version === lastEval?.version &&
      e.manifest_hash === lastEval?.manifest_hash && e.tokenizer === lastEval?.tokenizer);
    const scores = document.getElementById("suite-scores");
    document.getElementById("heatmap-box").closest(".card").hidden = !lastEval?.pointer_grid;
    const record = document.getElementById("eval-record");
    record.hidden = !lastEval || !!(lastEval.suite || lastEval.gate_ablation || lastEval.pointer_grid);
    scores.closest(".card").hidden = !evals.some(e => e.suite || e.gate_ablation);
    document.getElementById("baseline-control").hidden = !evals.some(e => e.suite || e.pointer_grid);
    if (!record.hidden) {
      const pre = document.createElement("pre");
      pre.textContent = JSON.stringify(lastEval, null, 2);
      record.replaceChildren("Latest evaluation", pre);
    }
    scores.replaceChildren();
    if (lastEval?.suite) {
      const label = document.createElement("p");
      label.textContent = `${lastEval.suite} · step ${lastEval.step} · ${lastEval.elapsed_s?.toFixed(1) ?? "—"} s · ${lastEval.manifest_hash?.slice(0, 8) ?? ""}` +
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
      let html = titleNote + "<table><tr><th>Len \\ Hops</th>" + hops.map(h => `<th>${escHtml(h)} hops</th>`).join("") + "</tr>";
      for (const L of lengths) {
        html += `<tr><td>${escHtml(L)} tok</td>`;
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

  return { drawLineChart, smoothPts, getXVal, diagnostics, evaluation };
})();
