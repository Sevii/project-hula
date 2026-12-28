/* Run discovery, selection, live status and comparisons. */
window.HULA_RUNS = (() => {
  const { PALETTE, fmtNum, fmtDur, fmtAge, escHtml } = window.HULA;
  const charts = window.HULA_CHARTS;
  const $ = id => document.getElementById(id);
  const labels = {
    active: "Running", completed: "Completed", stopped: "Stopped", queued: "Queued",
    paused: "Paused", stashed: "Stashed", failed: "Failed", no_updates: "No updates",
  };
  const fields = {
    val_loss: "Validation loss", train_loss_ema: "Training loss (EMA)", train_loss: "Training loss",
    pg_loss: "Policy loss", reward_mean: "Mean reward", pass_rate: "Pass rate", kl_k3: "KL (k3)",
    grad_norm: "Gradient norm", sup_tok_per_sec: "Supervised tokens/s", stage_examples_seen: "Examples",
    stage_supervised_tokens: "Supervised tokens", step_s: "Step time (s)",
    step: "Steps", wall_sec: "Time (min)", cumulative_flops: "Cumulative FLOPs", tokens_seen: "Tokens",
  };
  let history = [], tasks = [], runs = [], visible = [];
  let phase = "all", selected = "", panel = "overview", comparing = false;
  let historyOpen = false, browsing = false;
  let lastListHtml = "";
  const overlays = new Set();
  const cache = new Map();
  let preferences = {};
  try { preferences = JSON.parse(localStorage.getItem("hula_prefs") || "{}") || {}; } catch {}
  const settings = {smooth: "smooth", clipStep0: "clip-step0", gateFilter: "gate-filter", updMode: "upd-mode", hmMode: "hm-mode"};
  const property = el => el.type === "checkbox" ? "checked" : "value";
  for (const [key, id] of Object.entries(settings)) {
    if (preferences[key] != null) $(id)[property($(id))] = preferences[key];
  }

  function savePrefs() {
    for (const [key, id] of Object.entries(settings)) preferences[key] = $(id)[property($(id))];
    try { localStorage.setItem("hula_prefs", JSON.stringify(preferences)); } catch {}
  }

  function options(id, values, value, names = {}) {
    const el = $(id);
    const html = values.map(v => `<option value="${escHtml(v)}">${escHtml(names[v] || v)}</option>`).join("");
    if (el.innerHTML !== html) el.innerHTML = html;
    el.value = values.includes(value) ? value : values[0] || "";
    return el.value;
  }

  const shortName = name => name.split("/").at(-1);
  const num = n => Number.isFinite(n) ? n.toLocaleString() : "—";
  const fixed = v => v == null ? "—" : v.toFixed(4);
  const rate = v => v == null ? "—" : (100 * v).toFixed(1) + "%";
  const step = r => r.total_steps ? `${num(r.last_step)} / ${num(r.total_steps)}` : num(r.last_step);
  const status = r => ["failed", "no_updates"].includes(r.outcome) ? r.outcome : r.status;
  const primary = () => runs.find(r => r.name === selected);
  const chosen = () => [primary(), ...runs.filter(r => overlays.has(r.name))].filter(Boolean);

  function combineRuns() {
    const byName = new Map(history.map(r => [r.name, {...r}]));
    for (const t of tasks) {
      if (!t.method || !["running", "queued", "paused", "stashed"].includes(t.state)) continue;
      const name = t.run_id || `#${t.id} ${t.name}`;
      let r = byName.get(name);
      if (r?.job || (r?.status === "completed" && t.state !== "running")) continue;
      if (!r) {
        r = {name, arch: name.includes("/") ? name.split("/")[0] : t.group, method: t.method,
          phase: t.method === "Pretraining" ? "pretrain" : "posttrain", available_metrics: []};
        byName.set(name, r);
      }
      r.job = t;
      r.status = t.state === "running" ? "active" : t.state;
    }
    const priority = {active: 0, paused: 1, queued: 2, stashed: 3};
    runs = [...byName.values()].sort((a, b) => (priority[a.status] ?? 4) - (priority[b.status] ?? 4));
  }

  function filterRuns() {
    const subset = runs.filter(r => phase === "all" || r.phase === phase);
    for (const [key, label] of [["arch", "All models"], ["method", "All methods"], ["status", "All states"]]) {
      const id = "filter-" + key;
      const items = [...new Set(subset.map(r => key === "status" ? status(r) : r[key]))].sort();
      options(id, ["", ...items], $(id).value, {"": label, ...(key === "status" ? labels : {})});
    }
    const query = $("run-search").value.trim().toLowerCase();
    const arch = $("filter-arch").value, method = $("filter-method").value, state = $("filter-status").value;
    $("filter-btn").classList.toggle("filtered", Boolean(arch || method || state));
    visible = subset.filter(r => (!arch || r.arch === arch) && (!method || r.method === method)
      && (!state || status(r) === state)
      && [r.name, r.arch, r.method, r.task, r.job?.name].join(" ").toLowerCase().includes(query));
    browsing = phase !== "all" || comparing || !!(query || arch || method || state);
    $("run-count").textContent = (query || arch || method || state) ? `${visible.length} of ${subset.length}` : subset.length;
    for (const b of $("phases").children) {
      b.setAttribute("aria-pressed", b.dataset.phase === phase);
      if (b.firstElementChild) b.firstElementChild.textContent = runs.filter(r => r.phase === b.dataset.phase).length;
    }
  }

  function renderList() {
    const list = $("run-list");
    const color = new Map(chosen().map((r, i) => [r.name, PALETTE[i % PALETTE.length]]));
    $("compare").setAttribute("aria-pressed", comparing);
    $("compare").querySelector("span").textContent = comparing ? "Exit compare" : "Compare";
    $("compare-hint").hidden = !comparing;
    const row = r => {
      const state = status(r);
      const selectedRow = selected === r.name;
      const mark = comparing
        ? `<span class="check" style="${color.has(r.name) ? `background:${color.get(r.name)}` : ""}">${color.has(r.name) ? "✓" : ""}</span>`
        : `<span class="indicator ${state}"></span>`;
      return `<button class="run-row ${selectedRow ? "current" : ""}" data-name="${escHtml(r.name)}"
          title="${escHtml(r.name)}" aria-pressed="${color.has(r.name)}">
          ${mark}<span class="row-content">
            <span class="row-name">${escHtml(shortName(r.name))}</span>
            <span class="row-meta"><span class="${r.phase}">${escHtml(r.method)}</span>
              <span>${escHtml(r.arch)}</span><span class="state ${state}">${labels[state]}</span></span>
          </span></button>`;
    };
    let html;
    if (!browsing) {
      const current = visible.filter(r => r.status === "active" || r.status === "queued" || r.status === "paused");
      if (!current.some(r => r.name === selected) && primary()) current.push(primary());
      const archived = visible.filter(r => !current.includes(r));
      const otherJobs = tasks.filter(t => !t.method && ["running", "queued"].includes(t.state));
      const heading = current.some(r => r.status === "active") ? "In progress" : current.some(r => r.job)
        ? "Current jobs" : $("follow-live").checked ? "Latest run" : "Selected run";
      html = current.length ? `<div class="list-heading">${heading}</div>${current.map(row).join("")}` : "";
      if (otherJobs.length) {
        html += otherJobs.slice(0, 3).map(t => `<button class="run-row" data-queue>
          <span class="indicator ${t.state === "running" ? "active" : "queued"}"></span>
          <span class="row-content"><span class="row-name">${escHtml(t.name)}</span>
          <span class="row-meta">Job #${t.id} · ${escHtml(t.group)}
          <span class="state ${t.state === "running" ? "active" : "queued"}">${t.state === "running" ? "Running" : "Queued"}</span></span></span></button>`).join("");
      }
      if (archived.length) {
        html += `<button id="history-toggle" aria-expanded="${historyOpen}">
          <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10a9 9 0 1 1 1 7M3 4v6h6M12 7v5l4 2"/></svg>
          Run history <span>${archived.length}</span>
          <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg></button>`;
        if (historyOpen) html += archived.map(row).join("");
      }
    } else {
      html = visible.map(row).join("");
    }
    html ||= `<div class="empty-list">${runs.length ? 'No matching runs.<br><button class="plain" id="reset-all">Clear filters</button>' : "No runs yet."}</div>`;
    if (lastListHtml !== html) {
      lastListHtml = html;
      const toggleFocused = document.activeElement.id === "history-toggle";
      const focused = document.activeElement.dataset.name;
      list.innerHTML = html;
      if (toggleFocused) $("history-toggle")?.focus({preventScroll:true});
      if (focused) Array.from(list.children).find(b => b.dataset.name === focused)?.focus({preventScroll: true});
    }
  }

  function renderHeader(r) {
    const state = status(r);
    $("run-meta").innerHTML = `<span class="status ${state}"><i></i>${labels[state]}</span>` +
      [r.method, r.arch, r.task, r.age_sec == null ? "" : `Updated ${fmtAge(r.age_sec)}`]
        .filter(Boolean).map(v => `<span>${escHtml(v)}</span>`).join("");
    $("run-title").textContent = shortName(r.name);
    $("run-title").title = r.name;
    const job = r.job || tasks.find(t => t.id === r.queue_job?.pueue_id);
    $("view-logs").hidden = !job;
    if (job) {
      $("view-logs").textContent = `Logs #${job.id}`;
      $("view-logs").onclick = () => window.HULA_QUEUE.openLogs(job.id, job.name);
    }
    const pct = r.total_steps ? Math.min(100, 100 * r.last_step / r.total_steps) : null;
    const time = [];
    if (r.wall_sec != null) time.push(fmtDur(r.wall_sec) + " elapsed");
    if (state === "active" && r.eta_sec != null) time.push(`~${fmtDur(r.eta_sec)} left`);
    $("progress").innerHTML = pct != null || r.last_step
      ? `<div class="progress-label"><span>Step <b>${step(r)}</b>${pct == null ? "" : ` <strong>${pct.toFixed(1)}%</strong>`}</span>
          <span>${time.join(" · ")}</span></div>` +
          (pct == null ? "" : `<div class="prog-bar"><div class="prog-fill" style="width:${pct}%"></div></div>`) : "";
    let stats;
    if (r.method === "RLOO probe") {
      stats = [["Sampled reward", fixed(r.reward_mean)], ["Sampled pass", rate(r.pass_rate)],
        ["Greedy pass", rate(r.greedy_pass_rate)], ["Pass@G", rate(r.pass_at_g_rate)]];
    } else if (r.method === "RLOO") {
      stats = [["Mean reward", fixed(r.reward_mean)], ["Pass rate", rate(r.pass_rate)],
        ["Policy loss", fixed(r.last_loss)], ["KL (k3)", fixed(r.kl_k3)]];
    } else if (r.method === "SFT diagnostic") {
      stats = [["Training loss", fixed(r.last_loss)], ["Loss drop", rate(r.drop_fraction)]];
    } else {
      const sft = r.method === "SFT";
      stats = [["Training loss", fixed(r.last_loss)],
        sft ? ["Examples", num(r.stage_examples_seen)] : r.last_val != null || r.phase === "pretrain"
          ? ["Validation loss", fixed(r.last_val)] : ["Throughput (TF/s)", r.tflops?.toFixed(1)],
        [sft ? "Supervised tokens" : "Tokens seen", fmtNum(r.tokens_seen)],
        [sft ? "Supervised tok/s" : "Tokens / sec", fmtNum(r.tok_per_sec)]];
    }
    $("stats").innerHTML = stats.filter(([,v]) => v != null && v !== "-" && v !== "—")
      .map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");
  }

  function renderDetails(r, payload) {
    const last = payload.metrics.at(-1) || {};
    const cfg = payload.config;
    const parent = payload.summary?.parent_ckpt || cfg.sft_config?.parent_ckpt || cfg.rloo_config?.parent_ckpt || cfg.init_from;
    const info = {
      "Run": r.name, "Model": r.arch, "Parameters": r.param_count ? num(r.param_count) : null,
      "Stage": r.stage, "Mode": r.mode, "Task": r.task, "Parent checkpoint": parent,
      "Started": cfg.created_at ? new Date(cfg.created_at * 1000).toLocaleString() : null,
      "Elapsed": fmtDur(r.wall_sec), "Best validation loss": fixed(r.best_val), "FLOPs": fmtNum(last.cumulative_flops),
      "Learning rate": r.lr?.toExponential(3), "Gradient norm": fixed(last.grad_norm),
      "TFLOP/s": r.tflops?.toFixed(1), "MFU (176 TFLOP/s peak)": r.tflops ? rate(r.tflops / 176) : null,
      "Allocated VRAM": last.vram_alloc_mib ? (last.vram_alloc_mib / 1024).toFixed(2) + " GiB" : null,
      "Peak VRAM": r.vram_peak_mib ? (r.vram_peak_mib / 1024).toFixed(2) + " GiB" : null,
      "GPU utilization": r.gpu_util_pct == null ? null : rate(r.gpu_util_pct / 100),
      "Temperature": r.gpu_temp_c != null ? `${r.gpu_temp_c}°C` : null,
      "Power": r.gpu_power_w != null ? `${r.gpu_power_w} W` : null,
      "Updates": r.total_updates, "Skipped": r.total_skipped,
    };
    $("detail-fields").innerHTML = Object.entries(info).filter(([,v]) => v != null && v !== "—" && v !== "-")
      .map(([k, v]) => `<dt>${k}</dt><dd>${escHtml(v)}</dd>`).join("");
    $("config").textContent = JSON.stringify(cfg, null, 2);
    $("config").parentElement.hidden = !Object.keys(cfg).length;
    $("summary-block").hidden = !Object.keys(payload.summary || {}).length;
    $("summary").textContent = JSON.stringify(payload.summary, null, 2);
  }


  function renderOverview(r, payload, axis) {
    const rows = payload.metrics;
    const summary = payload.summary || {};
    const result = $("outcome");
    let message = "";
    if (r.method === "RLOO probe" && summary.n_prompts != null) {
      message = `Probe results · ${num(summary.n_prompts)} prompts · ${num(summary.group_size)} samples per prompt · ${fmtDur(r.wall_sec)}`;
    } else if (!rows.length) {
      message = r.job ? `Job #${r.job.id} · ${r.job.description || r.job.name} · Waiting for telemetry.`
        : r.status === "completed" ? "This run has a saved result but no per-step metrics."
        : "Waiting for the first training step.";
    } else if (summary.passed != null) {
      message = `Diagnostic ${summary.passed ? "passed" : "failed"} · Loss changed from ${fixed(summary.initial_loss)} to ${fixed(summary.final_loss)}.`;
    } else if (r.total_updates != null) {
      message = `${num(r.total_updates)} updates · ${num(r.total_skipped)} skipped · ${num(summary.total_rollouts)} rollouts`;
    }
    result.hidden = !message;
    result.textContent = message;

    const metrics = r.available_metrics;
    $("curve").hidden = !metrics.length;
    const preset = r.method === "RLOO" ? "reward_mean" : r.phase === "posttrain" ? "train_loss" : "val_loss";
    const key = [preferences.metrics?.[r.method], preset, "train_loss_ema", "train_loss", "val_loss"].find(k => metrics.includes(k));
    const metric = options("loss-metric", metrics, key, fields);
    const group = chosen();
    const alpha = Number($("smooth").value);
    $("smooth-val").textContent = alpha.toFixed(2);
    $("chart-label").textContent = group.length > 1 ? "Comparison" : "Learning curve";
    const series = group.map((run, i) => {
      let points = (cache.get(run.name)?.payload?.metrics || [])
        .filter(row => Number.isFinite(row[metric]) && Number.isFinite(row[axis]));
      if ($("clip-step0").checked && points.length > 2 && points[0].step === 0 && points[0][metric] > points[1][metric] + 1.5) {
        points = points.slice(1);
      }
      const pts = charts.smoothPts(points.map(row => [charts.getXVal(row, axis), row[metric]]), alpha);
      return {label: group.length === 1 ? fields[metric] || metric : run.name, color: PALETTE[i % PALETTE.length], pts};
    });
    if (metrics.length) {
      charts.drawLineChart("c-loss", "leg-loss", "tt-loss", series,
        {area: true, steps: axis === "step", rate: metric.endsWith("_rate")});
    }
    $("leg-loss").hidden = group.length === 1;
    $("comparison").hidden = group.length === 1;
    if (group.length > 1) {
      const body = group.map((run, i) => `<tr>
        <td><span class="swatch" style="background:${series[i].color}"></span> ${escHtml(run.name)}</td>
        <td>${series[i].pts.length ? fixed(series[i].pts.at(-1)[1]) : "No matching data"}</td>
        <td>${step(run)}</td><td>${fixed(run.best_val)}</td><td>${fmtNum(run.tok_per_sec)}</td>
        <td>${run.vram_peak_mib ? (run.vram_peak_mib / 1024).toFixed(2) + " GiB" : "—"}</td>
        <td>${fmtDur(run.wall_sec)}</td></tr>`).join("");
      $("comparison").innerHTML = `<table><tr><th>Run</th><th>${escHtml(metric)}${alpha ? " (smoothed)" : ""}</th>
        <th>Step</th><th>Best val</th><th>Tok/s</th><th>Peak VRAM</th><th>Elapsed</th></tr>${body}</table>`;
    }
  }

  function renderPanels() {
    const r = primary();
    if (!r || window.HULA.getActiveTab() !== "runs") return;
    const payload = cache.get(r.name)?.payload || {config:{}, metrics:[], evals:[]};
    const rows = payload.metrics;
    const axes = ["step", "tokens_seen", "stage_supervised_tokens", "cumulative_flops", "wall_sec"]
      .filter(k => rows.some(row => Number.isFinite(row[k])));
    const axis = options("x-axis", axes, preferences.xAxis, fields) || "step";
    const diagnostics = rows.some(row => row.gates || row.local_attn_mass || row.grad_groups || row.resid_rms
      || Object.keys(row).some(k => /^val_loss_(?:c|r|rb|p)\d+$/.test(k)));
    const panels = {overview: true, diagnostics, evaluation: payload.evals.length > 0, details: true};
    if (!panels[panel]) panel = "overview";
    for (const btn of $("run-tabs").children) {
      const id = btn.dataset.panel;
      btn.hidden = !panels[id];
      btn.classList.toggle("active", id === panel);
      $(id).hidden = id !== panel;
    }
    if (panel === "overview") renderOverview(r, payload, axis);
    if (panel === "details") renderDetails(r, payload);
    if (panel === "diagnostics") charts.diagnostics(rows, axis, Number($("smooth").value));
    if (panel === "evaluation") {
      const names = history.filter(other => other.name !== r.name).map(other => other.name);
      const base = options("baseline-run", ["", ...names], $("baseline-run").value, {"": "None"});
      charts.evaluation(r.name, payload, base, cache.get(base)?.payload);
    }
  }

  function fetchPayload(r) {
    if (!r.version) return;
    const old = cache.get(r.name);
    if (old?.version === r.version) return old.request;
    const entry = {version: r.version, payload: old?.payload};
    cache.set(r.name, entry);
    entry.request = fetch(`/api/run/${encodeURIComponent(r.name)}`)
      .then(response => {
        if (!response.ok) throw new Error(`Run data unavailable (HTTP ${response.status})`);
        return response.json();
      })
      .then(data => { entry.payload = data; })
      .catch(err => {
        if (cache.get(r.name) === entry) {
          entry.version = null;
          showError(err);
        }
      });
    return entry.request;
  }

  function showError(error) {
    $("runs-error").hidden = false;
    $("runs-error").textContent = `Couldn’t refresh runs. ${error.message}`;
  }

  async function renderAll() {
    if (window.HULA.getActiveTab() !== "runs") return;
    filterRuns();
    const prev = selected;
    if (!primary() || (!comparing && !visible.some(r => r.name === selected))) {
      selected = (visible.find(r => r.status === "active" || r.available_metrics.length || r.method === "RLOO probe") || visible[0])?.name || "";
    }
    if (!comparing && $("follow-live").checked) {
      const live = visible.find(r => r.status === "active");
      const latest = !browsing && !historyOpen && visible.find(r => r.available_metrics.length || r.method === "RLOO probe");
      selected = live?.name || latest?.name || selected;
    }
    if (prev !== selected) {
      panel = "overview";
      $("eval-suite").value = "";
      $("baseline-run").value = "";
    }
    for (const name of overlays) {
      if (name === selected || !runs.some(r => r.name === name)) overlays.delete(name);
    }
    renderList();
    const r = primary();
    $("empty").hidden = !!r;
    $("run-view").hidden = !r;
    if (!r) {
      $("empty").textContent = runs.length ? "No runs match these filters." : "Waiting for runs…";
      return;
    }
    renderHeader(r);
    const need = chosen();
    if (panel === "evaluation") {
      const base = runs.find(item => item.name === $("baseline-run").value);
      if (base) need.push(base);
    }
    for (const name of cache.keys()) if (!need.some(item => item.name === name)) cache.delete(name);
    const pending = need.map(fetchPayload);
    if (r.version && !cache.get(selected)?.payload) {
      $("overview").hidden = $("diagnostics").hidden = $("evaluation").hidden = $("details").hidden = true;
      $("empty").hidden = false;
      $("empty").textContent = "Loading metrics…";
    }
    await Promise.all(pending);
    if (r.name !== selected) return;
    $("empty").hidden = true;
    renderPanels();
  }

  function resetFilters() {
    for (const id of ["run-search","filter-arch","filter-method","filter-status"]) $(id).value = "";
  }

  function focusRun(name) {
    comparing = false;
    overlays.clear();
    $("follow-live").checked = false;
    if (!visible.some(r => r.name === name)) {
      phase = "all";
      resetFilters();
    }
    selected = name;
    panel = "overview";
    $("eval-suite").value = "";
    $("baseline-run").value = "";
    renderAll();
    if (window.matchMedia("(max-width: 800px)").matches) $("workspace").scrollIntoView({block: "start"});
  }

  async function poll() {
    try {
      const res = await fetch("/api/runs");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      history = await res.json();
      $("runs-error").hidden = true;
      combineRuns();
      await renderAll();
    } catch (error) { showError(error); }
  }

  function updateQueue(newTasks) {
    tasks = newTasks;
    combineRuns();
    return renderAll();
  }

  $("run-list").onclick = e => {
    if (e.target.id === "reset-all") {
      phase = "all";
      resetFilters();
      renderAll();
      return;
    }
    if (e.target.closest("#history-toggle")) {
      historyOpen = !historyOpen;
      renderList();
      return;
    }
    if (e.target.closest("[data-queue]")) {
      window.HULA.switchTab("queue");
      return;
    }
    const name = e.target.closest("[data-name]")?.dataset.name;
    if (!name) return;
    if (!comparing || !selected) focusRun(name);
    else if (name !== selected) {
      if (overlays.has(name)) overlays.delete(name);
      else overlays.add(name);
      panel = "overview";
      renderAll();
    }
  };
  $("compare").onclick = () => {
    comparing = !comparing;
    overlays.clear();
    panel = "overview";
    renderAll();
  };
  $("phases").onclick = e => {
    const button = e.target.closest("button");
    if (!button) return;
    phase = button.dataset.phase;
    historyOpen = false;
    resetFilters();
    $("run-list").scrollTop = 0;
    renderAll();
  };
  $("run-tabs").onclick = e => {
    if (!e.target.dataset.panel) return;
    panel = e.target.dataset.panel;
    renderAll();
  };
  for (const id of ["filter-arch", "filter-status", "filter-method", "run-search"]) {
    $(id).oninput = () => { $("run-list").scrollTop = 0; renderAll(); };
  }
  $("clear-filters").onclick = () => { resetFilters(); renderAll(); };
  for (const id of ["filter-btn", "chart-settings"]) {
    const btn = $(id), element = $(btn.getAttribute("aria-controls"));
    btn.onclick = () => {
      element.hidden = !element.hidden;
      btn.setAttribute("aria-expanded", !element.hidden);
    };
  }
  $("follow-live").onchange = renderAll;
  $("baseline-run").onchange = renderAll;
  for (const id of ["x-axis", "loss-metric", "eval-suite", ...Object.values(settings)]) {
    $(id).oninput = () => {
      if (id === "x-axis") preferences.xAxis = $(id).value;
      if (id === "loss-metric") {
        preferences.metrics ||= {};
        preferences.metrics[primary().method] = $(id).value;
      }
      savePrefs();
      renderPanels();
    };
  }
  window.addEventListener("resize", renderPanels);
  return {poll, renderAll, focusRun, updateQueue};
})();
