/* Queue tab & slide-out live log viewer for Project Hula Dashboard */

window.HULA_QUEUE = (() => {
  let latestQueue = null;
  let openLogTaskId = null;

  function stateBadge(state) {
    const map = {
      running: ["badge-live", "RUNNING"],
      queued: ["badge-queued", "QUEUED"],
      stashed: ["badge-stop", "STASHED"],
      paused: ["badge-stop", "PAUSED"],
      done: ["badge-done", "DONE"],
      skipped_exists: ["badge-done", "SKIPPED"],
      failed: ["badge-fail", "FAILED"],
      failed_missing_artifact: ["badge-fail", "NO ARTIFACT"],
      killed: ["badge-fail", "KILLED"],
      dependency_failed: ["badge-fail", "DEP FAILED"],
    };
    const [cls, lbl] = map[state] || ["badge-stop", String(state || "UNKNOWN").toUpperCase()];
    return `<span class="badge ${cls}">${window.HULA.escHtml(lbl)}</span>`;
  }

  function updateHeaderSummary(q) {
    const badge = document.getElementById("tab-queue-badge");
    const strip = document.getElementById("sys-queue");
    if (!q || !q.available) {
      badge.textContent = "Offline";
      strip.innerHTML = `Queue: <b style="color:#e3b341;">offline</b>`;
      return;
    }
    const s = q.summary || {};
    const activeCnt = (s.running || 0) + (s.queued || 0);
    badge.textContent = String(activeCnt);
    const etaStr = s.remaining_est_min > 0 ? ` &middot; ~${window.HULA.fmtDur(s.remaining_est_min * 60)}` : "";
    strip.innerHTML = `Queue: <b>${s.running || 0} running</b> &middot; <b>${s.queued || 0} queued</b>${s.failed ? ` &middot; <b style="color:#ff7b72;">${s.failed} failed</b>` : ""}${etaStr}`;
  }

  async function refreshLogDrawer() {
    if (openLogTaskId === null) return;
    const bodyEl = document.getElementById("log-drawer-body");
    try {
      const res = await fetch(`/api/queue/${openLogTaskId}/log?tail=400`);
      const data = await res.json();
      if (data.ok) {
        const atBottom = bodyEl.scrollTop + bodyEl.clientHeight >= bodyEl.scrollHeight - 40;
        bodyEl.textContent = data.output || "(no output yet)";
        if (atBottom) bodyEl.scrollTop = bodyEl.scrollHeight;
      } else {
        bodyEl.textContent = `Error loading log: ${data.error || "unknown"}`;
      }
    } catch (err) {
      bodyEl.textContent = `Error loading log: ${err.message}`;
    }
  }

  function openLogs(taskId, taskName) {
    openLogTaskId = taskId;
    document.getElementById("log-drawer-title").textContent = `#${taskId} ${taskName}`;
    document.getElementById("log-drawer-sub").textContent = " (tail 400 lines, auto-refreshing)";
    document.getElementById("log-drawer-body").textContent = "Loading...";
    document.getElementById("log-drawer").style.display = "flex";
    refreshLogDrawer();
  }

  function closeLogs() {
    openLogTaskId = null;
    document.getElementById("log-drawer").style.display = "none";
  }

  async function runAction(action, payload, confirmMsg = null) {
    if (confirmMsg && !window.confirm(confirmMsg)) return;
    try {
      await window.HULA.postQueueAction(action, payload);
      await poll();
    } catch (err) {
      window.alert(`Queue action failed: ${err.message}`);
    }
  }

  function render() {
    if (!latestQueue) return;
    const { escHtml, fmtDur } = window.HULA;
    const q = latestQueue;
    const unavail = document.getElementById("q-unavailable");
    const groupsEl = document.getElementById("q-groups");
    const tasksBox = document.getElementById("q-tasks-box");
    const summaryLine = document.getElementById("q-summary-line");

    if (!q.available) {
      unavail.style.display = "block";
      unavail.textContent = `pueued is not reachable on this host: ${q.error || "not running"}. Run scripts/setup_popos_queue.sh on popos to enable the queue.`;
      groupsEl.innerHTML = "";
      tasksBox.innerHTML = `<div class="sub">No queue tasks available.</div>`;
      summaryLine.textContent = "pueued offline";
      return;
    }

    unavail.style.display = "none";
    const s = q.summary;
    summaryLine.textContent =
      `${s.running} running · ${s.queued} queued · ${s.stashed || 0} stashed · ${s.done} done · ${s.failed} failed` +
      (s.remaining_est_min > 0 ? ` · Est. remaining: ~${fmtDur(s.remaining_est_min * 60)}` : "");

    const groupNames = Object.keys(q.groups || {}).sort((a, b) => (a === "gpu" ? -1 : b === "gpu" ? 1 : a.localeCompare(b)));
    groupsEl.innerHTML = groupNames.map(gname => {
      const g = q.groups[gname];
      const isPaused = String(g.status).toLowerCase() === "paused";
      const pill = isPaused
        ? `<span class="badge badge-stop">PAUSED</span>`
        : `<span class="badge badge-live">ACTIVE</span>`;
      const btn = isPaused
        ? `<button class="btn-good btn-sm" data-act="resume" data-group="${escHtml(gname)}">Resume</button>`
        : `<button class="btn-sm" data-act="pause" data-group="${escHtml(gname)}">Pause</button>`;
      return `<div class="q-group-card">
        <div>
          <b>${escHtml(gname)}</b> ${pill}
          <div class="sub">parallel slots: ${g.parallel_tasks}</div>
        </div>
        <div>${btn}</div>
      </div>`;
    }).join("");

    groupsEl.querySelectorAll("button[data-act]").forEach(btn => {
      btn.onclick = () => runAction(btn.dataset.act, { group: btn.dataset.group });
    });

    const grpFilter = document.getElementById("q-filter-group").value;
    const stFilter = document.getElementById("q-filter-state").value;
    const phase = document.getElementById("q-filter-phase").value;
    const filtered = (q.tasks || []).filter(t => {
      if (phase === "posttrain" && (!t.method || t.method === "Pretraining")) return false;
      if (phase === "pretrain" && t.method !== "Pretraining") return false;
      if (grpFilter !== "all" && t.group !== grpFilter) return false;
      if (stFilter === "active") return ["running", "queued", "stashed", "paused", "locked"].includes(t.state);
      if (stFilter === "failed") return ["failed", "failed_missing_artifact", "killed", "dependency_failed"].includes(t.state);
      if (stFilter === "done") return ["done", "skipped_exists"].includes(t.state);
      return true;
    });

    if (!filtered.length) {
      tasksBox.innerHTML = `<div class="sub" style="padding:8px 2px;">No tasks match current filter. Queue jobs from your Mac via <code>uv run hula-q submit ...</code> or <code>uv run hula-q add ...</code>.</div>`;
      return;
    }

    let html = `<table><tr>
      <th>ID</th><th class="left">Job</th><th>Group</th><th>State</th>
      <th class="left">Progress / Telemetry</th><th>Elapsed / Est</th><th>Actions</th>
    </tr>`;

    for (const t of filtered) {
      const rowCls = t.state === "running" ? "live-row" : "";
      const deps = (t.dependencies || []).map(d => `<span class="tag tag-dep">after #${d}</span>`).join(" ");
      const byTag = t.submitted_by === "agent"
        ? `<span class="badge badge-agent">agent</span>`
        : (t.submitted_by && t.submitted_by !== "unknown" ? `<span class="tag">${escHtml(t.submitted_by)}</span>` : "");
      const revTag = t.git_rev ? `<span class="tag">${escHtml(t.git_rev)}</span>` : "";

      let progHtml = `<span class="sub">${escHtml(t.description || "-")}</span>`;
      if (t.live_run && !["queued", "stashed"].includes(t.state)) {
        const lr = t.live_run;
        const pct = lr.total_steps ? Math.min(100, 100 * lr.last_step / lr.total_steps) : null;
        const info = [];
        if (pct != null) info.push(`Step ${lr.last_step.toLocaleString()} / ${lr.total_steps.toLocaleString()}`);
        else if (lr.last_step) info.push(`Step ${lr.last_step.toLocaleString()}`);
        if (lr.reward_mean != null) info.push(`Reward ${lr.reward_mean.toFixed(3)}`);
        else if (lr.last_val != null) info.push(`Val ${lr.last_val.toFixed(4)}`);
        else if (lr.last_loss != null) info.push(`Loss ${lr.last_loss.toFixed(4)}`);
        if (lr.pass_rate != null) info.push(`Pass ${(100 * lr.pass_rate).toFixed(1)}%`);
        if (lr.eta_sec != null && t.state === "running") info.push(`ETA ${fmtDur(lr.eta_sec)}`);
        progHtml = info.join(" · ") || progHtml;
        if (pct != null && t.state === "running") {
          progHtml += `<div class="prog-bar"><div class="prog-fill" style="width:${pct}%"></div></div>`;
        }
      } else if (t.artifact) {
        progHtml = `<div class="sub">artifact: <code>${escHtml(t.artifact)}</code></div>`;
      }

      const durStr = t.elapsed_s != null
        ? fmtDur(t.elapsed_s)
        : (t.est_min > 0 ? `~${fmtDur(t.est_min * 60)}` : "-");

      const btns = [];
      btns.push(`<button class="btn-sm" data-logs="${t.id}" data-name="${escHtml(t.name)}">Logs</button>`);
      if (t.run_id && (t.live_run || t.method || t.state === "done")) {
        btns.push(`<button class="btn-sm" data-open-run="${escHtml(t.run_id)}">Open Run</button>`);
      }
      if (t.state === "stashed") {
        btns.push(`<button class="btn-good btn-sm" data-enqueue="${t.id}">Start</button>`);
      }
      if (["running", "queued", "paused", "stashed"].includes(t.state)) {
        btns.push(`<button class="btn-danger btn-sm" data-cancel="${t.id}" data-state="${escHtml(t.state)}">Cancel</button>`);
      }
      if (["failed", "failed_missing_artifact", "killed", "done", "dependency_failed"].includes(t.state)) {
        btns.push(`<button class="btn-sm" data-restart="${t.id}">Restart</button>`);
      }

      html += `<tr class="${rowCls}">
        <td><b>#${t.id}</b></td>
        <td class="left">
          <div><b>${escHtml(t.name)}</b> ${t.method ? `<span class="tag">${escHtml(t.method)}</span>` : ""} ${byTag} ${revTag} ${deps}</div>
          <div class="q-cmd" title="${escHtml(t.command)}">${escHtml(t.command)}</div>
        </td>
        <td><span class="tag">${escHtml(t.group)}</span></td>
        <td>${stateBadge(t.state)}</td>
        <td class="left">${progHtml}</td>
        <td>${durStr}</td>
        <td><div class="q-actions">${btns.join("")}</div></td>
      </tr>`;
    }
    html += "</table>";
    tasksBox.innerHTML = html;

    tasksBox.querySelectorAll("button[data-logs]").forEach(b => {
      b.onclick = () => openLogs(Number(b.dataset.logs), b.dataset.name);
    });
    tasksBox.querySelectorAll("button[data-open-run]").forEach(b => {
      b.onclick = () => {
        if (window.HULA_RUNS) window.HULA_RUNS.focusRun(b.dataset.openRun);
        window.HULA.switchTab("runs");
      };
    });
    tasksBox.querySelectorAll("button[data-enqueue]").forEach(b => {
      b.onclick = () => runAction("resume", { id: Number(b.dataset.enqueue) });
    });
    tasksBox.querySelectorAll("button[data-cancel]").forEach(b => {
      const tid = Number(b.dataset.cancel);
      const st = b.dataset.state;
      b.onclick = () => runAction("cancel", { id: tid, state: st }, `Cancel task #${tid} (${st})?`);
    });
    tasksBox.querySelectorAll("button[data-restart]").forEach(b => {
      const tid = Number(b.dataset.restart);
      b.onclick = () => runAction("restart", { id: tid }, `Restart task #${tid} in-place?`);
    });
  }

  async function poll() {
    try {
      const res = await fetch("/api/queue");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      latestQueue = await res.json();
    } catch (err) {
      latestQueue = {available: false, error: err.message, tasks: []};
    }
    updateHeaderSummary(latestQueue);
    if (window.HULA.getActiveTab() === "queue") render();
    await window.HULA_RUNS.updateQueue(latestQueue.tasks);
    if (openLogTaskId !== null) refreshLogDrawer();
  }

  window.addEventListener("DOMContentLoaded", () => {
    document.getElementById("q-pause-all").onclick = () => runAction("pause", { group: "all" });
    document.getElementById("q-resume-all").onclick = () => runAction("resume", { group: "all" });
    document.getElementById("q-clean-done").onclick = () => runAction("clean", {}, "Remove finished tasks from pueue list?");
    document.getElementById("q-filter-group").onchange = render;
    document.getElementById("q-filter-phase").onchange = render;
    document.addEventListener("keydown", e => { if (e.key === "Escape") closeLogs(); });
    document.getElementById("q-filter-state").onchange = render;
    document.getElementById("log-close-btn").onclick = closeLogs;
    document.getElementById("log-refresh-btn").onclick = refreshLogDrawer;
    document.getElementById("log-copy-btn").onclick = () => {
      navigator.clipboard?.writeText(document.getElementById("log-drawer-body").textContent || "");
    };
  });

  return { poll, render, openLogs };
})();
