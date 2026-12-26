/* Shared state, tab router, host system strip, and formatting helpers for Project Hula Dashboard */

window.HULA = (() => {
  const PALETTE = [
    "#51d7be", "#b39aff", "#ffa36c", "#6eb0ff", "#f18ba9", "#e7c462",
    "#ff7b72", "#79c0ff", "#56d364", "#e3b341", "#d2a8ff", "#ffa657",
  ];

  let activeTab = window.location.pathname.startsWith("/queue") || window.location.hash === "#queue" ? "queue" : "runs";

  function fmtNum(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    const a = Math.abs(v);
    if (a >= 1e15) return (v / 1e15).toFixed(2) + " PF";
    if (a >= 1e12) return (v / 1e12).toFixed(2) + " T";
    if (a >= 1e9)  return (v / 1e9).toFixed(2) + " B";
    if (a >= 1e6)  return (v / 1e6).toFixed(1) + " M";
    if (a >= 1e3)  return (v / 1e3).toFixed(1) + " k";
    return Number.isInteger(v) ? v.toLocaleString() : Number(v).toFixed(a < 0.01 && a > 0 ? 5 : 4);
  }

  function fmtDur(sec) {
    if (sec === null || sec === undefined || sec < 0) return "-";
    const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    const h = Math.floor(m / 60);
    return h > 0 ? `${h}h ${m % 60}m` : `${m}m ${s}s`;
  }

  function fmtAge(sec) {
    if (sec === null || sec === undefined) return "-";
    if (sec < 60) return `${Math.round(sec)}s ago`;
    if (sec < 3600) return `${Math.round(sec / 60)}m ago`;
    if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
    return `${Math.floor(sec / 86400)}d ago`;
  }

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function postQueueAction(action, body = {}) {
    const res = await fetch(`/api/queue/${encodeURIComponent(action)}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Hula-Action": "1",
      },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || data.message || `Action ${action} failed`);
    }
    return data;
  }

  function switchTab(tab) {
    activeTab = tab === "queue" ? "queue" : "runs";
    document.getElementById("view-runs").hidden = activeTab !== "runs";
    document.title = "Project Hula — " + (activeTab === "runs" ? "Runs" : "Queue");
    document.getElementById("view-queue").style.display = activeTab === "queue" ? "flex" : "none";
    document.getElementById("tab-btn-runs").classList.toggle("active", activeTab === "runs");
    document.getElementById("tab-btn-queue").classList.toggle("active", activeTab === "queue");
    if (window.location.hash !== `#${activeTab}`) {
      history.replaceState(null, "", activeTab === "queue" ? "/#queue" : "/#runs");
    }
    if (activeTab === "runs" && window.HULA_RUNS) window.HULA_RUNS.renderAll();
    if (activeTab === "queue" && window.HULA_QUEUE) window.HULA_QUEUE.render();
  }

  async function pollSystem() {
    try {
      const r = await fetch("/api/system");
      if (!r.ok) return;
      const sys = await r.json();
      document.getElementById("host-name").textContent = sys.hostname;
      document.getElementById("host-label").textContent = sys.gpu?.util_pct != null
        ? `GPU ${sys.gpu.util_pct}%` + (sys.gpu.temp_c != null ? ` · ${sys.gpu.temp_c}°C` : "")
        : sys.hostname;
      const gpuEl = document.getElementById("sys-gpu");
      if (sys.gpu) {
        const g = sys.gpu;
        const vram = g.vram_used_mib != null && g.vram_total_mib != null
          ? `${(g.vram_used_mib / 1024).toFixed(1)}/${(g.vram_total_mib / 1024).toFixed(1)} GiB`
          : "-";
        gpuEl.innerHTML = `GPU: <b>${escHtml(g.name)}</b> &middot; VRAM <b>${vram}</b> &middot; Util <b>${g.util_pct ?? "-"}%</b> &middot; <b>${g.temp_c ?? "-"}&deg;C / ${g.power_w != null ? g.power_w.toFixed(0) : "-"}W</b>`;
      } else {
        gpuEl.innerHTML = `No NVIDIA GPU detected`;
      }

      const memEl = document.getElementById("sys-mem");
      if (sys.memory && sys.memory.total_gib != null) {
        memEl.innerHTML = `RAM: <b>${sys.memory.used_gib.toFixed(1)}/${sys.memory.total_gib.toFixed(0)} GiB</b> &middot; Load <b>${sys.load_avg[0]}</b>`;
      } else {
        memEl.innerHTML = `CPU Load: <b>${sys.load_avg[0]}</b> (${sys.cpu_count} cores)`;
      }

      const diskEl = document.getElementById("sys-disk");
      if (sys.disk) {
        diskEl.innerHTML = `Disk free: <b>${sys.disk.free_gb.toFixed(1)} GB</b> (${sys.disk.used_pct}% used)`;
      }
      const hostSpan = document.getElementById("q-host");
      if (hostSpan && sys.hostname) hostSpan.textContent = sys.hostname;
    } catch (_) { document.getElementById("host-label").textContent = "Host offline"; }
  }

  let refreshing = false;
  async function pollAll() {
    if (refreshing) return;
    refreshing = true;
    const btn = document.getElementById("refresh-btn");
    btn.disabled = true;
    try {
      await Promise.all([pollSystem(), window.HULA_QUEUE.poll(), window.HULA_RUNS.poll()]);
    } finally {
      refreshing = false;
      btn.disabled = false;
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    document.getElementById("tab-btn-runs").onclick = () => switchTab("runs");
    document.getElementById("tab-btn-queue").onclick = () => switchTab("queue");
    const system = document.getElementById("system");
    document.getElementById("sys-queue").onclick = () => {
      system.open = false;
      switchTab("queue");
    };
    document.addEventListener("click", e => { if (!system.contains(e.target)) system.open = false; });
    document.addEventListener("keydown", e => { if (e.key === "Escape") system.open = false; });
    document.getElementById("auto-refresh").onchange = e => { if (e.target.checked) pollAll(); };
    document.getElementById("refresh-btn").onclick = pollAll;

    switchTab(activeTab);
    pollAll();
    setInterval(() => {
      if (!document.hidden && document.getElementById("auto-refresh").checked) pollAll();
    }, 3000);
  });

  return {
    PALETTE,
    fmtNum,
    fmtDur,
    fmtAge,
    escHtml,
    postQueueAction,
    switchTab,
    getActiveTab: () => activeTab,
  };
})();
