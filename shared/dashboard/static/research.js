"use strict";
const el = id => document.getElementById(id);
const put = (id, text) => (el(id).textContent = text);
const state = new URLSearchParams(location.search);
const fmt = n => (n == null ? "—" : Number(n.toPrecision(4)).toString());
const pct = n => (n == null ? "—" : fmt(n * 100) + "%");
const make = (tag, text = "") => {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
};
function button(text, fn, pressed) {
  const node = make("button", text);
  node.onclick = fn;
  if (pressed !== undefined) node.setAttribute("aria-pressed", String(pressed));
  return node;
}
function options(id, items, value) {
  const select = el(id);
  select.replaceChildren(...items.map(([key, text]) => new Option(text, key)));
  if (value != null) select.value = value;
}
function textToken(t) {
  return t.piece || "‹" + t.token + "›";
}
function readable(t) {
  return textToken(t)
    .replaceAll("\n", "↵")
    .replaceAll(" ", "·");
}
let model,
  all = [],
  data,
  request,
  hover,
  layout,
  active = false;
const dictionary = () => model.dictionaries[state.get("sae")];
const nameOf = (id, d) =>
  "Top " + (d.k ?? "—") + " · " + d.width + " features · " + id.slice(0, 6);
const label = m =>
  m.arch +
  " · " +
  m.split +
  " · " +
  m.step +
  (m.ema ? " EMA" : "") +
  " · depth " +
  m.depth;
const resetUnit = {
  unit: null,
  find: null,
  other: null,
  otherSae: null,
  page: null,
  bin: null,
  rounds: null
};
const resetRow = {
  row: null,
  offset: null,
  bin: null,
  first: null,
  last: null
};
function sync() {
  history.replaceState(null, "", "/research?" + state);
}
function change(values) {
  for (const [k, v] of Object.entries(values)) {
    if (v == null || v === "") state.delete(k);
    else state.set(k, v);
  }
  sync();
  load();
}
function switchCapture(id) {
  for (const k of [...state.keys()]) state.delete(k);
  change({ capture: id });
}
function models() {
  const term = el("modelSearch").value.toLowerCase();
  el("models").replaceChildren(
    ...all
      .filter(m => (label(m) + " " + m.run).toLowerCase().includes(term))
      .map(m =>
        button(
          m.run +
            " · " +
            label(m) +
            " · " +
            m.count +
            " tokens · " +
            Object.keys(m.sites).length +
            " sites · " +
            Object.keys(m.dictionaries).length +
            " SAEs",
          () => {
            el("catalog").open = false;
            switchCapture(m.id);
          }
        )
      )
  );
}
function controls() {
  const sae = dictionary();
  const keys = Object.keys(model.dictionaries);
  const opts = keys.map(k => [k, nameOf(k, model.dictionaries[k])]);
  options("capture", all.map(m => [m.id, label(m)]), model.id);
  el("native").setAttribute("aria-pressed", String(!sae));
  el("features").setAttribute("aria-pressed", String(!!sae));
  el("features").disabled = !keys.length;
  el("features").title = keys.length
    ? "Explore sparse dictionary features"
    : "No indexed dictionary for this capture";
  put("siteTitle", sae ? "Dictionary" : "Capture site");
  options(
    "site",
    sae
      ? opts
      : Object.entries(model.sites).map(([k, n]) => [
          k,
          k.replaceAll(".", " / ") + " · " + n
        ]),
    sae ? state.get("sae") : state.get("site")
  );
  options("otherSae", opts, state.get("otherSae") || state.get("sae"));
  for (const id of ["q", "token", "find", "other", "sort"])
    el(id).value = state.get(id) || (id === "sort" ? "mean" : "");
  el("rounds").checked = state.has("rounds");
  el("compareBox").hidden = !sae;
  el("controls").hidden = false;
  put(
    "meta",
    model.run +
      "  ·  " +
      model.width +
      " dimensions  ·  " +
      new Date(model.created * 1000).toLocaleDateString() +
      "  ·  Browse captures"
  );
  models();
}
async function view(params, signal) {
  const res = await fetch("/api/research/view?" + params, { signal });
  const body = await res.json();
  if (!res.ok) throw Error(body.error);
  return body;
}
async function load() {
  request?.abort();
  const current = (request = new AbortController());
  try {
    model = all.find(m => m.id === state.get("capture"));
    if (!model)
      throw Error(
        "Capture unavailable. Reset filters to browse existing captures."
      );
    controls();
    active = false;
    const result = await view(state, current.signal);
    if (current !== request) return;
    data = result;
    options(
      "domain",
      [["", "All domains"], ...data.domains.map(s => [s, s])],
      state.get("domain")
    );
    put(
      "summary",
      data.count.toLocaleString() +
        " of " +
        model.count.toLocaleString() +
        " tokens · " +
        model.split
    );
    el("workspace").hidden = !data.count;
    el("status").hidden = !!data.count && !data.noUnits;
    if (!data.count) {
      put("status", "No tokens match. Change your prompt, domain or token ID.");
      return;
    }
    if (data.noUnits) {
      put(
        "status",
        "No units match. Clear the unit search or enter a different ID."
      );
      el("center").hidden = el("detail").hidden = el("contexts").hidden = true;
      el("ranking").replaceChildren();
      el("next").disabled = el("prev").disabled = true;
      put("page", "0 results");
      return;
    }
    el("center").hidden = el("detail").hidden = el("contexts").hidden = false;
    state.set("unit", data.unit);
    state.set("row", data.row);
    if (!dictionary()) state.set("site", data.site);
    sync();
    render();
    active = true;
  } catch (e) {
    if (e.name === "AbortError") return;
    el("workspace").hidden = true;
    el("status").hidden = false;
    put("status", e.message);
  }
}
function render() {
  const d = data,
    feature = !!dictionary(),
    type = feature
      ? "Feature"
      : d.site.includes("mlp_hidden")
        ? "Neuron"
        : "Channel";
  const selected = d.window.find(t => t.row === d.row);
  put("unitTitle", type + "s");
  put("unit", type + " #" + d.unit);
  el("find").placeholder = feature ? "Feature ID or label" : type + " ID";
  put("total", d.matches.toLocaleString());
  const max = Math.max(1e-12, ...d.ranked.map(r => Math.abs(r.score)));
  el("ranking").replaceChildren(
    ...d.ranked.map(r => {
      const b = button(
        "",
        () => change({ unit: r.unit, bin: null }),
        d.unit === r.unit
      );
      b.title = r.label || "Value at token  " + r.value;
      const track = make("i"),
        bar = make("em");
      bar.style.width = (100 * Math.abs(r.score)) / max + "%";
      track.append(bar);
      if (r.score < 0) b.className = "neg";
      b.append(make("span", "#" + r.unit), track, make("b", fmt(r.score)));
      return b;
    })
  );
  el("prev").disabled = d.page === 0;
  el("next").disabled = (d.page + 1) * 16 >= d.matches;
  put("page", d.page + 1 + " / " + Math.ceil(d.matches / 16));
  options(
    "sample",
    d.samples.map(t => [t.row, t.name]),
    d.samples.find(s => s.name === d.sample).row
  );
  el("back").disabled = d.previous == null;
  el("forward").disabled = d.following == null;
  el("clearRange").hidden = !state.has("first");
  put(
    "range",
    d.offset + 1 + "–" + (d.offset + d.window.length) + " of " + d.length
  );
  el("roundToggle").hidden = d.rounds < 2;
  put("value", fmt(d.value));
  el("value").title = d.value;
  put(
    "position",
    readable(selected) +
      " · ID " +
      selected.token +
      " · position " +
      selected.pos
  );
  put(
    "contextNote",
    state.has("bin")
      ? "Examples filtered to selected bin"
      : "One context per prompt in each group"
  );
  put("low", feature ? "0" : "−" + fmt(scale()));
  put("high", fmt(scale()));
  el("legend").classList.toggle("single", feature);
  el("sequence").replaceChildren(
    ...d.window.map((t, j) => {
      const node = button(
        textToken(t)
          .replaceAll("\n", "↵")
          .replaceAll("\t", "⇥"),
        e =>
          change(
            e.shiftKey
              ? {
                  first: Math.min(t.row, d.row),
                  last: Math.max(t.row, d.row),
                  bin: null,
                  page: null
                }
              : { row: t.row }
          ),
        t.row === d.row
      );
      node.disabled = !t.match;
      node.title =
        "Position " + t.pos + " · ID " + t.token + " · " + selectedSeries()[j];
      node.style.background = color(selectedSeries()[j], 0.48);
      return node;
    })
  );
  hover = [
    d.window.indexOf(selected),
    Math.max(0, d.headings.indexOf(state.has("rounds") ? d.site : "#" + d.unit))
  ];
  draw();
  describe();
  distribution();
  annotations();
  examples();
}
function selectedSeries() {
  return data.cells[
    Math.max(
      0,
      data.headings.indexOf(state.has("rounds") ? data.site : "#" + data.unit)
    )
  ];
}
function series() {
  return data.comparison
    ? [selectedSeries(), data.comparison.values, ...data.cells.slice(1)]
    : data.cells;
}
function names() {
  return data.comparison
    ? [
        "A " + data.unit,
        "B " + data.comparison.other,
        ...data.headings.slice(1)
      ]
    : data.headings.map(
        s =>
          s.startsWith("#")
            ? s
            : s
                .split(".")
                .slice(1, -1)
                .join(" ")
      );
}
function scale() {
  return Math.max(
    1e-12,
    ...series()
      .flat()
      .map(Math.abs)
  );
}
function color(v, strength = 1, limit = scale()) {
  const a = Math.pow(Math.min(1, Math.abs(v) / limit), 0.62) * strength;
  const end = v < 0 ? [247, 169, 118] : [85, 226, 196];
  return (
    "rgb(" +
    [31, 43, 57]
      .map((base, i) => Math.round(base + (end[i] - base) * a))
      .join(",") +
    ")"
  );
}
function draw() {
  if (!data?.window || el("workspace").hidden) return;
  const canvas = el("map"),
    ctx = canvas.getContext("2d"),
    w = canvas.clientWidth;
  if (!w) return;
  const left = 51,
    top = 63,
    dy = 22,
    rows = series(),
    h = top + dy * rows.length + 26;
  const dx = (w - left) / data.window.length;
  layout = { dx, dy, left, top };
  const dpi = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpi);
  canvas.height = Math.round(h * dpi);
  canvas.style.height = h + "px";
  ctx.scale(dpi, dpi);
  ctx.fillStyle = "#121821";
  ctx.fillRect(0, 0, w, h);
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "right";
  const limit = scale(),
    labels = names();
  data.window.forEach((t, i) => {
    const x = left + dx * i;
    if (dx > 11 || i % 2 === 0) {
      ctx.save();
      ctx.translate(x + dx / 2 + 3, top - 6);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "left";
      ctx.fillStyle = t.row === data.row ? "#fff" : "#a8b8cc";
      ctx.fillText(readable(t).slice(0, 9), 0, 0);
      ctx.restore();
    }
    if (i % 4 === 0) {
      ctx.fillStyle = "#98a6ba";
      ctx.fillText(t.pos, x + dx * 0.8, h - 8);
    }
  });
  rows.forEach((values, j) => {
    const y = top + dy * j;
    ctx.fillStyle = j === hover[1] ? "#fff" : "#b8c6d8";
    ctx.fillText(labels[j], left - 7, y + 15);
    values.forEach((v, i) => {
      const x = left + dx * i;
      ctx.fillStyle = color(v, 1, limit);
      ctx.globalAlpha = data.window[i].match ? 1 : 0.3;
      ctx.fillRect(x, y, Math.max(1, dx - 1.6), dy - 2);
      ctx.globalAlpha = 1;
      if (i === hover[0] && j === hover[1]) {
        ctx.strokeStyle = "white";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x + 0.6, y + 0.6, dx - 2.8, dy - 3.2);
      }
    });
  });
}
function describe() {
  const [i, j] = hover,
    t = data.window[i];
  put(
    "readout",
    names()[j] +
      "  ·  " +
      readable(t) +
      "  ·  position " +
      t.pos +
      "  ·  " +
      series()[j][i] +
      (t.match ? "" : "  ·  filtered out")
  );
}
function move(i, j) {
  if (i >= 0 && i < data.window.length && j >= 0 && j < series().length) {
    hover = [i, j];
    draw();
    describe();
  }
}
function pick() {
  const [i, j] = hover,
    t = data.window[i];
  if (!t.match) return;
  const changes = { row: t.row, bin: null };
  if (state.has("rounds")) changes.site = data.headings[j];
  else if (!data.comparison || j !== 1)
    changes.unit = Number(names()[j].replace(/\D/g, ""));
  change(changes);
}
function point(e) {
  const { left, top, dx, dy } = layout;
  return [
    Math.floor((e.offsetX - left) / dx),
    Math.floor((e.offsetY - top) / dy)
  ];
}
el("map").onmousemove = e => move(...point(e));
el("map").onclick = e => {
  const [x, y] = point(e);
  if (x >= 0 && y >= 0 && x < data.window.length && y < series().length) {
    move(x, y);
    pick();
  }
};
el("map").onkeydown = e => {
  const [x, y] = hover;
  const moves = {
    ArrowLeft: [x - 1, y],
    ArrowRight: [x + 1, y],
    ArrowUp: [x, y - 1],
    ArrowDown: [x, y + 1]
  };
  if (moves[e.key]) {
    e.preventDefault();
    move(...moves[e.key]);
  }
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    pick();
  }
};
new ResizeObserver(draw).observe(el("center"));
function distribution() {
  const d = data,
    top = Math.max(...d.hist),
    idx = state.get("bin");
  const desc = i =>
    fmt(d.edges[i]) +
    " to " +
    fmt(d.edges[i + 1]) +
    " · " +
    d.counts[i] +
    " selected / " +
    d.hist[i] +
    " total";
  const hint = () =>
    put(
      "binText",
      idx === null
        ? "Teal shows matching tokens. Select a bin to filter examples."
        : desc(Number(idx))
    );
  el("histogram").replaceChildren(
    ...d.hist.map((n, i) => {
      const b = button(
        "",
        () => change({ bin: String(i) === idx ? null : i }),
        String(i) === idx
      );
      b.title = desc(i);
      b.setAttribute("aria-label", desc(i));
      b.onfocus = b.onmouseenter = () => put("binText", desc(i));
      b.onblur = b.onmouseleave = hint;
      for (const [tag, count] of [["i", n], ["b", d.counts[i]]]) {
        const bar = make(tag);
        bar.style.height = count
          ? "max(2px," + (100 * count) / top + "%)"
          : "0";
        b.append(bar);
      }
      return b;
    })
  );
  hint();
  el("unbrush").hidden = idx === null;
  el("axis").replaceChildren(
    ...[0, 12, 24].map(i => make("span", fmt(d.edges[i])))
  );
  el("metrics").replaceChildren(
    ...[
      ["Mean", fmt(d.mean)],
      ["Std. deviation", fmt(d.std)],
      ["Median", fmt(d.quantiles[1])],
      ["95th percentile", fmt(d.quantiles[2])],
      ["Nonzero", pct(1 - d.zero / d.count)],
      ["Zero count", d.zero]
    ].map(([name, n]) => {
      const span = make("span", name);
      span.append(make("b", n));
      return span;
    })
  );
}
function annotations() {
  const d = data,
    l = d.label,
    dict = dictionary(),
    stats = dict?.metrics,
    c = d.comparison;
  el("explanation").hidden = !dict;
  put(
    "explanation",
    l
      ? "Hypothesis · " + l.label + " · " + l.status
      : "No supported token hypothesis for this feature."
  );
  if (l?.test) {
    const t = l.test;
    el("explanation").append(
      make(
        "p",
        "Held-out precision " +
          pct(t.precision) +
          " · recall " +
          pct(t.recall) +
          " · baseline " +
          pct(t.baseline) +
          " · " +
          t.predicted +
          " predictions"
      )
    );
  }
  if (l?.author)
    el("explanation").append(make("p", l.author + " · " + l.version));
  if (
    l?.evidence?.length &&
    all.some(
      m => m.id === dict.discovery && m.dictionaries[state.get("sae")]
    ) &&
    !l.author
  )
    el("explanation").append(
      button("View discovery evidence", () =>
        change({
          ...resetRow,
          capture: dict.discovery,
          domain: null,
          q: null,
          token: null,
          bin: null,
          row: l.evidence[0]
        })
      )
    );
  put(
    "quality",
    stats?.loss
      ? "Validation · " +
        pct(stats.explained) +
        " variance explained · " +
        stats.inactive +
        " of " +
        dict.width +
        " inactive. Next-token loss " +
        fmt(stats.loss.original) +
        " → " +
        fmt(stats.loss.reconstructed) +
        "."
      : ""
  );
  el("clear").hidden = !c;
  put(
    "comparison",
    c
      ? "A #" +
        d.unit +
        " and B #" +
        c.other +
        " · " +
        (c.label?.label || "unlabeled") +
        "\nCorrelation " +
        fmt(c.correlation) +
        " · firing overlap " +
        pct(c.overlap) +
        " · decoder cosine " +
        fmt(c.cosine) +
        " · " +
        c.shared +
        " shared tokens"
      : ""
  );
}
function examples() {
  el("examples").replaceChildren(
    ...Object.entries(data.examples).map(([name, items]) => {
      const group = make("div");
      group.append(make("h3", name));
      if (!items.length) group.append(make("span", "No matches"));
      for (const t of items) {
        const b = button("", () => change({ row: t.row }));
        b.append(
          make(
            "b",
            fmt(t.value) + (t.second == null ? "" : " / " + fmt(t.second))
          ),
          document.createTextNode(t.left),
          make("mark", t.piece || "·"),
          document.createTextNode(t.right)
        );
        b.title = t.sample + " · " + t.left + t.piece + t.right;
        group.append(b);
      }
      return group;
    })
  );
}
el("capture").onchange = e => switchCapture(e.target.value);
el("modelSearch").oninput = models;
el("native").onclick = () => change({ ...resetUnit, sae: null, site: null });
el("features").onclick = () =>
  change({ ...resetUnit, sae: Object.keys(model.dictionaries)[0], site: null });
el("site").onchange = e =>
  change({ ...resetUnit, [dictionary() ? "sae" : "site"]: e.target.value });
el("domain").onchange = e =>
  change({ ...resetRow, page: null, domain: e.target.value });
el("sample").onchange = e => change({ row: e.target.value, bin: null });
el("rounds").onchange = e => change({ rounds: e.target.checked ? 1 : null });
el("sort").onchange = e => change({ page: null, sort: e.target.value });
for (const id of ["q", "find", "token"]) {
  let timer;
  el(id).oninput = e => {
    clearTimeout(timer);
    timer = setTimeout(
      () =>
        change({
          ...(id === "find" ? { unit: null, bin: null } : resetRow),
          page: null,
          [id]: e.target.value
        }),
      180
    );
  };
}
el("prev").onclick = () => change({ page: data.page - 1 });
el("next").onclick = () => change({ page: data.page + 1 });
el("back").onclick = () => change({ row: data.previous });
el("forward").onclick = () => change({ row: data.following });
el("clearRange").onclick = () => change({ first: null, last: null });
el("unbrush").onclick = () => change({ bin: null });
el("clear").onclick = () => change({ other: null, otherSae: null });
el("compareForm").onsubmit = e => {
  e.preventDefault();
  const k = el("otherSae").value;
  if (Number(el("other").value) >= model.dictionaries[k].width) {
    put("comparison", "Use a feature ID below " + model.dictionaries[k].width);
    return;
  }
  change({ other: el("other").value, otherSae: k });
};
el("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    put("copy", "Copied");
    setTimeout(() => put("copy", "Copy link"), 1500);
  } catch {
    window.prompt("Copy this link", location.href);
  }
};
function download(url, extension) {
  const a = make("a");
  a.href = url;
  a.download =
    "hula-" +
    model.id +
    "-" +
    (state.get("sae") || data.site) +
    "-" +
    data.unit +
    "." +
    extension;
  a.click();
}
el("png").onclick = () => download(el("map").toDataURL(), "png");
el("csv").onclick = async () => {
  if (!active) return;
  const p = new URLSearchParams(state);
  p.set("export", "1");
  const result = await view(p);
  const lines = [
    "capture,site,dictionary,token_row,unit,mean_abs,peak,std,nonzero_rate,value",
    ...result.table.map(row =>
      [model.id, data.site, state.get("sae"), data.row, ...row].join(",")
    )
  ];
  const url = URL.createObjectURL(
    new Blob([lines.join("\n")], { type: "text/csv" })
  );
  download(url, "csv");
  setTimeout(() => URL.revokeObjectURL(url), 5000);
};
async function start() {
  const response = await fetch("/api/research");
  const body = await response.json();
  all = body.captures;
  if (!all.length) {
    put(
      "status",
      "No usable captures yet. Run python -m shared.inspection.research.capture --help to create one. " +
        (body.errors ? "Some manifests could not be read." : "")
    );
    return;
  }
  if (!state.has("capture")) state.set("capture", all[0].id);
  await load();
}
start().catch(e => put("status", e.message));
