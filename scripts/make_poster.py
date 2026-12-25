"""Editorial-grade training poster generator for Project Hula models.

Generates a 4-panel high-DPI PNG + SVG summary poster (Swiss scientific / frontier-lab
style) directly from Project Hula `metrics.jsonl` + `config.json` directories:
  1. Top: Scaling frontier (`val_loss` or Bits-Per-Byte vs. relative pretraining FLOPs)
  2. Middle: 2.5D Joy-Division loss terrain + floating translucent train-loss cloud
  3. Bottom-left: Raw gradient norm cloud (`L2 BEFORE CLIPPING`)
  4. Bottom-right: Compute-at-matched-loss horizontal lollipop chart

Example:
    python scripts/make_poster.py \
        --hero runs/trapdoor24/trapdoor24_1B \
        --compare runs/shrew16/shrew16_1B runs/probeloop50/stage1_warmstart \
                  runs/stage1_base runs/stage2a_loop30 runs/stage2b_ctrl_flop \
        --metric val_loss_code \
        --out posters/trapdoor24_code.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure matplotlib has a writable config/cache directory in sandboxed or CI environments
if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path("/tmp/hula_mpl_cache")
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import NullFormatter

# ---------------------------------------------------------------------------
# Palette & Typography
# ---------------------------------------------------------------------------
BG_COLOR = "#FFFFFF"
INK_DARK = "#111827"
INK_MED = "#3F3F46"
INK_MUTED = "#71717A"
HAIRLINE = "#E4E4E7"
GRID_COLOR = "#D4D4D8"
COBALT = "#1D4ED8"
COBALT_BRIGHT = "#2563EB"
COBALT_LIGHT = "#93C5FD"
COBALT_WASH = "#DBEAFE"

# Empirically measured UTF-8 bytes per token on popos validation sets (250 docs each)
_DEFAULT_BYTES_PER_TOK: dict[tuple[int, str], float] = {
    (8192, "val_loss_prose"): 3.7295,
    (8192, "val_loss_code"): 2.4895,
    (8192, "val_loss"): 3.15,
    (16384, "val_loss_prose"): 4.1239,
    (16384, "val_loss_code"): 2.6634,
    (16384, "val_loss"): 3.45,
}

_NICE_LABELS: dict[str, str] = {
    "trapdoor24_1B": "Trapdoor-24M",
    "shrew16_1B": "Shrew-16M",
    "gecko50_1B": "Gecko-50M",
    "ctrl_nonlooped_1303M": "Gecko Ctrl (1-pass)",
    "stage1_warmstart": "ProbeLoop-50M S1",
    "stage2a_probeloop50": "ProbeLoop-50M 2A",
    "stage2b_ctrl_recurrence": "ProbeLoop-50M 2B",
    "stage1_base": "Loop30 S1 Base",
    "stage2a_loop30": "Loop30 S2A (2-pass)",
    "stage2b_ctrl_flop": "Loop30 S2B Ctrl",
}

_METRIC_TITLES: dict[str, str] = {
    "val_loss": "Combined Validation Loss",
    "val_loss_prose": "FineWeb-Edu Prose",
    "val_loss_code": "Algebraic-Stack Code",
    "val_loss_lua": "Lua 5.4 Corpus",
    "val_loss_lua_oss": "Lua 5.4 OSS",
    "val_loss_synth": "Algorithmic Synth",
    "val_loss_science": "Science (arXiv + Math)",
}


def _pick_font(candidates: tuple[str, ...], fallback: str) -> str:
    avail = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in avail:
            return name
    return fallback


SANS_FONT = _pick_font(("Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"), "DejaVu Sans")
MONO_FONT = _pick_font(
    ("JetBrains Mono", "IBM Plex Mono", "Menlo", "SF Mono", "DejaVu Sans Mono"),
    "DejaVu Sans Mono",
)


@dataclass
class RunData:
    name: str
    run_dir: Path
    arch: str
    params: int
    active_params: int | None
    vocab_size: int
    is_continued: bool
    parent_flops: float
    steps: np.ndarray
    tokens: np.ndarray
    flops: np.ndarray
    train_loss: np.ndarray
    train_loss_ema: np.ndarray
    grad_norm: np.ndarray
    val_tokens: np.ndarray
    val_flops: np.ndarray
    val_losses: dict[str, np.ndarray]
    config: dict[str, Any]

    @property
    def final_tokens(self) -> float:
        return float(self.tokens[-1]) if len(self.tokens) else 0.0

    @property
    def total_flops(self) -> float:
        own = float(self.flops[-1]) if len(self.flops) else 0.0
        return self.parent_flops + own

    def metric_series(self, metric: str, unit: str = "nats") -> tuple[np.ndarray, np.ndarray]:
        """Return `(total_flops_array, metric_values)` for `metric` in `nats` or `bpb`."""
        vals = self.val_losses.get(metric)
        if vals is None or len(vals) == 0:
            return np.array([]), np.array([])
        fl = self.parent_flops + self.val_flops
        mask = np.isfinite(vals) & (fl > 0)
        fl = fl[mask]
        vals = vals[mask]
        if unit == "bpb":
            bpt = _DEFAULT_BYTES_PER_TOK.get((self.vocab_size, metric), 3.10)
            vals = vals / (math.log(2.0) * bpt)
        return fl, vals

    def final_metric(self, metric: str, unit: str = "nats") -> float | None:
        _, vals = self.metric_series(metric, unit=unit)
        return float(vals[-1]) if len(vals) else None


def _fmt_count(n: float, suffix_1: str = "") -> str:
    if n >= 1e12:
        return f"{n / 1e12:.1f}T{suffix_1}"
    if n >= 1e9:
        v = n / 1e9
        return f"{v:.1f}B{suffix_1}" if v < 100 else f"{v:.0f}B{suffix_1}"
    if n >= 1e6:
        v = n / 1e6
        return f"{v:.1f}M{suffix_1}" if v < 100 else f"{v:.0f}M{suffix_1}"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K{suffix_1}"
    return f"{n:.0f}{suffix_1}"


def _infer_active_params(arch: str, params: int, mcfg: dict[str, Any]) -> int | None:
    if arch == "trapdoor24":
        return 1_790_000  # Burrow loop active params
    if arch == "shrew16":
        return 3_400_000  # Shared + top-2 active params per loop
    _ = (params, mcfg)
    return None


def _resolve_parent_flops(cfg: dict[str, Any], repo_root: Path) -> tuple[bool, float]:
    tcfg = cfg.get("train_config", cfg.get("train", {}))
    init_from = cfg.get("init_from") or (tcfg.get("init_from") if isinstance(tcfg, dict) else None)
    if not init_from:
        return False, 0.0
    p = Path(init_from)
    parent_dir = p.parent if p.is_absolute() else (repo_root / p).parent
    parent_metrics = parent_dir / "metrics.jsonl"
    if not parent_metrics.exists():
        return True, 0.0
    last_flops = 0.0
    for line in parent_metrics.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "cumulative_flops" in r:
            last_flops = float(r["cumulative_flops"])
    return True, last_flops


def load_run(run_dir: Path, label: str | None = None, repo_root: Path | None = None) -> RunData:
    """Load `metrics.jsonl` and `config.json` from a Project Hula run directory."""
    run_dir = run_dir.expanduser().resolve()
    metrics_path = run_dir / "metrics.jsonl"
    config_path = run_dir / "config.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.jsonl in {run_dir}")

    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    mcfg = cfg.get("model_config", cfg.get("model", {}))
    arch = str(cfg.get("arch") or mcfg.get("arch") or run_dir.parent.name)
    params = int(cfg.get("params") or cfg.get("param_count") or 0)
    vocab_size = int(mcfg.get("vocab_size") or 8192)
    root = repo_root or Path(__file__).resolve().parents[1]
    is_cont, parent_flops = _resolve_parent_flops(cfg, root)

    steps, tokens, flops, tloss, tema, gnorm = [], [], [], [], [], []
    val_tokens, val_flops = [], []
    val_dict: dict[str, list[float]] = {}
    val_rows: list[dict[str, Any]] = []

    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "train_loss" in r and "tokens_seen" in r:
            steps.append(int(r.get("step", len(steps))))
            tokens.append(float(r["tokens_seen"]))
            flops.append(float(r.get("cumulative_flops", 0.0)))
            tl = float(r["train_loss"])
            tloss.append(tl)
            tema.append(float(r.get("train_loss_ema", tl)))
            gnorm.append(float(r.get("grad_norm", np.nan)))
        if "val_loss" in r:
            val_rows.append(r)

    # Collect union of val_loss* keys
    all_vkeys = sorted({k for r in val_rows for k in r if k.startswith("val_loss")})
    for k in all_vkeys:
        val_dict[k] = []
    for r in val_rows:
        val_tokens.append(float(r.get("tokens_seen", 0.0)))
        val_flops.append(float(r.get("cumulative_flops", 0.0)))
        for k in all_vkeys:
            v = r.get(k)
            val_dict[k].append(float(v) if v is not None else float("nan"))

    nice = label or _NICE_LABELS.get(run_dir.name, run_dir.name.replace("_", " "))
    return RunData(
        name=nice,
        run_dir=run_dir,
        arch=arch,
        params=params,
        active_params=_infer_active_params(arch, params, mcfg),
        vocab_size=vocab_size,
        is_continued=is_cont,
        parent_flops=parent_flops,
        steps=np.asarray(steps, dtype=np.float64),
        tokens=np.asarray(tokens, dtype=np.float64),
        flops=np.asarray(flops, dtype=np.float64),
        train_loss=np.asarray(tloss, dtype=np.float64),
        train_loss_ema=np.asarray(tema, dtype=np.float64),
        grad_norm=np.asarray(gnorm, dtype=np.float64),
        val_tokens=np.asarray(val_tokens, dtype=np.float64),
        val_flops=np.asarray(val_flops, dtype=np.float64),
        val_losses={k: np.asarray(v, dtype=np.float64) for k, v in val_dict.items()},
        config=cfg,
    )


def compute_matched_loss_ratio(hero: RunData, other: RunData, metric: str, unit: str) -> float | None:
    """Compute `other.total_flops / flops_hero_needed_to_match(other.final_metric)`.

    Values > 1.0x mean `hero` reached `other`'s final validation loss using that many times
    FEWER pretraining FLOPs. Returns None if `other` beat `hero`'s best loss or data is missing.
    """
    other_final = other.final_metric(metric, unit=unit)
    h_flops, h_vals = hero.metric_series(metric, unit=unit)
    if other_final is None or len(h_flops) < 2 or other.total_flops <= 0:
        return None
    # Keep monotonic running minimum along hero's curve for clean first-crossing interpolation
    running_min = np.minimum.accumulate(h_vals)
    if other_final < running_min[-1]:
        return None  # Other beat hero's final loss
    if other_final >= running_min[0]:
        hero_match_flops = float(h_flops[0])
    else:
        # running_min is non-increasing; reverse for np.interp
        rev_y = running_min[::-1]
        rev_x = np.log10(np.maximum(h_flops[::-1], 1.0))
        log_match = float(np.interp(other_final, rev_y, rev_x))
        hero_match_flops = 10.0**log_match
    if hero_match_flops <= 0:
        return None
    return other.total_flops / hero_match_flops


def _place_labels_non_overlapping(
    ax: plt.Axes,
    points: list[tuple[float, float, str, str]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    reserved_boxes: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Greedy label placer in normalized axes coordinates so baseline names never collide."""
    log_x0, log_x1 = math.log10(xlim[0]), math.log10(xlim[1])
    y0, y1 = ylim
    occupied: list[tuple[float, float, float, float]] = list(reserved_boxes or [])
    # Reserve small boxes around every plotted data dot so labels don't cover dots
    for x_val, y_val, _, _ in points:
        nx = (math.log10(x_val) - log_x0) / max(1e-9, log_x1 - log_x0)
        ny = (y_val - y0) / max(1e-9, y1 - y0)
        occupied.append((nx - 0.012, ny - 0.022, nx + 0.012, ny + 0.022))

    # Candidate offsets in (dx_frac, dy_frac, ha, va)
    candidates = [
        (0.016, 0.0, "left", "center"),
        (-0.016, 0.0, "right", "center"),
        (0.0, 0.044, "center", "bottom"),
        (0.0, -0.050, "center", "top"),
        (0.016, 0.038, "left", "bottom"),
        (-0.016, 0.038, "right", "bottom"),
        (0.016, -0.044, "left", "top"),
        (-0.016, -0.044, "right", "top"),
        (0.0, 0.088, "center", "bottom"),
        (0.0, -0.092, "center", "top"),
        (0.024, 0.072, "left", "bottom"),
        (-0.024, -0.076, "right", "top"),
    ]

    # Sort top-to-bottom, right-to-left for clean greedy placement
    for x_val, y_val, text, color in sorted(points, key=lambda t: (-t[1], -t[0])):
        nx = (math.log10(x_val) - log_x0) / max(1e-9, log_x1 - log_x0)
        ny = (y_val - y0) / max(1e-9, y1 - y0)
        w = max(0.085, len(text) * 0.0108)
        h = 0.056

        best_choice = candidates[0]
        best_penalty = float("inf")
        for dx, dy, ha, va in candidates:
            cx, cy = nx + dx, ny + dy
            bx0 = cx if ha == "left" else (cx - w if ha == "right" else cx - w / 2)
            bx1 = bx0 + w
            by0 = cy if va == "bottom" else (cy - h if va == "top" else cy - h / 2)
            by1 = by0 + h

            pen = 0.0
            if bx0 < 0.01 or bx1 > 0.99 or by0 < 0.03 or by1 > 0.96:
                pen += 60.0
            for ox0, oy0, ox1, oy1 in occupied:
                ix = max(0.0, min(bx1, ox1) - max(bx0, ox0))
                iy = max(0.0, min(by1, oy1) - max(by0, oy0))
                if ix > 0 and iy > 0:
                    pen += 140.0 * ix * iy + 8.0
            pen += abs(dy) * 1.8
            if pen < best_penalty:
                best_penalty = pen
                best_choice = (dx, dy, ha, va)

        dx, dy, ha, va = best_choice
        cx, cy = nx + dx, ny + dy
        bx0 = cx if ha == "left" else (cx - w if ha == "right" else cx - w / 2)
        by0 = cy if va == "bottom" else (cy - h if va == "top" else cy - h / 2)
        occupied.append((bx0, by0, bx0 + w, by0 + h))

        px = 10.0 ** (log_x0 + cx * (log_x1 - log_x0))
        py = y0 + cy * (y1 - y0)
        ax.text(
            px,
            py,
            text,
            ha=ha,
            va=va,
            fontsize=8.4,
            fontfamily=SANS_FONT,
            color=color,
            zorder=7,
        )


def _draw_scaling_panel(
    ax: plt.Axes,
    hero: RunData,
    baselines: list[RunData],
    *,
    metric: str,
    unit: str,
    subtitle: str | None = None,
) -> None:
    ax.set_facecolor(BG_COLOR)
    hero_total = max(hero.total_flops, 1.0)
    h_fl, h_vals = hero.metric_series(metric, unit=unit)
    if len(h_fl) == 0:
        raise ValueError(f"Hero run '{hero.name}' has no values for metric '{metric}'")

    h_rel = h_fl / hero_total
    # Trim very early step-0 random init spike so hero curve starts cleanly flush at left edge (~0.1x)
    keep = h_rel >= 0.095
    if keep.sum() < 4:
        keep = np.arange(len(h_rel)) >= min(2, len(h_rel) - 1)
    h_rel_plot = h_rel[keep]
    h_vals_plot = h_vals[keep]

    # Collect baseline points
    base_pts: list[tuple[float, float, str, bool]] = []
    for b in baselines:
        bv = b.final_metric(metric, unit=unit)
        if bv is None or b.total_flops <= 0:
            continue
        base_pts.append((b.total_flops / hero_total, bv, b.name, b.is_continued))

    all_x = list(h_rel_plot) + [p[0] for p in base_pts]
    all_y = list(h_vals_plot) + [p[1] for p in base_pts]
    xmin = min(0.10, float(h_rel_plot[0]))
    xmax = max(2.8, max(all_x) * 1.48)
    # Snap xmax cleanly on log grid (3x, 5x, 10x, 30x, 100x)
    for snap in (3.0, 5.0, 10.0, 30.0, 100.0):
        if xmax <= snap:
            xmax = snap
            break

    y_min_raw, y_max_raw = min(all_y), max(all_y)
    y_span = max(0.05, y_max_raw - y_min_raw)
    ymin = y_min_raw - y_span * 0.14
    ymax = y_max_raw + y_span * 0.14

    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Subtle horizontal gridlines
    ax.yaxis.grid(True, linestyle=(0, (1, 3)), color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.xaxis.grid(False)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.spines["bottom"].set_linewidth(0.9)

    # Signature vertical hairline hatching under the hero curve
    hatch_x = np.geomspace(h_rel_plot[0], h_rel_plot[-1], 76)
    hatch_y = np.interp(np.log10(hatch_x), np.log10(h_rel_plot), h_vals_plot)
    ax.vlines(hatch_x, ymin, hatch_y, color=COBALT_LIGHT, linewidth=0.65, alpha=0.45, zorder=2)

    # Hero scaling trajectory line
    ax.plot(h_rel_plot, h_vals_plot, color=COBALT, linewidth=2.3, solid_capstyle="round", zorder=4)

    # Hero bullseye marker at final (1x, y_final) + dashed cobalt guide lines
    hx_end, hy_end = float(h_rel_plot[-1]), float(h_vals_plot[-1])
    ax.plot([xmin, hx_end], [hy_end, hy_end], linestyle=(0, (2, 2)), color=COBALT, linewidth=0.85, alpha=0.75, zorder=3)
    ax.plot([hx_end, hx_end], [ymin, hy_end], linestyle=(0, (2, 2)), color=COBALT, linewidth=0.85, alpha=0.75, zorder=3)
    ax.scatter([hx_end], [hy_end], s=145, facecolors=BG_COLOR, edgecolors=COBALT, linewidths=1.35, zorder=6)
    ax.scatter([hx_end], [hy_end], s=34, facecolors=COBALT, edgecolors="none", zorder=7)

    # Hero callout directly under/left of bullseye
    ax.text(
        hx_end * 0.92,
        hy_end - y_span * 0.085,
        hero.name.upper(),
        ha="right",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        fontfamily=SANS_FONT,
        color=COBALT,
        zorder=8,
    )

    # Highlight hero's exact final value on the y-axis in cobalt mono
    ax.text(
        xmin * 0.95,
        hy_end,
        f"{hy_end:.4f}",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        fontfamily=MONO_FONT,
        color=COBALT,
        clip_on=False,
        zorder=8,
    )

    # Reserve hero bullseye + hero label region so baseline labels never overlap them
    lx0, lx1 = math.log10(xmin), math.log10(xmax)
    hnx = (math.log10(hx_end) - lx0) / max(1e-9, lx1 - lx0)
    hny = (hy_end - ymin) / max(1e-9, ymax - ymin)
    reserved = [
        (hnx - 0.035, hny - 0.055, hnx + 0.035, hny + 0.055),
        (hnx - 0.18, hny - 0.145, hnx - 0.005, hny - 0.045),
    ]

    # Baseline scatter points + non-overlapping labels
    label_pts: list[tuple[float, float, str, str]] = []
    for rx, ry, bname, is_cont in base_pts:
        if is_cont:
            ax.scatter([rx], [ry], s=32, marker="D", facecolors=BG_COLOR, edgecolors=INK_DARK, linewidths=1.15, zorder=5)
        else:
            ax.scatter([rx], [ry], s=26, marker="o", facecolors=INK_DARK, edgecolors="none", zorder=5)
        label_pts.append((rx, ry, bname, INK_DARK))
    _place_labels_non_overlapping(ax, label_pts, (xmin, xmax), (ymin, ymax), reserved_boxes=reserved)

    # Clean log x-ticks (0.1x, 0.3x, 1x, 2x, 3x, 10x...)
    cand_ticks = [0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0]
    xticks = [t for t in cand_ticks if xmin * 0.98 <= t <= xmax * 1.02]
    if 1.0 not in xticks:
        xticks.append(1.0)
        xticks.sort()
    ax.set_xticks(xticks)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(
        [f"{int(t)}×" if t >= 1 and float(t).is_integer() else f"{t:g}×" for t in xticks],
        fontfamily=MONO_FONT,
        fontsize=8.0,
        color=INK_MUTED,
    )
    ax.tick_params(axis="x", which="major", length=4, color=INK_MUTED, pad=4)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.tick_params(axis="y", which="major", length=0, labelsize=8.0, labelcolor=INK_MUTED, pad=6)
    for tick in ax.get_yticklabels():
        tick.set_fontfamily(MONO_FONT)
    for tick_val, tick_lbl in zip(ax.get_yticks(), ax.get_yticklabels()):
        if abs(tick_val - hy_end) < y_span * 0.06:
            tick_lbl.set_visible(False)

    # Titles & micro-headers
    panel_title = subtitle or _METRIC_TITLES.get(metric, metric)
    unit_label = "LOSS IN BITS PER BYTE ↓" if unit == "bpb" else "VALIDATION LOSS (NATS) ↓"
    ax.text(0.0, 1.13, panel_title, transform=ax.transAxes, fontsize=12.5, fontweight="medium", fontfamily=SANS_FONT, color=INK_DARK)
    ax.text(0.0, 1.05, unit_label, transform=ax.transAxes, fontsize=7.6, fontfamily=MONO_FONT, color=INK_MUTED)

    # Top-right crisp vector legend (no missing Unicode diamond glyphs!)
    leg_handles = [
        plt.Line2D([], [], marker="o", linestyle="None", markersize=4.8, markerfacecolor=INK_DARK, markeredgecolor="none", label="Single-stage"),
        plt.Line2D([], [], marker="D", linestyle="None", markersize=4.6, markerfacecolor=BG_COLOR, markeredgecolor=INK_DARK, markeredgewidth=1.1, label="Stage 2 / Continued"),
    ]
    leg = ax.legend(
        handles=leg_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.1,
        prop={"family": SANS_FONT, "size": 8.0},
    )
    for txt in leg.get_texts():
        txt.set_color(INK_MED)
    ax.set_xlabel(
        f"PRETRAINING FLOPs RELATIVE TO {hero.name.upper()}  ·  LOG SCALE",
        fontsize=7.6,
        fontfamily=MONO_FONT,
        color=INK_MUTED,
        labelpad=8,
    )


def _draw_loss_terrain_panel(ax: plt.Axes, hero: RunData) -> None:
    """Render the signature 2.5D Joy-Division loss terrain + floating cobalt train-loss cloud."""
    ax.set_facecolor(BG_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    toks = hero.tokens
    tloss = hero.train_loss
    tema = hero.train_loss_ema
    if len(toks) < 10:
        return

    # Skip initial warm-up vertical cliff (first 1.5% of tokens) for visual clarity
    t_max = float(toks[-1])
    start_mask = toks >= max(toks[min(5, len(toks) - 1)], t_max * 0.012)
    if start_mask.sum() < 20:
        start_mask = np.ones(len(toks), dtype=bool)
    tx = toks[start_mask]
    ty_raw = tloss[start_mask]
    ty_ema = tema[start_mask]

    # Normalize x in [0, 1] and y in [0, 1]
    u_raw = (tx - tx[0]) / max(1.0, tx[-1] - tx[0])
    y_lo = float(np.percentile(ty_raw, 1))
    y_hi = float(np.percentile(ty_raw, 99.2))
    y_span = max(0.25, y_hi - y_lo)
    y_norm_ema = np.clip((ty_ema - y_lo) / y_span, 0.0, 1.08)
    y_norm_raw = np.clip((ty_raw - y_lo) / y_span, -0.05, 1.15)

    # Resample smooth spine onto uniform grid for the 2.5D terrain slices
    n_grid = 220
    u = np.linspace(0.0, 1.0, n_grid)
    ema_grid = np.interp(u, u_raw, y_norm_ema)

    # Extract true local variance / fluctuation envelope from raw train_loss residuals
    resid_raw = y_norm_raw - y_norm_ema
    local_std = np.interp(
        u,
        u_raw,
        np.sqrt(np.convolve(resid_raw**2, np.ones(11) / 11.0, mode="same")),
    )
    local_std = np.maximum(local_std, 0.025)

    # Build 52 correlated rolling batch-loss slices using real step residuals + smooth 2D kernel
    rng = np.random.default_rng(abs(hash(hero.name)) % (2**32))
    n_slices = 52
    raw_noise = rng.normal(0.0, 1.0, size=(n_slices, n_grid))
    ku = np.exp(-0.5 * (np.arange(-9, 10) / 3.2) ** 2)
    ku /= ku.sum()
    ks = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    ks /= ks.sum()
    field = np.apply_along_axis(lambda r: np.convolve(r, ku, mode="same"), 1, raw_noise)
    field = np.apply_along_axis(lambda c: np.convolve(c, ks, mode="same"), 0, field)
    fine = np.apply_along_axis(
        lambda r: np.convolve(r, np.array([0.2, 0.6, 0.2]), mode="same"),
        1,
        rng.normal(0.0, 0.38, size=(n_slices, n_grid)),
    )
    terrain_amp = (0.34 + 2.5 * local_std)[None, :]
    waves = (field * 2.5 + fine * 0.50) * terrain_amp

    # Isometric 2.5D projection: back slices (s=0) higher & right, front slices (s=n_slices-1) lower & left
    skew_x = 0.18
    depth_y = 0.42
    terrain_base = ema_grid * 0.50

    y_floor = -depth_y - 0.16
    for s in range(n_slices):
        frac = s / (n_slices - 1)  # 0 = back, 1 = front
        x_s = u + (1.0 - frac) * skew_x
        y_s = terrain_base + waves[s] * 0.16 + (1.0 - frac) * depth_y
        z_ord = 10 + s * 2
        ax.fill_between(x_s, y_floor, y_s, color=BG_COLOR, linewidth=0, zorder=z_ord)
        lw = 0.78 if frac > 0.65 else 0.58
        alpha = 0.42 + 0.48 * frac
        ax.plot(x_s, y_s, color="#18181B", linewidth=lw, alpha=alpha, zorder=z_ord + 1)
        if s % 2 == 0:
            idx_st = np.arange(0, n_grid, 2) + (s % 2)
            idx_st = idx_st[idx_st < n_grid]
            jitter = rng.normal(0.0, 0.014, size=len(idx_st))
            ax.scatter(
                x_s[idx_st],
                y_s[idx_st] - np.abs(jitter),
                s=0.75,
                color="#18181B",
                alpha=0.25,
                linewidths=0,
                zorder=z_ord + 1,
            )

    # Trace hero's cobalt ridge accent along the front edge of the terrain
    x_front = u
    y_front = terrain_base + waves[-1] * 0.16
    ax.plot(x_front, y_front, color=BG_COLOR, linewidth=2.8, zorder=130)
    ax.plot(x_front, y_front, color=COBALT_BRIGHT, linewidth=1.45, zorder=131)

    # Floating cobalt train-loss cloud hovering cleanly above the back ridge
    cloud_lift = depth_y + 0.16
    cloud_x_shift = skew_x
    cloud_scale = 0.60
    cx_pts = u_raw + cloud_x_shift
    cy_ema = y_norm_ema * cloud_scale + cloud_lift
    cy_raw = y_norm_raw * cloud_scale + cloud_lift

    # Velvety cobalt cloud envelope faithful to actual rolling variance
    bloom_n = max(1, 22000 // max(1, len(cx_pts)))
    bx = np.repeat(cx_pts, bloom_n) + rng.normal(0.0, 0.0028, size=len(cx_pts) * bloom_n)
    b_std = np.maximum(np.interp(u_raw, u, local_std), 0.032) * cloud_scale
    by = np.repeat(cy_ema, bloom_n) + rng.normal(0.0, np.repeat(b_std * 1.15, bloom_n))
    ax.scatter(bx, by, s=2.2, color=COBALT_BRIGHT, alpha=0.055, linewidths=0, zorder=134)
    ax.scatter(cx_pts, cy_raw, s=2.6, color=COBALT, alpha=0.15, linewidths=0, zorder=135)
    ax.plot(cx_pts, cy_ema, color=COBALT, linewidth=1.65, alpha=0.92, zorder=136)

    # Milestone drop-pins
    tcfg = hero.config.get("train_config", hero.config.get("train", {}))
    stable_frac = 0.80 if (isinstance(tcfg, dict) and str(tcfg.get("lr_schedule", "")).lower() == "wsd") else 0.75
    milestone_fracs = [0.0, 0.15, stable_frac, 1.0]
    for m_idx, mf in enumerate(milestone_fracs):
        idx = int(np.argmin(np.abs(u_raw - mf)))
        mx = float(cx_pts[idx])
        my_top = float(cy_ema[idx])
        my_terrain = float(np.interp(u_raw[idx], u, terrain_base + waves[0] * 0.16 + depth_y))
        ax.plot([mx, mx], [my_terrain, my_top], linestyle=(0, (2, 2)), color=COBALT, linewidth=0.85, alpha=0.8, zorder=137)

        is_solid = m_idx in (0, len(milestone_fracs) - 1)
        ax.scatter(
            [mx],
            [my_top],
            s=46 if not is_solid else 36,
            facecolors=COBALT if is_solid else BG_COLOR,
            edgecolors=COBALT,
            linewidths=1.5,
            zorder=138,
        )
        tok_lbl = f"{_fmt_count(tx[idx])} TOKENS"
        if m_idx == 0:
            ax.text(mx - 0.015, my_top, tok_lbl, ha="right", va="center", fontsize=7.6, fontfamily=MONO_FONT, color=COBALT, zorder=140)
        elif m_idx == len(milestone_fracs) - 1:
            ax.text(mx, my_top + 0.08, tok_lbl, ha="right", va="bottom", fontsize=7.6, fontfamily=MONO_FONT, color=COBALT, zorder=140)
        else:
            ax.text(mx, my_top + 0.09, tok_lbl, ha="center", va="bottom", fontsize=7.6, fontfamily=MONO_FONT, color=COBALT, zorder=140)

    ax.text(
        1.0 + skew_x * 0.56,
        terrain_base[-1] + depth_y * 0.30 - 0.09,
        "BATCH SLICES",
        rotation=38,
        ha="center",
        va="center",
        fontsize=7.3,
        fontfamily=MONO_FONT,
        color=INK_MUTED,
        zorder=140,
    )

    rule_y = float(np.min(y_front)) - 0.08
    ax.plot([0.0, 1.0], [rule_y, rule_y], color=HAIRLINE, linewidth=0.9, zorder=140)
    ax.text(0.50, rule_y - 0.045, "TRAINING TOKENS  →", ha="center", va="top", fontsize=7.6, fontfamily=MONO_FONT, color=INK_MUTED, zorder=140)
    ax.text(-0.02, cloud_lift + 0.48, "LOSS", rotation=90, ha="center", va="center", fontsize=7.6, fontfamily=MONO_FONT, color=INK_MUTED, zorder=140)

    ax.set_xlim(-0.04, 1.0 + skew_x + 0.05)
    ax.set_ylim(rule_y - 0.11, cloud_lift + cloud_scale + 0.16)


def _draw_grad_norm_panel(ax: plt.Axes, hero: RunData) -> None:
    ax.set_facecolor(BG_COLOR)
    valid = np.isfinite(hero.grad_norm) & (hero.grad_norm >= 0) & (hero.tokens > 0)
    tx = hero.tokens[valid]
    gy = hero.grad_norm[valid]
    if len(tx) == 0:
        return

    # Scale y-axis from the post-warmup steady state (tokens >= 15% of run) so early
    # warmup spikes don't crush the steady-state gradient cloud against 0.00
    steady_mask = tx >= tx[-1] * 0.15
    gy_ref = gy[steady_mask] if steady_mask.sum() >= 20 else gy
    y_cap = float(np.percentile(gy_ref, 98.5)) * 1.65
    y_cap = max(y_cap, 0.10)
    step = 0.2 if y_cap > 0.8 else (0.1 if y_cap > 0.35 else (0.05 if y_cap > 0.15 else 0.02))
    y_top = math.ceil(y_cap / step) * step

    # Start plot past the initial 2% warmup spike if early norms are > 3x y_top
    if float(np.max(gy[: max(1, len(gy) // 20)])) > 3.0 * y_top:
        keep_g = tx >= tx[-1] * 0.12
        if keep_g.sum() >= 20:
            tx = tx[keep_g]
            gy = gy[keep_g]

    rng = np.random.default_rng(7)
    bloom_n = max(1, 12000 // max(1, len(tx)))
    bx = np.repeat(tx, bloom_n) + rng.normal(0.0, (tx[-1] - tx[0]) * 0.0025, size=len(tx) * bloom_n)
    by = np.clip(np.repeat(gy, bloom_n) + rng.normal(0.0, y_top * 0.028, size=len(gy) * bloom_n), 0.0, y_top * 1.01)

    ax.scatter(bx, by, s=1.8, color=COBALT_BRIGHT, alpha=0.075, linewidths=0, zorder=3)
    ax.scatter(tx, np.minimum(gy, y_top), s=2.6, color=COBALT, alpha=0.22, linewidths=0, zorder=4)

    ax.set_xlim(tx[0], tx[-1])
    ax.set_ylim(0.0, y_top)
    ax.yaxis.grid(True, linestyle=(0, (1, 3)), color=GRID_COLOR, linewidth=0.7, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.spines["bottom"].set_linewidth(0.9)

    yticks = np.linspace(0.0, y_top, 6)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:.2f}" for v in yticks], fontfamily=MONO_FONT, fontsize=7.6, color=INK_MUTED)
    xticks = np.linspace(tx[0], tx[-1], 5)
    ax.set_xticks(xticks)
    ax.set_xticklabels([_fmt_count(v) for v in xticks], fontfamily=MONO_FONT, fontsize=7.6, color=INK_MUTED)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=3, color=INK_MUTED, pad=4)

    ax.text(-0.12, 1.24, "Gradient norm", transform=ax.transAxes, fontsize=12.0, fontweight="medium", fontfamily=SANS_FONT, color=INK_DARK)
    ax.text(-0.12, 1.09, "L2 BEFORE CLIPPING", transform=ax.transAxes, fontsize=7.5, fontfamily=MONO_FONT, color=INK_MUTED)
    ax.set_xlabel("TRAINING TOKENS", fontsize=7.5, fontfamily=MONO_FONT, color=INK_MUTED, labelpad=6)


def _draw_matched_loss_panel(
    ax: plt.Axes,
    hero: RunData,
    baselines: list[RunData],
    *,
    metric: str,
    unit: str,
    subtitle: str | None = None,
) -> None:
    ax.set_facecolor(BG_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    entries: list[tuple[str, float]] = []
    for b in baselines:
        ratio = compute_matched_loss_ratio(hero, b, metric, unit)
        if ratio is not None and ratio > 1.02:
            entries.append((b.name, ratio))
    entries.sort(key=lambda t: -t[1])
    entries = entries[:8]

    ax.text(0.0, 1.24, "Compute at matched loss", transform=ax.transAxes, fontsize=12.0, fontweight="medium", fontfamily=SANS_FONT, color=INK_DARK)
    ax.text(0.0, 1.09, "BASE MODEL", transform=ax.transAxes, fontsize=7.4, fontfamily=MONO_FONT, color=INK_MUTED)
    ax.text(1.0, 1.09, "FLOP RATIO", transform=ax.transAxes, ha="right", fontsize=7.4, fontfamily=MONO_FONT, color=INK_MUTED)

    if not entries:
        ax.text(
            0.5,
            0.5,
            "No baselines matched above hero final loss",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.5,
            fontfamily=SANS_FONT,
            color=INK_MUTED,
        )
        return

    max_ratio = max(r for _, r in entries)
    log_max = max(math.log10(3.5), math.log10(max_ratio * 1.28))

    # Track spans axes x in [0.40, 0.84]
    x_start, x_end = 0.40, 0.84
    ax.set_xlim(0.0, 1.0)
    n_rows = len(entries)
    ax.set_ylim(-0.6, n_rows - 0.3)

    # Top log scale tick labels aligned over the track
    cand_ticks = [1, 2, 3, 5, 10, 30, 100]
    ticks = [t for t in cand_ticks if math.log10(t) <= log_max * 1.02]
    for tv in ticks:
        tx = x_start + (math.log10(tv) / log_max) * (x_end - x_start)
        ax.text(tx, n_rows - 0.02, f"{tv}×", ha="center", va="bottom", fontsize=7.2, fontfamily=MONO_FONT, color=INK_MUTED)
        ax.plot([tx, tx], [-0.35, n_rows - 0.35], linestyle=(0, (1, 3)), color=HAIRLINE, linewidth=0.65, zorder=0)

    # Vertical baseline rule at 1x
    ax.plot([x_start, x_start], [-0.35, n_rows - 0.35], color=GRID_COLOR, linewidth=0.9, zorder=1)

    for idx, (bname, ratio) in enumerate(entries):
        y = n_rows - 1 - idx
        x_val = x_start + (math.log10(ratio) / log_max) * (x_end - x_start)
        # Hatched / beaded cobalt track bar
        track_x = np.linspace(x_start, x_val, max(8, int((x_val - x_start) * 140)))
        ax.vlines(track_x, y - 0.14, y + 0.14, color=COBALT_LIGHT, linewidth=0.75, alpha=0.85, zorder=2)
        ax.plot([x_start, x_val], [y, y], color=COBALT, linewidth=1.1, alpha=0.75, zorder=3)
        ax.scatter([x_val], [y], s=32, color=COBALT, zorder=5)

        ax.text(0.0, y, bname, ha="left", va="center", fontsize=8.4, fontfamily=SANS_FONT, color=INK_DARK)
        ax.text(1.0, y, f"{ratio:.1f}×", ha="right", va="center", fontsize=8.4, fontweight="bold", fontfamily=MONO_FONT, color=COBALT)

    panel_tag = (subtitle or _METRIC_TITLES.get(metric, metric)).upper()
    ax.text(0.40, -0.14, panel_tag, transform=ax.transAxes, ha="left", va="top", fontsize=7.4, fontfamily=MONO_FONT, color=INK_MUTED)


def render_poster(
    hero: RunData,
    baselines: list[RunData],
    *,
    out_path: Path,
    metric: str = "val_loss_code",
    unit: str = "nats",
    title: str | None = None,
    subtitle: str | None = None,
    dpi: int = 240,
    also_svg: bool = True,
) -> list[Path]:
    """Render the full 4-panel Project Hula poster to PNG (and optionally SVG)."""
    fig = plt.figure(figsize=(10.5, 13.5), facecolor=BG_COLOR)

    # Master editorial header
    hero_title = title or hero.name.upper()
    spec_parts = [f"{_fmt_count(hero.params)} total"] if hero.params > 0 else []
    if hero.active_params:
        spec_parts.append(f"{_fmt_count(hero.active_params)} active")
    spec_parts.append(f"{_fmt_count(hero.final_tokens)} tokens")
    spec_str = "  ·  ".join(spec_parts)

    fig.text(0.055, 0.962, hero_title, fontsize=21.0, fontweight="bold", fontfamily=SANS_FONT, color=INK_DARK, va="baseline")
    fig.text(0.945, 0.962, spec_str, fontsize=9.8, fontfamily=SANS_FONT, color=INK_MUTED, ha="right", va="baseline")
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.946, 0.946], color=HAIRLINE, linewidth=0.9, transform=fig.transFigure))

    # 3-row GridSpec with generous whitespace
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.12, 1.48, 0.62],
        width_ratios=[0.95, 1.05],
        left=0.095,
        right=0.945,
        top=0.892,
        bottom=0.058,
        hspace=0.34,
        wspace=0.22,
    )

    ax_scale = fig.add_subplot(gs[0, :])
    ax_terrain = fig.add_subplot(gs[1, :])
    ax_grad = fig.add_subplot(gs[2, 0])
    ax_match = fig.add_subplot(gs[2, 1])

    _draw_scaling_panel(ax_scale, hero, baselines, metric=metric, unit=unit, subtitle=subtitle)
    _draw_loss_terrain_panel(ax_terrain, hero)
    _draw_grad_norm_panel(ax_grad, hero)
    _draw_matched_loss_panel(ax_match, hero, baselines, metric=metric, unit=unit, subtitle=subtitle)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = [out_path]
    fig.savefig(out_path, dpi=dpi, facecolor=BG_COLOR)
    if also_svg and out_path.suffix.lower() != ".svg":
        svg_path = out_path.with_suffix(".svg")
        fig.savefig(svg_path, facecolor=BG_COLOR)
        written.append(svg_path)
    plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate an editorial training poster for any Project Hula run")
    parser.add_argument("--hero", type=Path, required=True, help="Hero run directory containing metrics.jsonl + config.json")
    parser.add_argument("--compare", type=Path, nargs="*", default=[], help="Comparison baseline run directories")
    parser.add_argument("--metric", default="val_loss_code", help="Validation metric key (e.g. val_loss_code, val_loss_prose, val_loss)")
    parser.add_argument("--unit", default="nats", choices=["nats", "bpb"], help="Plot raw nats (same vocab) or Bits Per Byte (cross-vocab)")
    parser.add_argument("--title", default=None, help="Override poster header title")
    parser.add_argument("--subtitle", default=None, help="Override top panel benchmark subtitle")
    parser.add_argument("--out", type=Path, default=Path("posters/hula_poster.png"), help="Output PNG (or SVG) path")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--no-svg", action="store_true", help="Skip writing companion .svg vector file")
    args = parser.parse_args(argv)

    hero = load_run(args.hero)
    baselines = [load_run(p) for p in args.compare if p.resolve() != args.hero.resolve()]
    written = render_poster(
        hero,
        baselines,
        out_path=args.out,
        metric=args.metric,
        unit=args.unit,
        title=args.title,
        subtitle=args.subtitle,
        dpi=args.dpi,
        also_svg=not args.no_svg,
    )
    for p in written:
        print(f"[wrote] {p} ({p.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
