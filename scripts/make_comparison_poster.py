"""Editorial multi-model comparison poster for Project Hula.

Compares all trained Project Hula architectures (`Loop30`, `ProbeLoop-50M`, `Shrew-16M`,
`Gecko-50M`, `Trapdoor-24M`, and their FLOP-matched controls) across empirically calibrated
Bits Per Byte (BPB) so `8k` and `16k` tokenizers compare apples-to-apples:
  1. Top: Pretraining scaling trajectories (FineWeb-Edu Prose BPB vs. Cumulative FLOPs)
  2. Middle-left: Parameter efficiency Pareto frontier — Prose BPB vs. Parameters
  3. Middle-right: Parameter efficiency Pareto frontier — Code BPB vs. Parameters
  4. Bottom: Full model scorecard (Params, FLOPs, Prose BPB, Code BPB, avg BPB lollipop)

Example:
    python scripts/make_comparison_poster.py --out posters/hula_all_models.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path("/tmp/hula_mpl_cache")
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import NullFormatter

from scripts.make_poster import (
    BG_COLOR,
    COBALT,
    COBALT_LIGHT,
    GRID_COLOR,
    HAIRLINE,
    INK_DARK,
    INK_MED,
    INK_MUTED,
    MONO_FONT,
    SANS_FONT,
    RunData,
    load_run,
)

# Distinct editorial palette per model family (high contrast on crisp white)
FAMILY_STYLE: dict[str, dict[str, str | float]] = {
    "trapdoor24": {"color": "#1D4ED8", "label": "Trapdoor-24M", "tag": "2-Stage MoE + mHC"},
    "shrew16": {"color": "#0D9488", "label": "Shrew-16M", "tag": "6-Pass Micro-MoE"},
    "gecko50": {"color": "#D97706", "label": "Gecko-50M", "tag": "2-Pass / 1-Pass Ctrl"},
    "probeloop50": {"color": "#7C3AED", "label": "ProbeLoop-50M", "tag": "Cross-Attn Loop"},
    "loop30": {"color": "#3F3F46", "label": "Loop30", "tag": "2-Pass Gated"},
}

DEFAULT_RUNS: tuple[tuple[str, str, str, bool], ...] = (
    # (path, family, display_name, is_control)
    ("runs/trapdoor24/trapdoor24_1B", "trapdoor24", "Trapdoor-24M", False),
    ("runs/shrew16/shrew16_1B", "shrew16", "Shrew-16M", False),
    ("runs/gecko50/gecko50_1B", "gecko50", "Gecko-50M (2-pass)", False),
    ("runs/gecko50/ctrl_nonlooped_1303M", "gecko50", "Gecko Ctrl (1-pass)", True),
    ("runs/probeloop50/stage1_warmstart", "probeloop50", "ProbeLoop-50M S1", True),
    ("runs/probeloop50/stage2a_probeloop50", "probeloop50", "ProbeLoop-50M 2A", False),
    ("runs/probeloop50/stage2b_ctrl_recurrence", "probeloop50", "ProbeLoop-50M 2B", True),
    ("runs/stage1_base", "loop30", "Loop30 S1 Base", True),
    ("runs/stage2a_loop30", "loop30", "Loop30 S2A (2-pass)", False),
    ("runs/stage2b_ctrl_flop", "loop30", "Loop30 S2B Ctrl", True),
)


def _pareto_frontier(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """Lower-left Pareto frontier (smaller params x AND lower BPB y)."""
    order = sorted(zip(xs, ys), key=lambda t: (t[0], t[1]))
    px, py = [], []
    best_y = float("inf")
    for x, y in order:
        if y < best_y - 1e-6:
            px.append(x)
            py.append(y)
            best_y = y
    return px, py


def _draw_trajectories_panel(
    ax: plt.Axes,
    entries: list[tuple[RunData, str, bool]],
) -> None:
    ax.set_facecolor(BG_COLOR)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.yaxis.grid(True, linestyle=(0, (1, 3)), color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.set_xscale("log")

    # Plot full Stage-1 / single-stage trajectories in PF (petaFLOPs)
    plotted_x: list[float] = []
    plotted_y: list[float] = []
    end_pts: list[tuple[float, float, str, str, bool]] = []

    short_top = {
        "Trapdoor-24M": "Trapdoor-24M",
        "Shrew-16M": "Shrew-16M",
        "Gecko-50M (2-pass)": "Gecko-50M",
        "Gecko Ctrl (1-pass)": "Gecko Ctrl",
        "ProbeLoop-50M S1": "ProbeLoop S1",
        "ProbeLoop-50M 2A": "ProbeLoop 2A",
        "ProbeLoop-50M 2B": "ProbeLoop 2B",
        "Loop30 S1 Base": "Loop30 S1",
        "Loop30 S2A (2-pass)": "Loop30 2A",
        "Loop30 S2B Ctrl": "Loop30 2B",
    }

    for run, fam, is_ctrl in entries:
        color = str(FAMILY_STYLE[fam]["color"])
        fl, vals = run.metric_series("val_loss_prose", unit="bpb")
        if len(fl) < 2:
            continue
        pf = fl / 1e15
        if not run.is_continued:
            keep = pf >= 45.0
            if keep.sum() >= 3:
                pf = pf[keep]
                vals = vals[keep]

        ls = "--" if is_ctrl else "-"
        lw = 2.5 if fam == "trapdoor24" else (1.85 if not is_ctrl else 1.45)
        alpha = 0.96 if fam == "trapdoor24" else (0.86 if not is_ctrl else 0.72)

        if not run.is_continued:
            ax.plot(pf, vals, color=color, linestyle=ls, linewidth=lw, alpha=alpha, solid_capstyle="round", zorder=4 if fam == "trapdoor24" else 3)
            plotted_x.extend(pf.tolist())
            plotted_y.extend(vals.tolist())
        else:
            ax.plot(pf, vals, color=color, linestyle=":", linewidth=1.1, alpha=0.55, zorder=2)
            plotted_x.append(float(pf[-1]))
            plotted_y.append(float(vals[-1]))

        ex, ey = float(pf[-1]), float(vals[-1])
        if fam == "trapdoor24":
            ax.scatter([ex], [ey], s=145, facecolors=BG_COLOR, edgecolors=color, linewidths=1.5, zorder=8)
            ax.scatter([ex], [ey], s=36, facecolors=color, edgecolors="none", zorder=9)
        elif run.is_continued:
            ax.scatter([ex], [ey], s=36, marker="D", facecolors=BG_COLOR, edgecolors=color, linewidths=1.3, zorder=6)
        else:
            ax.scatter([ex], [ey], s=32, marker="o", facecolors=color, edgecolors=BG_COLOR, linewidths=0.7, zorder=6)
        end_pts.append((ex, ey, short_top.get(run.name, run.name), color, fam == "trapdoor24"))

    xmin = 45.0
    xmax = 960.0
    ymin = 1.135
    ymax = 1.445
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Hatch softly under Trapdoor-24M curve for visual anchor
    td = next((r for r, f, _ in entries if f == "trapdoor24"), None)
    if td is not None:
        fl, vals = td.metric_series("val_loss_prose", unit="bpb")
        pf = fl / 1e15
        m = pf >= xmin
        if m.sum() >= 3:
            hx = np.geomspace(pf[m][0], pf[m][-1], 68)
            hy = np.interp(np.log10(hx), np.log10(pf[m]), vals[m])
            ax.vlines(hx, ymin, hy, color=COBALT_LIGHT, linewidth=0.55, alpha=0.35, zorder=1)

    # Curated offsets in data-relative (log10_dx, dy, ha, va) for guaranteed zero collisions
    manual_offsets: dict[str, tuple[float, float, str, str]] = {
        "Trapdoor-24M": (-0.025, -0.022, "right", "top"),
        "Shrew-16M": (-0.022, -0.015, "right", "top"),
        "Gecko-50M": (0.022, 0.002, "left", "center"),
        "Gecko Ctrl": (0.022, -0.010, "left", "top"),
        "ProbeLoop S1": (0.022, 0.005, "left", "bottom"),
        "ProbeLoop 2A": (0.022, -0.009, "left", "top"),
        "ProbeLoop 2B": (0.022, 0.009, "left", "bottom"),
        "Loop30 S1": (0.000, 0.018, "center", "bottom"),
        "Loop30 2A": (0.018, 0.014, "left", "bottom"),
        "Loop30 2B": (-0.018, -0.012, "right", "top"),
    }
    for ex, ey, lbl, color, is_hero in end_pts:
        dlx, dy, ha, va = manual_offsets.get(lbl, (0.02, 0.0, "left", "center"))
        px = 10.0 ** (math.log10(ex) + dlx)
        py = ey + dy
        ax.text(
            px,
            py,
            lbl,
            ha=ha,
            va=va,
            fontsize=8.2 if not is_hero else 8.8,
            fontweight="bold" if is_hero else "normal",
            fontfamily=SANS_FONT,
            color=color if is_hero else INK_DARK,
            zorder=10,
        )

    xticks = [50, 100, 200, 300, 500, 800]
    ax.set_xticks(xticks)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([f"{t} PF" for t in xticks], fontfamily=MONO_FONT, fontsize=7.8, color=INK_MUTED)
    ax.tick_params(axis="x", which="major", length=4, color=INK_MUTED, pad=4)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.tick_params(axis="y", which="major", length=0, labelsize=7.8, labelcolor=INK_MUTED, pad=6)
    for t in ax.get_yticklabels():
        t.set_fontfamily(MONO_FONT)

    ax.text(0.0, 1.13, "Pretraining Scaling Curves — FineWeb-Edu Prose", transform=ax.transAxes, fontsize=12.2, fontweight="medium", fontfamily=SANS_FONT, color=INK_DARK)
    ax.text(0.0, 1.05, "CALIBRATED BITS PER BYTE ↓  (8K = 3.73 B/TOK · 16K = 4.12 B/TOK)", transform=ax.transAxes, fontsize=7.3, fontfamily=MONO_FONT, color=INK_MUTED)
    ax.set_xlabel("CUMULATIVE PRETRAINING COMPUTE (PETAFLOPs)  ·  LOG SCALE", fontsize=7.4, fontfamily=MONO_FONT, color=INK_MUTED, labelpad=7)

    # Compact legend top right
    handles = [
        plt.Line2D([], [], color=str(FAMILY_STYLE[k]["color"]), lw=2.0, label=str(FAMILY_STYLE[k]["label"]))
        for k in ("trapdoor24", "shrew16", "gecko50", "probeloop50", "loop30")
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        ncol=5,
        bbox_to_anchor=(1.0, 1.11),
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.95,
        prop={"family": SANS_FONT, "size": 7.8},
    )
    for txt in leg.get_texts():
        txt.set_color(INK_MED)


def _draw_param_pareto_panel(
    ax: plt.Axes,
    entries: list[tuple[RunData, str, bool]],
    *,
    metric: str,
    title: str,
    bpt_note: str,
) -> None:
    ax.set_facecolor(BG_COLOR)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.yaxis.grid(True, linestyle=(0, (1, 3)), color=GRID_COLOR, linewidth=0.7, zorder=0)

    pts: list[tuple[float, float, str, str, bool, bool]] = []
    for run, fam, is_ctrl in entries:
        y = run.final_metric(metric, unit="bpb")
        if y is None or run.params <= 0:
            continue
        x = run.params / 1e6
        pts.append((x, y, run.name, str(FAMILY_STYLE[fam]["color"]), run.is_continued, fam == "trapdoor24"))

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    px, py = _pareto_frontier(xs, ys)

    # Shaded Pareto efficiency frontier
    ymin = min(ys) - (max(ys) - min(ys)) * 0.16
    ymax = max(ys) + (max(ys) - min(ys)) * 0.18
    ax.set_xlim(12.0, 56.0)
    ax.set_ylim(ymin, ymax)

    ax.plot(px, py, linestyle=(0, (3, 2)), color=COBALT, linewidth=1.25, alpha=0.65, zorder=2)
    ax.fill_between(px, ymin, py, color=COBALT_LIGHT, alpha=0.14, zorder=1)

    for x, y, _name, color, is_cont, is_hero in pts:
        if is_hero:
            ax.scatter([x], [y], s=130, facecolors=BG_COLOR, edgecolors=color, linewidths=1.5, zorder=7)
            ax.scatter([x], [y], s=32, facecolors=color, edgecolors="none", zorder=8)
        elif is_cont:
            ax.scatter([x], [y], s=36, marker="D", facecolors=BG_COLOR, edgecolors=color, linewidths=1.25, zorder=5)
        else:
            ax.scatter([x], [y], s=36, marker="o", facecolors=color, edgecolors=BG_COLOR, linewidths=0.7, zorder=5)

    # Label key points without collisions
    occupied: list[tuple[float, float, float, float]] = []
    for x, y, *_ in pts:
        nx = (x - 12.0) / 44.0
        ny = (y - ymin) / (ymax - ymin)
        occupied.append((nx - 0.022, ny - 0.032, nx + 0.022, ny + 0.032))

    # Deduplicate cluttered 50M cluster labels cleanly; prioritize hero + Pareto + distinct families
    cands = [
        (0.028, 0.0, "left", "center"),
        (-0.028, 0.0, "right", "center"),
        (0.0, 0.062, "center", "bottom"),
        (0.0, -0.068, "center", "top"),
        (-0.028, 0.055, "right", "bottom"),
        (-0.028, -0.058, "right", "top"),
        (0.028, 0.055, "left", "bottom"),
        (0.028, -0.058, "left", "top"),
        (-0.035, 0.11, "right", "bottom"),
        (-0.035, -0.11, "right", "top"),
    ]
    short_names = {
        "Trapdoor-24M": "Trapdoor-24M",
        "Shrew-16M": "Shrew-16M",
        "Gecko-50M (2-pass)": "Gecko-50M",
        "Gecko Ctrl (1-pass)": "Gecko Ctrl",
        "ProbeLoop-50M S1": "ProbeLoop S1",
        "ProbeLoop-50M 2A": "ProbeLoop 2A",
        "ProbeLoop-50M 2B": "ProbeLoop 2B",
        "Loop30 S1 Base": "Loop30 S1",
        "Loop30 S2A (2-pass)": "Loop30 2A",
        "Loop30 S2B Ctrl": "Loop30 2B",
    }
    for x, y, name, color, _is_cont, is_hero in sorted(pts, key=lambda t: (not t[5], t[1])):
        lbl = short_names.get(name, name)
        if lbl == "Gecko-50M":
            ax.text(
                x - 1.4,
                y + (ymax - ymin) * 0.036,
                lbl,
                ha="right",
                va="bottom",
                fontsize=7.6,
                fontfamily=SANS_FONT,
                color=INK_DARK,
                zorder=9,
            )
            continue
        if lbl == "Gecko Ctrl":
            # Place cleanly below-left of the rightmost bottom Pareto point so dashed line never crosses text
            ax.text(
                x - 1.4,
                y - (ymax - ymin) * 0.048,
                lbl,
                ha="right",
                va="top",
                fontsize=7.6,
                fontfamily=SANS_FONT,
                color=INK_DARK,
                zorder=9,
            )
            continue
        nx = (x - 12.0) / 44.0
        ny = (y - ymin) / (ymax - ymin)
        w = max(0.14, len(lbl) * 0.0195)
        h = 0.072
        best = cands[0]
        best_pen = float("inf")
        for dx, dy, ha, va in cands:
            cx, cy = nx + dx, ny + dy
            bx0 = cx if ha == "left" else (cx - w if ha == "right" else cx - w / 2)
            bx1 = bx0 + w
            by0 = cy if va == "bottom" else (cy - h if va == "top" else cy - h / 2)
            by1 = by0 + h
            pen = 0.0
            if bx0 < 0.01 or bx1 > 0.99 or by0 < 0.03 or by1 > 0.95:
                pen += 80.0
            for ox0, oy0, ox1, oy1 in occupied:
                ix = max(0.0, min(bx1, ox1) - max(bx0, ox0))
                iy = max(0.0, min(by1, oy1) - max(by0, oy0))
                if ix > 0 and iy > 0:
                    pen += 200.0 * ix * iy + 15.0
            pen += abs(dy) * 2.0
            if pen < best_pen:
                best_pen = pen
                best = (dx, dy, ha, va)
        if best_pen > 50.0 and not is_hero:
            continue  # Skip overcrowded duplicate if it would collide
        dx, dy, ha, va = best
        cx, cy = nx + dx, ny + dy
        bx0 = cx if ha == "left" else (cx - w if ha == "right" else cx - w / 2)
        by0 = cy if va == "bottom" else (cy - h if va == "top" else cy - h / 2)
        occupied.append((bx0, by0, bx0 + w, by0 + h))
        ax.text(
            12.0 + cx * 44.0,
            ymin + cy * (ymax - ymin),
            lbl,
            ha=ha,
            va=va,
            fontsize=7.6 if not is_hero else 8.1,
            fontweight="bold" if is_hero else "normal",
            fontfamily=SANS_FONT,
            color=color if is_hero else INK_DARK,
            zorder=9,
        )

    ax.set_xticks([15, 25, 35, 50])
    ax.set_xticklabels(["15M", "25M", "35M", "50M"], fontfamily=MONO_FONT, fontsize=7.6, color=INK_MUTED)
    ax.tick_params(axis="x", length=3, color=INK_MUTED, pad=4)
    ax.tick_params(axis="y", length=0, labelsize=7.6, labelcolor=INK_MUTED, pad=5)
    for t in ax.get_yticklabels():
        t.set_fontfamily(MONO_FONT)

    ax.text(0.0, 1.15, title, transform=ax.transAxes, fontsize=11.4, fontweight="medium", fontfamily=SANS_FONT, color=INK_DARK)
    ax.text(0.0, 1.05, bpt_note, transform=ax.transAxes, fontsize=7.1, fontfamily=MONO_FONT, color=INK_MUTED)
    ax.set_xlabel("TOTAL PARAMETERS (MILLIONS)  ·  DASHED = PARETO FRONTIER", fontsize=7.1, fontfamily=MONO_FONT, color=INK_MUTED, labelpad=6)


def _draw_scorecard_panel(
    ax: plt.Axes,
    entries: list[tuple[RunData, str, bool]],
) -> None:
    ax.set_facecolor(BG_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    rows = []
    for run, fam, _is_ctrl in entries:
        p_bpb = run.final_metric("val_loss_prose", unit="bpb")
        c_bpb = run.final_metric("val_loss_code", unit="bpb")
        if p_bpb is None or c_bpb is None:
            continue
        avg_bpb = 0.5 * (p_bpb + c_bpb)
        rows.append(
            {
                "name": run.name,
                "fam": fam,
                "color": str(FAMILY_STYLE[fam]["color"]),
                "tag": str(FAMILY_STYLE[fam]["tag"]),
                "params_m": run.params / 1e6,
                "flops_pf": run.total_flops / 1e15,
                "vocab": f"{run.vocab_size // 1024}k",
                "prose_bpb": p_bpb,
                "code_bpb": c_bpb,
                "avg_bpb": avg_bpb,
            }
        )
    rows.sort(key=lambda r: r["avg_bpb"])
    n = len(rows)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.6, n + 0.25)

    # Section title & table column headers
    ax.text(0.0, 1.13, "Model Scorecard — Ranked by Average (Prose + Code) Bits Per Byte", transform=ax.transAxes, fontsize=12.0, fontweight="medium", fontfamily=SANS_FONT, color=INK_DARK)

    hdr_y = n - 0.10
    cols = [
        (0.00, "MODEL", "left"),
        (0.24, "PARAMS", "right"),
        (0.32, "FLOPs", "right"),
        (0.39, "VOCAB", "right"),
        (0.48, "PROSE BPB", "right"),
        (0.57, "CODE BPB", "right"),
        (0.61, "AVG BPB (LOWER IS BETTER ↓)", "left"),
        (1.00, "AVG BPB", "right"),
    ]
    for cx, label, ha in cols:
        ax.text(cx, hdr_y, label, ha=ha, va="bottom", fontsize=7.2, fontfamily=MONO_FONT, color=INK_MUTED)
    ax.plot([0.0, 1.0], [hdr_y - 0.16, hdr_y - 0.16], color=HAIRLINE, linewidth=0.9)

    bpb_vals = [r["avg_bpb"] for r in rows]
    b_lo = min(bpb_vals) - 0.02
    b_hi = max(bpb_vals) + 0.02
    bar_x0, bar_x1 = 0.61, 0.91

    for i, r in enumerate(rows):
        y = n - 1 - i - 0.22
        is_top = r["fam"] == "trapdoor24"
        if i % 2 == 1:
            ax.axhspan(y - 0.44, y + 0.44, color="#FAFAFA", zorder=0)

        # Colored family pill dot + name
        ax.scatter([0.006], [y], s=26, color=r["color"], zorder=4)
        ax.text(0.022, y, r["name"], ha="left", va="center", fontsize=8.3, fontweight="bold" if is_top else "normal", fontfamily=SANS_FONT, color=r["color"] if is_top else INK_DARK)
        ax.text(0.24, y, f"{r['params_m']:4.1f}M", ha="right", va="center", fontsize=7.9, fontfamily=MONO_FONT, color=INK_MED)
        ax.text(0.32, y, f"{r['flops_pf']:4.0f} PF", ha="right", va="center", fontsize=7.9, fontfamily=MONO_FONT, color=INK_MED)
        ax.text(0.39, y, r["vocab"], ha="right", va="center", fontsize=7.9, fontfamily=MONO_FONT, color=INK_MUTED)
        ax.text(0.48, y, f"{r['prose_bpb']:.4f}", ha="right", va="center", fontsize=7.9, fontfamily=MONO_FONT, color=INK_DARK)
        ax.text(0.57, y, f"{r['code_bpb']:.4f}", ha="right", va="center", fontsize=7.9, fontfamily=MONO_FONT, color=INK_DARK)

        # Hatched track bar (shorter bar = lower BPB = better!)
        frac = (r["avg_bpb"] - b_lo) / max(1e-6, b_hi - b_lo)
        bx = bar_x0 + (0.08 + 0.92 * frac) * (bar_x1 - bar_x0)
        tx = np.linspace(bar_x0, bx, max(10, int((bx - bar_x0) * 160)))
        ax.vlines(tx, y - 0.16, y + 0.16, color=r["color"], linewidth=0.75, alpha=0.45, zorder=2)
        ax.plot([bar_x0, bx], [y, y], color=r["color"], linewidth=1.2, alpha=0.85, zorder=3)
        ax.scatter([bx], [y], s=28, color=r["color"], zorder=5)

        ax.text(
            1.00,
            y,
            f"{r['avg_bpb']:.4f}",
            ha="right",
            va="center",
            fontsize=8.2,
            fontweight="bold" if i < 3 else "normal",
            fontfamily=MONO_FONT,
            color=r["color"] if is_top else INK_DARK,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Project Hula all-models comparison poster")
    parser.add_argument("--out", type=Path, default=Path("posters/hula_all_models.png"))
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--no-svg", action="store_true")
    args = parser.parse_args(argv)

    entries: list[tuple[RunData, str, bool]] = []
    for rel, fam, nice, is_ctrl in DEFAULT_RUNS:
        p = Path(rel)
        if not (p / "metrics.jsonl").exists():
            continue
        entries.append((load_run(p, label=nice), fam, is_ctrl))
    if not entries:
        raise RuntimeError("No Hula run directories found under runs/")

    fig = plt.figure(figsize=(11.0, 14.5), facecolor=BG_COLOR)

    fig.text(0.055, 0.964, "PROJECT HULA — MODELS COMPARED", fontsize=20.0, fontweight="bold", fontfamily=SANS_FONT, color=INK_DARK, va="baseline")
    fig.text(
        0.945,
        0.964,
        f"5 architectures  ·  {len(entries)} runs  ·  16.6M–50.1M params  ·  RTX 5070 Ti",
        fontsize=9.4,
        fontfamily=SANS_FONT,
        color=INK_MUTED,
        ha="right",
        va="baseline",
    )
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.949, 0.949], color=HAIRLINE, linewidth=0.9, transform=fig.transFigure))

    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.15, 0.90, 1.05],
        left=0.088,
        right=0.945,
        top=0.895,
        bottom=0.038,
        hspace=0.38,
        wspace=0.22,
    )

    ax_top = fig.add_subplot(gs[0, :])
    ax_mid_l = fig.add_subplot(gs[1, 0])
    ax_mid_r = fig.add_subplot(gs[1, 1])
    ax_bot = fig.add_subplot(gs[2, :])

    _draw_trajectories_panel(ax_top, entries)
    _draw_param_pareto_panel(
        ax_mid_l,
        entries,
        metric="val_loss_prose",
        title="Prose Efficiency vs. Size",
        bpt_note="FINEWEB-EDU PROSE BPB ↓",
    )
    _draw_param_pareto_panel(
        ax_mid_r,
        entries,
        metric="val_loss_code",
        title="Code Efficiency vs. Size",
        bpt_note="ALGEBRAIC-STACK CODE BPB ↓",
    )
    _draw_scorecard_panel(ax_bot, entries)

    # Clean footer note on empirical calibration
    fig.text(
        0.055,
        0.014,
        "Empirical BPB calibration (held-out val): 8k vocab = 3.73 B/tok prose, 2.49 B/tok code · 16k vocab (Gecko) = 4.12 B/tok prose, 2.66 B/tok code.",
        fontsize=6.9,
        fontfamily=MONO_FONT,
        color=INK_MUTED,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor=BG_COLOR)
    print(f"[wrote] {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    if not args.no_svg and args.out.suffix.lower() != ".svg":
        svg = args.out.with_suffix(".svg")
        fig.savefig(svg, facecolor=BG_COLOR)
        print(f"[wrote] {svg} ({svg.stat().st_size / 1e6:.2f} MB)")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
