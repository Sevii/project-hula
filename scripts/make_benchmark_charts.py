"""Generate publication-grade benchmark comparison charts for Project Hula.

Produces 4 high-DPI PNG + SVG figures under `docs/figures/` directly from
repository audit JSONs and verified scorecard records:
  1. benchmark_math_lua_leaderboard  — Cross-architecture math_lua_v1 pilot & breakdown
  2. benchmark_mantis50_comparison   — Mantis-50M Prime vs Hive vs Raptor (1B -> Path A -> M5 + interventions)
  3. benchmark_maze_navigation       — Unseen maze solving, cycle-depth scaling, and causal circuit ablations
  4. benchmark_speed_efficiency      — Single-GPU RTX 5070 Ti kernels, decode throughput, and 1B wall time

Usage:
    .venv/bin/python scripts/make_benchmark_charts.py
    .venv/bin/python scripts/make_benchmark_charts.py --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path("/tmp/hula_mpl_cache")
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib import gridspec

# ---------------------------------------------------------------------------
# Editorial Palette & Typography (matches Project Hula Swiss scientific style)
# ---------------------------------------------------------------------------
BG = "#FFFFFF"
CARD_BG = "#FAFAFA"
INK = "#111827"
INK_MED = "#374151"
INK_MUTED = "#6B7280"
HAIRLINE = "#E5E7EB"
GRID = "#F1F5F9"

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
COBALT = "#1D4ED8"
COBALT_LIGHT = "#93C5FD"
CORAL = "#DC2626"
CORAL_SOFT = "#EA580C"
AMBER = "#D97706"
PURPLE = "#7C3AED"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"


def _pick_font(candidates: tuple[str, ...], fallback: str) -> str:
    avail = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in avail:
            return name
    return fallback


SANS = _pick_font(("Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"), "DejaVu Sans")
MONO = _pick_font(("JetBrains Mono", "IBM Plex Mono", "Menlo", "SF Mono", "DejaVu Sans Mono"), "DejaVu Sans Mono")

plt.rcParams.update(
    {
        "font.family": SANS,
        "axes.edgecolor": HAIRLINE,
        "axes.linewidth": 0.9,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": INK,
        "xtick.color": INK_MED,
        "ytick.color": INK_MED,
        "svg.fonttype": "none",
    }
)


def _style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HAIRLINE)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=HAIRLINE, linewidth=0.7, linestyle="-")
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=HAIRLINE, linewidth=0.7, linestyle="-")
    ax.tick_params(length=0, labelsize=9.5)


def _add_header(fig: plt.Figure, kicker: str, title: str, subtitle: str) -> None:
    fig.text(0.035, 0.958, kicker.upper(), fontsize=8.5, fontweight="bold", color=TEAL, family=MONO)
    fig.text(0.035, 0.918, title, fontsize=17.5, fontweight="bold", color=INK)
    fig.text(0.035, 0.884, subtitle, fontsize=10.0, color=INK_MUTED)


def _add_footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.035, 0.018, text, fontsize=8.2, color=INK_MUTED)


def _save(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 220) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(svg_path)
    plt.close(fig)
    return png_path, svg_path


def _load_json(repo_root: Path, rel_path: str) -> dict[str, Any]:
    return json.loads((repo_root / rel_path).read_text())


# ---------------------------------------------------------------------------
# Chart 1: Cross-Architecture math_lua_v1 Pilot Leaderboard + Task Breakdown
# ---------------------------------------------------------------------------
def build_math_lua_leaderboard(repo_root: Path, out_dir: Path) -> tuple[Path, Path]:
    # Pull Mantis-50M M5 scores directly from audited posttrain JSONs
    hr_audit = _load_json(repo_root, "docs/audits/mantis_hive_raptor_1b_posttrain_benchmarks_v1.json")
    pr_audit = _load_json(repo_root, "docs/audits/mantis_prime_1b_posttrain_benchmarks_v1.json")
    hive_base_audit = _load_json(repo_root, "docs/audits/mantis_hive_1b_benchmarks_v1.json")
    prime_base_audit = _load_json(repo_root, "docs/audits/mantis_prime_1b_benchmarks_v1.json")

    def _pct(x: float) -> float:
        return round(x * 100.0, 2) if x <= 1.0 else round(x, 2)

    hive_m5 = _pct(hr_audit["models"]["hive"]["pilot"]["sft"]["scores"]["domains"]["overall"])
    raptor_m5 = _pct(hr_audit["models"]["raptor"]["pilot"]["sft"]["scores"]["domains"]["overall"])
    prime_m5 = _pct(pr_audit["pilot"]["sft"]["scores"]["domains"]["overall"])
    hive_base = _pct(hive_base_audit["math_lua_v1"]["domains"]["overall"])
    prime_base = _pct(prime_base_audit["math_lua_v1"]["mantis_prime"]["domains"]["overall"])

    # Verified rows across all 10 trained architectures (docs/results/math_lua_model_comparison.md,
    # docs/results/kestrel25_v2_posttraining_results.md, and Mantis-50M audit JSONs)
    # (label, params_str, overall_pct, stage)
    rows = [
        ("Mantis-Hive · M5 SFT", "50.3M", hive_m5, "post_m5"),
        ("Kestrel-25M · M5 SFT", "25.2M", 17.00, "post_m5"),
        ("Mantis-Turbo · Maze + M5 + RLOO", "25.7M", 16.67, "post_m5"),
        ("Mantis-Raptor · M5 SFT", "50.1M", raptor_m5, "post_m5"),
        ("Trapdoor-24M · M5 SFT", "24.8M", 16.22, "post_m5"),
        ("Mantis-Prime · M5 SFT", "50.1M", prime_m5, "post_m5"),
        ("Mantis-Turbo · Maze Rollout v1", "25.7M", 9.44, "post_stage2"),
        ("Trapdoor-24M · Loop-Fuel Path A", "24.8M", 9.00, "post_stage2"),
        ("Mantis-Hive · 1B Base", "50.3M", hive_base, "base"),
        ("Kestrel-25M · 1B Base", "25.2M", 5.33, "base"),
        ("Mantis-Prime · 1B Base", "50.1M", prime_base, "base"),
        ("Mantis-Turbo · 1B Base", "25.7M", 0.67, "base"),
        ("Trapdoor-24M / Gecko-50M · 1B Base", "24.8–49.2M", 0.11, "base"),
        ("Shrew-16M / ProbeLoop-50M / Loop30", "16.6–50.1M", 0.00, "base"),
    ]

    stage_colors = {
        "post_m5": TEAL,
        "post_stage2": COBALT,
        "base": SLATE,
    }

    fig = plt.figure(figsize=(14.5, 7.6), dpi=220)
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.28, 1.0], left=0.245, right=0.965, top=0.825, bottom=0.115, wspace=0.22
    )
    _add_header(
        fig,
        "Project Hula · External Reasoning & Code Benchmark",
        "math_lua_v1 Pilot Leaderboard Across All 10 Architectures",
        "596 plain-prompt items (GSM8K · BBH Boolean / Deduction / Tracking · MBPP-Lua in WASM Lua 5.4 · 96 Diagnostics) · Greedy BF16",
    )

    # Left panel: ranked horizontal bars
    ax0 = fig.add_subplot(gs[0, 0])
    _style_ax(ax0, "x")
    y = np.arange(len(rows))[::-1]
    vals = [r[2] for r in rows]
    colors = [stage_colors[r[3]] for r in rows]
    labels = [f"{r[0]}  ({r[1]})" for r in rows]

    bars = ax0.barh(y, vals, height=0.64, color=colors, edgecolor="none", alpha=0.93)
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=9.2, color=INK)
    ax0.set_xlim(0, 21.8)
    ax0.set_xlabel("Overall Equal-Domain Pilot Score (%)", fontsize=9.8, fontweight="bold", color=INK_MED, labelpad=6)
    ax0.set_title("Overall Score by Model & Training Stage", fontsize=11.5, fontweight="bold", loc="left", pad=10)

    for bar, v in zip(bars, vals):
        txt_x = v + 0.35
        ax0.text(
            txt_x,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.2f}%",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold" if v >= 16.0 else "normal",
            family=MONO,
            color=INK if v >= 5.0 else INK_MUTED,
        )

    # Legend for stages
    legend_handles = [
        mpatches.Patch(color=TEAL, label="Post-trained (Loop-Fuel + M5 SFT / RLOO)"),
        mpatches.Patch(color=COBALT, label="Mid-stage (Loop-Fuel Path A / Maze Rollout)"),
        mpatches.Patch(color=SLATE, label="Raw 1B Pretrained Base"),
    ]
    ax0.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=HAIRLINE,
        fontsize=8.3,
        borderpad=0.6,
    )

    # Right panel: 4-metric breakdown for the 6 M5 post-trained flagships
    # Subgrid of 2x2 clean horizontal bar panels for crisp readability
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 1], hspace=0.38, wspace=0.28)
    flagships = [
        "Mantis-Hive",
        "Kestrel-25M",
        "Mantis-Turbo",
        "Mantis-Raptor",
        "Trapdoor-24M",
        "Mantis-Prime",
    ]
    f_colors = [AMBER, PURPLE, TEAL, CORAL_SOFT, COBALT, SLATE]
    # Exact verified numbers per flagship (M5 / best post-trained checkpoint):
    # BBH Boolean (/100), Diagnostics (/96), GSM8K (/100), MBPP-Lua WASM pass@1 (/100)
    metrics = [
        ("BBH Boolean Expressions (/100)", [82, 68, 78, 69, 70, 76], 100, True, "56% = always True"),
        ("Synthetic Diagnostics (/96)", [31, 24, 22, 25, 31, 33], 42, False, None),
        ("GSM8K Word Math (/100)", [0, 3, 3, 3, 1, 0], 5, False, "85–92% valid format"),
        ("MBPP-Lua WASM pass@1 (/100)", [1, 2, 1, 0, 1, 3], 5, False, "92–99% valid Lua 5.4"),
    ]

    fy = np.arange(len(flagships))[::-1]
    for idx, (m_title, m_vals, xlim, show_chance, note) in enumerate(metrics):
        ax = fig.add_subplot(sub_gs[idx // 2, idx % 2])
        _style_ax(ax, "x")
        ax.barh(fy, m_vals, height=0.60, color=f_colors, alpha=0.92)
        ax.set_yticks(fy)
        if idx % 2 == 0:
            ax.set_yticklabels(flagships, fontsize=8.5, color=INK)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0, xlim)
        ax.set_title(m_title, fontsize=9.6, fontweight="bold", loc="left", pad=6)
        if show_chance:
            ax.axvline(56, color=CORAL, linestyle="--", linewidth=1.0, alpha=0.75)
            ax.set_ylim(-0.6, len(flagships) - 0.1)
            ax.text(57.5, len(flagships) - 0.22, "56% const", fontsize=7.5, color=CORAL, va="top")
        for bar, v in zip(ax.patches, m_vals):
            ax.text(
                v + xlim * 0.025,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v}",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold",
                family=MONO,
                color=INK,
            )
        if note and not show_chance:
            ax.text(0.98, 0.94, note, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK_MUTED)

    _add_footer(
        fig,
        "Note: Paired 95% bootstrap intervals overlap zero among the top six M5 checkpoints (16.11–17.44%). "
        "Three-choice BBH gains after M5 reflect format unlock near chance; see docs/results/mantis50_1b_design_comparison.md & docs/results/math_lua_model_comparison.md.",
    )
    return _save(fig, out_dir, "benchmark_math_lua_leaderboard")


# ---------------------------------------------------------------------------
# Chart 2: Mantis-50M Controlled Head-to-Head (Prime vs Hive vs Raptor)
# ---------------------------------------------------------------------------
def build_mantis50_comparison(repo_root: Path, out_dir: Path) -> tuple[Path, Path]:
    audit = _load_json(repo_root, "docs/audits/mantis50_1b_design_comparison_v1.json")
    ck = audit["checkpoints"]

    def _s(name: str, key: str) -> int:
        return int(ck[name]["scores"][key]["complete"])

    stages = ["1B Base\n(Raw)", "Loop-Fuel\nPath A", "M5 Align\nSFT"]
    x = np.arange(len(stages))
    models = [
        ("Mantis-Raptor (32/32 dual-routed)", "raptor", CORAL_SOFT, "o"),
        ("Mantis-Prime (64-exp baseline)", "prime", COBALT, "s"),
        ("Mantis-Hive (dual causal memory)", "hive", AMBER, "^"),
    ]

    fig = plt.figure(figsize=(14.6, 8.2), dpi=220)
    gs = gridspec.GridSpec(2, 2, left=0.065, right=0.965, top=0.815, bottom=0.10, hspace=0.38, wspace=0.34)
    _add_header(
        fig,
        "Project Hula · Controlled 50M Scaling Study (Seed 1729 · Identical 1B v3 Data)",
        "Mantis-Prime vs. Mantis-Hive vs. Mantis-Raptor: Progression & Causal Proofs",
        "All scores require both sides of each changed-input pair to be exact at C = 9 cycles (docs/audits/mantis50_1b_design_comparison_v1.json)",
    )

    panels = [
        (0, 0, "test_in_range", 200, "Short Rule Chains (PrOntoQA 1–3 Hops)", "Complete Pairs (out of 200)"),
        (0, 1, "test_depth", 200, "Long Rule Chains (PrOntoQA 4–5 Hops)", "Complete Pairs (out of 200)"),
        (1, 0, "lua", 600, "Paired Lua 5.4 Program Execution", "Complete Pairs (out of 600)"),
    ]

    for row, col, key, denom, p_title, ylabel in panels:
        ax = fig.add_subplot(gs[row, col])
        _style_ax(ax, "y")
        for label, prefix, color, marker in models:
            ys = [_s(f"{prefix}_raw", key), _s(f"{prefix}_pathA", key), _s(f"{prefix}_m5", key)]
            ax.plot(x, ys, color=color, linewidth=2.6, marker=marker, markersize=7.5, markeredgecolor=BG, markeredgewidth=1.0, label=label)
            for xi, yi in zip(x, ys):
                offset_x, offset_y, ha_align = 0, 7, "center"
                if key == "test_in_range" and xi == 0:
                    if prefix == "prime":
                        offset_x, offset_y = 0, -14
                    elif prefix == "hive":
                        offset_x, offset_y, ha_align = -10, 7, "right"
                    elif prefix == "raptor":
                        offset_x, offset_y, ha_align = 8, 7, "left"
                elif key == "test_depth" and prefix == "prime" and xi == 1:
                    offset_y = 8
                elif key == "test_depth" and prefix == "hive" and xi in (1, 2):
                    offset_y = -14
                elif key == "lua" and prefix == "hive" and xi in (0, 1, 2):
                    offset_y = -14
                elif key == "lua" and prefix == "raptor" and xi == 2:
                    offset_x, offset_y, ha_align = 10, 0, "left"
                elif key == "lua" and prefix == "prime" and xi == 2:
                    offset_y = 8
                ax.annotate(
                    f"{yi}",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(offset_x, offset_y),
                    ha=ha_align,
                    va="center" if offset_y == 0 else "baseline",
                    fontsize=8.6,
                    fontweight="bold",
                    family=MONO,
                    color=color,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(stages, fontsize=9.2)
        ax.set_xlim(-0.25, 2.25)
        ax.set_ylim(-denom * 0.05, denom * 1.12 if denom == 200 else 345)
        ax.set_ylabel(ylabel, fontsize=9.2, color=INK_MED)
        ax.set_title(p_title, fontsize=11.0, fontweight="bold", loc="left", pad=8)
        if row == 0 and col == 0:
            ax.legend(loc="upper left", frameon=True, facecolor=CARD_BG, edgecolor=HAIRLINE, fontsize=8.3)

    # Bottom-right: Causal inference interventions on M5 EMA
    ax_int = fig.add_subplot(gs[1, 1])
    _style_ax(ax_int, "x")
    interventions = [
        ("Raptor · Normal (C=9)", "raptor_m5"),
        ("Raptor · Freeze B IDs", "raptor_m5_freeze_first"),
        ("Raptor · No Gear B MoE", "raptor_m5_disable_routed"),
        ("Hive · Normal (M0+M3)", "hive_m5"),
        ("Hive · Self Cycle-3", "hive_m5_self"),
        ("Hive · Original M0 Only", "hive_m5_original"),
    ]
    iy = np.arange(len(interventions))[::-1]
    h = 0.25
    short_pct = [_s(k, "test_in_range") / 2.0 for _, k in interventions]
    long_pct = [_s(k, "test_depth") / 2.0 for _, k in interventions]
    lua_pct = [_s(k, "lua") / 6.0 for _, k in interventions]

    ax_int.barh(iy + h, short_pct, height=h, color=TEAL, label="Short Rules (%)")
    ax_int.barh(iy, long_pct, height=h, color=CORAL_SOFT, label="Long Rules (%)")
    ax_int.barh(iy - h, lua_pct, height=h, color=COBALT, label="Paired Lua (%)")
    ax_int.axhline(2.5, color=HAIRLINE, linewidth=1.2, linestyle="--")

    for idx_i, (sp, lp, up) in enumerate(zip(short_pct, long_pct, lua_pct)):
        yi = iy[idx_i]
        for off, val, col_t in ((h, sp, TEAL), (0.0, lp, CORAL_SOFT), (-h, up, COBALT)):
            ax_int.text(val + 1.2, yi + off, f"{val:.1f}%", va="center", ha="left", fontsize=7.3, family=MONO, color=col_t)

    ax_int.set_yticks(iy)
    ax_int.set_yticklabels([lbl for lbl, _ in interventions], fontsize=8.7, color=INK)
    ax_int.set_xlim(0, 114)
    ax_int.set_xlabel("Complete Pair Accuracy (%)", fontsize=9.2, color=INK_MED)
    ax_int.set_title("Zero-Training Causal Interventions (M5 EMA)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax_int.legend(loc="lower right", frameon=True, facecolor=CARD_BG, edgecolor=HAIRLINE, fontsize=8.0)

    _add_footer(
        fig,
        "Source: docs/audits/mantis50_1b_design_comparison_v1.json (Holm-adjusted exact McNemar tests over 57 comparisons). "
        "Raptor leads rules (195/200 short, 83/200 long); Prime Path A leads Lua (293/600).",
    )
    return _save(fig, out_dir, "benchmark_mantis50_comparison")


# ---------------------------------------------------------------------------
# Chart 3: Spatial Navigation, Cycle-Depth Scaling & Causal Maze Ablations
# ---------------------------------------------------------------------------
def build_maze_navigation(repo_root: Path, out_dir: Path) -> tuple[Path, Path]:
    raptor_maze = _load_json(repo_root, "docs/audits/mantis_raptor_maze_routes_v3.json")
    r_scores = raptor_maze["runs"]["routes"]["scores"]
    # Extract verified Raptor route model numbers from JSON
    r_fresh = int(r_scores["fresh"]["solved"])
    r_tiny = int(r_scores["tiny"]["solved"])

    fig = plt.figure(figsize=(15.6, 6.2), dpi=220)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.02], left=0.145, right=0.975, top=0.80, bottom=0.145, wspace=0.40)
    _add_header(
        fig,
        "Project Hula · Interactive Spatial Memory & Backtracking",
        "Unassisted Maze Solving, Latent Loop Scaling & Causal Circuit Ablations",
        "Zero-overlap held-out mazes (4×4–6×6 fresh episodes & 20-board Tiny MazeEval) · Greedy BF16 decoding with asymmetric KV caching",
    )

    # Panel A: Unseen Maze Solve Rates (Fresh 36 & Tiny 20)
    ax0 = fig.add_subplot(gs[0, 0])
    _style_ax(ax0, "x")
    maze_models = [
        ("DFS Oracle (upper bound)", 100.0, 100.0, SLATE_LIGHT),
        ("Mantis-Turbo · Rollout v1", 34 / 36 * 100, 18 / 20 * 100, TEAL),
        ("Mantis-Raptor · Routes v3", r_fresh / 36 * 100, r_tiny / 20 * 100, CORAL_SOFT),
        ("Mantis-Turbo · Rollout v2", 32 / 36 * 100, 20 / 20 * 100, COBALT),
        ("one_move Heuristic", 20 / 36 * 100, None, AMBER),
        ("Base / Path A / M5 (no maze)", 0.0, 0.0, SLATE),
    ]
    my = np.arange(len(maze_models))[::-1]
    bh = 0.34
    for idx_m, (name, fresh_p, tiny_p, col) in enumerate(maze_models):
        yi = my[idx_m]
        ax0.barh(yi + bh / 2, fresh_p, height=bh, color=col, alpha=0.95, label="Fresh 36 (4×4–6×6)" if idx_m == 1 else None)
        ax0.text(fresh_p + 1.5, yi + bh / 2, f"{fresh_p:.1f}%", va="center", ha="left", fontsize=7.9, family=MONO, fontweight="bold", color=INK)
        if tiny_p is not None:
            ax0.barh(yi - bh / 2, tiny_p, height=bh, color=col, alpha=0.45, hatch="///", edgecolor=col, linewidth=0.5)
            ax0.text(tiny_p + 1.5, yi - bh / 2, f"{tiny_p:.0f}%", va="center", ha="left", fontsize=7.7, family=MONO, color=INK_MED)

    ax0.set_yticks(my)
    ax0.set_yticklabels([m[0] for m in maze_models], fontsize=8.8, color=INK)
    ax0.set_xlim(0, 118)
    ax0.set_xlabel("Unassisted Solve Rate (%)", fontsize=9.3, color=INK_MED)
    ax0.set_title("Unseen Maze Solve Rate (0% Wall Hits)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax0.legend(
        handles=[
            mpatches.Patch(facecolor=TEAL, alpha=0.95, label="Solid: Fresh 36 unseen (4×4–6×6)"),
            mpatches.Patch(facecolor=TEAL, alpha=0.45, hatch="///", edgecolor=TEAL, label="Hatched: Frozen Tiny MazeEval (20)"),
        ],
        loc="lower right",
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=HAIRLINE,
        fontsize=7.6,
    )

    # Panel B: Cycle-Depth Scaling (Mantis-Turbo rollout_v1)
    ax1 = fig.add_subplot(gs[0, 1])
    _style_ax(ax1, "y")
    cycles = [0, 3, 6, 9, 12, 15]
    series = [
        ("val/memory (150)", [0.0, 26.7, 100.0, 100.0, 100.0, 100.0], TEAL, "o"),
        ("val/chain (80)", [5.0, 78.8, 100.0, 100.0, 100.0, 100.0], COBALT, "s"),
        ("val/nested (20)", [10.0, 85.0, 95.0, 95.0, 95.0, 95.0], PURPLE, "^"),
        ("OOD long 6–8 delay (150)", [0.0, 7.3, 69.3, 69.3, 69.3, 70.0], CORAL_SOFT, "D"),
    ]
    for lbl, ys, col, mk in series:
        ax1.plot(cycles, ys, color=col, linewidth=2.3, marker=mk, markersize=6.0, markeredgecolor=BG, markeredgewidth=0.8, label=lbl)
    ax1.axhline(0.0, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.text(14.8, 3.5, "Local-suffix control = 0.0%", ha="right", va="bottom", fontsize=7.7, color=INK_MUTED, style="italic")

    ax1.set_xticks(cycles)
    ax1.set_xticklabels([f"C={c}" for c in cycles], fontsize=8.8)
    ax1.set_ylim(-5, 110)
    ax1.set_xlabel("Latent Two-Gear Loop Depth", fontsize=9.3, color=INK_MED)
    ax1.set_ylabel("Counterfactual Twin Accuracy (%)", fontsize=9.3, color=INK_MED)
    ax1.set_title("Latent Depth Scaling (Mantis-Turbo)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True, facecolor=CARD_BG, edgecolor=HAIRLINE, fontsize=7.6)

    # Panel C: Episode-Level Causal Ablations (Fresh 36, C=9)
    ax2 = fig.add_subplot(gs[0, 2])
    _style_ax(ax2, "x")
    ablations = [
        ("Baseline (normal)", 34, 32),
        ("Skip Gear B", 30, None),
        ("Flip diff (-d)", 27, 23),
        ("Uniform peers", 24, 23),
        ("Collapse 4 lanes", 15, 10),
    ]
    ay = np.arange(len(ablations))[::-1]
    ah = 0.34
    for idx_a, (name, v1_n, v2_n) in enumerate(ablations):
        yi = ay[idx_a]
        ax2.barh(yi + ah / 2, v1_n, height=ah, color=TEAL, alpha=0.92, label="Mantis-Turbo rollout_v1" if idx_a == 0 else None)
        ax2.text(v1_n + 0.6, yi + ah / 2, f"{v1_n}/36", va="center", ha="left", fontsize=7.9, family=MONO, fontweight="bold", color=TEAL)
        if v2_n is not None:
            ax2.barh(yi - ah / 2, v2_n, height=ah, color=COBALT, alpha=0.85, label="Mantis-Turbo rollout_v2" if idx_a == 0 else None)
            ax2.text(v2_n + 0.6, yi - ah / 2, f"{v2_n}/36", va="center", ha="left", fontsize=7.9, family=MONO, color=COBALT)

    ax2.axvline(20, color=AMBER, linestyle="--", linewidth=1.0, alpha=0.85)
    ax2.set_ylim(-0.65, len(ablations) - 0.15)
    ax2.text(20.5, len(ablations) - 0.22, "one_move (20)", fontsize=7.5, color=AMBER, va="top")
    ax2.set_yticks(ay)
    ax2.set_yticklabels([a[0] for a in ablations], fontsize=8.6, color=INK)
    ax2.set_xlim(0, 41)
    ax2.set_xlabel("Fresh Episodes Solved (out of 36)", fontsize=9.3, color=INK_MED)
    ax2.set_title("Episode-Level Causal Ablations (C=9)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor=CARD_BG, edgecolor=HAIRLINE, fontsize=7.6)

    _add_footer(
        fig,
        "Sources: docs/results/mantis_turbo_maze_results.md & docs/audits/mantis_raptor_maze_routes_v3.json. "
        "All three route-trained models solved 32–34/36 unseen 4×4–6×6 mazes with 0.0% wall hits.",
    )
    return _save(fig, out_dir, "benchmark_maze_navigation")


# ---------------------------------------------------------------------------
# Chart 4: Single-GPU RTX 5070 Ti Efficiency (Kernels, Decode, 1B Wall Time)
# ---------------------------------------------------------------------------
def build_speed_efficiency(repo_root: Path, out_dir: Path) -> tuple[Path, Path]:
    fig = plt.figure(figsize=(16.8, 6.2), dpi=220)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.05], left=0.135, right=0.975, top=0.80, bottom=0.145, wspace=0.68)
    _add_header(
        fig,
        "Project Hula · Single Consumer GPU Engineering (RTX 5070 Ti · Blackwell sm_120)",
        "Custom CUDA Kernel Speedups, Decode Throughput & 1B Pretraining Budget",
        "All measurements on 1× NVIDIA GeForce RTX 5070 Ti (16 GB GDDR7, CUDA 13.2) · 0 compute-sanitizer memcheck errors across custom kernels",
    )

    # Panel A: Custom Blackwell CUDA Kernel Isolated Speedups
    ax0 = fig.add_subplot(gs[0, 0])
    _style_ax(ax0, "x")
    kernels = [
        ("Shrew-16M\nmicro_moe_decode_v2\n(vs eager · 3.64 µs)", 20.36, TEAL),
        ("Shrew-16M\nmicro_moe_decode_v2\n(vs torch.compile)", 15.48, TEAL_LIGHT),
        ("Mantis-Turbo\nCompareLanes B=1\n(1-launch · 20.0 µs)", 11.72, COBALT),
        ("Kestrel-25M\nFiLM-SwiGLU fwd+bwd\n(vs compile · 557 µs)", 3.00, PURPLE),
        ("Loop30\nrmsnorm_gate\n(884 GB/s · 98.6% BW)", 2.39, AMBER),
    ]
    ky = np.arange(len(kernels))[::-1]
    ax0.barh(ky, [k[1] for k in kernels], height=0.58, color=[k[2] for k in kernels], edgecolor="none")
    for yi, (_, sp, _) in zip(ky, kernels):
        ax0.text(sp + 0.45, yi, f"{sp:.2f}×", va="center", ha="left", fontsize=8.8, fontweight="bold", family=MONO, color=INK)
    ax0.set_yticks(ky)
    ax0.set_yticklabels([k[0] for k in kernels], fontsize=8.1, color=INK)
    ax0.set_xlim(0, 24.5)
    ax0.set_xlabel("Isolated Kernel Speedup (×)", fontsize=9.2, color=INK_MED)
    ax0.set_title("Custom Blackwell (sm_120) Kernels", fontsize=10.6, fontweight="bold", loc="left", pad=8)

    # Panel B: Batch-1 Decode Throughput (tok/s on RTX 5070 Ti)
    ax1 = fig.add_subplot(gs[0, 1])
    _style_ax(ax1, "x")
    decodes = [
        ("Kestrel-25M\n(R=12 · CUDA Graph)", 477.8, PURPLE, "2.09 ms/tok"),
        ("Shrew-16M\n(R=6 · v2 kernel)", 192.0, TEAL, "5.21 ms/tok"),
        ("Mantis-Prime\n(C=9 · 50M)", 170.0, COBALT, "12 MiB KV"),
        ("Mantis-Raptor\n(C=6 · 50M)", 165.0, CORAL_SOFT, "12 MiB KV"),
        ("Mantis-Hive\n(C=9 · 50M)", 160.0, AMBER, "14 MiB KV"),
        ("Mantis-Turbo\n(C=12 · 1-launch)", 136.1, TEAL, "1.48× E2E"),
        ("Mantis-Raptor\n(C=9 · 50M)", 123.0, CORAL_SOFT, "12 MiB KV"),
    ]
    dy = np.arange(len(decodes))[::-1]
    ax1.barh(dy, [d[1] for d in decodes], height=0.62, color=[d[2] for d in decodes], alpha=0.92)
    for yi, (_, tps, _, tag) in zip(dy, decodes):
        ax1.text(tps + 10, yi, f"{tps:.0f}", va="center", ha="left", fontsize=8.5, fontweight="bold", family=MONO, color=INK)
        if tps > 250:
            ax1.text(tps - 12, yi, tag, va="center", ha="right", fontsize=7.4, color=BG, fontweight="bold")
    ax1.set_yticks(dy)
    ax1.set_yticklabels([d[0] for d in decodes], fontsize=8.0, color=INK)
    ax1.set_xlim(0, 560)
    ax1.set_xlabel("Batch-1 Decode Throughput (tok/s)", fontsize=9.2, color=INK_MED)
    ax1.set_title("Single-Stream Decode Speed (BF16)", fontsize=10.6, fontweight="bold", loc="left", pad=8)

    # Panel C: 1B Pretraining Wall Time & Peak VRAM (RTX 5070 Ti)
    ax2 = fig.add_subplot(gs[0, 2])
    _style_ax(ax2, "x")
    train_runs = [
        ("Loop30 S1\n(29.4M)", 1.19, "3.26 GiB", SLATE),
        ("Shrew-16M\n(16.6M · R=6)", 1.58, "6.63 GiB", TEAL),
        ("ProbeLoop-50M\n(49.5M S1)", 1.77, "BF16 S1", SLATE_LIGHT),
        ("Gecko-50M\n(49.2M · 2-pass)", 1.88, "426 PF", AMBER),
        ("Kestrel-25M v2\n(25.2M)", 2.58, "6.63 GiB", PURPLE),
        ("Mantis-Turbo v2\n(25.7M)", 3.27, "8.26 GiB", COBALT),
    ]
    ty = np.arange(len(train_runs))[::-1]
    ax2.barh(ty, [t[1] for t in train_runs], height=0.58, color=[t[3] for t in train_runs], alpha=0.93)
    for yi, (_, hrs, vram, _) in zip(ty, train_runs):
        ax2.text(hrs + 0.08, yi, f"{hrs:.2f}h ({vram})", va="center", ha="left", fontsize=8.1, family=MONO, color=INK)
    ax2.set_yticks(ty)
    ax2.set_yticklabels([t[0] for t in train_runs], fontsize=8.4, color=INK)
    ax2.set_xlim(0, 4.95)
    ax2.set_xlabel("Wall Time for 1.0B Tokens (hours)", fontsize=9.2, color=INK_MED)
    ax2.set_title("1B Pretraining Time & Peak VRAM", fontsize=10.6, fontweight="bold", loc="left", pad=8)

    _add_footer(
        fig,
        "Sources: docs/results/mantis_turbo_technical_report.md, docs/results/kestrel25_1b_v2_results.md, docs/model_concepts/shrew16_results.md, "
        "docs/results/gecko50_results.md, and docs/results/mantis50_1b_design_comparison.md.",
    )
    return _save(fig, out_dir, "benchmark_speed_efficiency")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Project Hula benchmark comparison charts.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"), help="Output directory for PNG & SVG charts.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = args.out_dir if args.out_dir.is_absolute() else (repo_root / args.out_dir)

    builders = [
        ("math_lua_leaderboard", build_math_lua_leaderboard),
        ("mantis50_comparison", build_mantis50_comparison),
        ("maze_navigation", build_maze_navigation),
        ("speed_efficiency", build_speed_efficiency),
    ]
    for name, fn in builders:
        png_path, svg_path = fn(repo_root, out_dir)
        print(f"[ok] {name}: {png_path} & {svg_path}")


if __name__ == "__main__":
    main()
