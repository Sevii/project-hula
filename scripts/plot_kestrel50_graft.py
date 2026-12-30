"""Validate and plot the paired Kestrel-50M Modal comparison artifact."""

import argparse
import json
import math
from pathlib import Path


def paired_points(report):
    a, b = (report["curves"][arm] for arm in ("S", "Q"))
    expected = report["manifest"]["milestones"]
    if set(a) != set(b) or set(a) != set(expected):
        raise ValueError("Incomplete curves")
    points = []
    for key in sorted(a, key=int):
        x, y = a[key], b[key]
        if (
            x["trace"] != y["trace"]
            or x["positions"] != expected[key]
            or y["positions"] != expected[key]
        ):
            raise ValueError("Unpaired observations")
        if key == "1":
            continue
        points.append((x["positions"] / 1e6, x["bpb"], y["bpb"]))
    for arm in ("S", "Q"):
        for cohort in ("all", "reserved"):
            stats = report["arms"][arm]["scores"][cohort]
            docs = report["docs"][cohort]
            if len(docs) != len(stats["bits"]) or not math.isclose(
                sum(stats["bits"]) / sum(d["bytes"] for d in docs),
                stats["bpb"],
                abs_tol=1e-10,
            ):
                raise ValueError("Inconsistent per-document counts")
        if (
            abs(
                report["arms"][arm]["scores"]["all"]["bpb"]
                - report["curves"][arm]["5952"]["bpb"]
            )
            > 0.0002
        ):
            raise ValueError("Scoring disagrees with last training observation")
    return points


def plot(points, target):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink = "#142F47"
    blue = "#206495"
    green = "#007D6E"
    muted = "#52697B"
    fig, (loss, delta) = plt.subplots(
        2, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.7, 1]}
    )
    fig.subplots_adjust(top=0.78, bottom=0.13, left=0.11, right=0.96, hspace=0.32)
    fig.text(
        0.11,
        0.921,
        "Kestrel-50M   /   Qwen initialization",
        color=ink,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.11,
        0.872,
        "Held-out bits per byte at 12 cycles   ·   74,643 scored bytes   ·   Seed 1730",
        color=muted,
        fontsize=11,
    )
    x, s, q = zip(*points[1:], strict=True)
    for ax in (loss, delta):
        ax.set_xlim(22, 309)
        ax.axvspan(240, 309, color="#F0F4F6", lw=0, zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=muted, pad=6)
        ax.grid(axis="y", color="#DBE5EA", lw=0.8)
        ax.set_axisbelow(True)
    loss.plot(x, s, "o-", color=blue, lw=2.4, ms=6, label="Scratch")
    loss.plot(x, q, "D-", color=green, lw=2.2, ms=5, label="Qwen graft")
    loss.set_title(
        "Bits per byte   /   lower is better",
        loc="left",
        size=11,
        color=ink,
        weight="bold",
        pad=12,
    )
    loss.legend(
        loc="lower left",
        bbox_to_anchor=(0.48, 1.005),
        ncol=2,
        frameon=False,
        labelcolor=ink,
    )
    loss.text(
        0.985, 0.92, "Cooldown", transform=loss.transAxes, ha="right", color=muted
    )
    diff = [100 * (1 - b / a) for a, b in zip(s, q, strict=True)]
    delta.axhline(0, color=muted, lw=1)
    delta.plot(x, diff, "o-", color=ink, lw=2, ms=5)
    delta.fill_between(x, 0, diff, color=green, alpha=0.09)
    delta.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    delta.set_title(
        "Relative BPB gain   /   positive favors Qwen",
        loc="left",
        size=11,
        color=ink,
        weight="bold",
        pad=10,
    )
    delta.set_xticks([round(p) for p in x])
    delta.set_xlabel("Training positions (millions)", labelpad=10, color=muted)
    _, a, b = points[0]
    fig.text(
        0.11,
        0.02,
        f"Before training   ·   Scratch {a:.4f} BPB    /    Qwen {b:.4f} BPB",
        fontsize=9,
        color=muted,
    )
    fig.savefig(target, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(paired_points(json.loads(args.comparison.read_text())), args.output)
