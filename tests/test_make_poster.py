"""Unit tests for scripts/make_poster.py data loading, matched-loss ratios, and rendering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.make_poster import compute_matched_loss_ratio, load_run, render_poster


def _make_fake_run(
    run_dir: Path,
    *,
    arch: str,
    params: int,
    total_flops: float,
    final_val: float,
    n_steps: int = 80,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({"arch": arch, "params": params, "model_config": {"vocab_size": 8192}}),
        encoding="utf-8",
    )
    lines = []
    for i in range(1, n_steps + 1):
        frac = i / n_steps
        tok = frac * 1e9
        fl = frac * total_flops
        tloss = final_val + 1.8 * np.exp(-4.5 * frac) + 0.06 * np.sin(i * 1.7)
        rec = {
            "step": i * 10,
            "tokens_seen": tok,
            "cumulative_flops": fl,
            "train_loss": float(tloss),
            "train_loss_ema": float(final_val + 1.8 * np.exp(-4.5 * frac)),
            "grad_norm": float(0.25 + 0.3 * np.exp(-3.0 * frac) + 0.04 * abs(np.cos(i))),
        }
        if i % 8 == 0 or i == n_steps:
            v = final_val + 1.4 * np.exp(-4.2 * frac)
            rec["val_loss"] = float(v + 0.4)
            rec["val_loss_code"] = float(v)
            rec["val_loss_prose"] = float(v + 1.1)
        lines.append(json.dumps(rec))
    (run_dir / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir


def test_matched_loss_ratio_and_poster_render(tmp_path: Path):
    hero_dir = _make_fake_run(tmp_path / "trapdoor24_1B", arch="trapdoor24", params=24_833_704, total_flops=3.1e17, final_val=1.40)
    base_dir = _make_fake_run(tmp_path / "shrew16_1B", arch="shrew16", params=16_617_216, total_flops=2.0e17, final_val=1.62)
    big_dir = _make_fake_run(tmp_path / "stage1_warmstart", arch="probeloop50", params=49_491_200, total_flops=4.2e17, final_val=1.48)

    hero = load_run(hero_dir)
    base = load_run(base_dir)
    big = load_run(big_dir)

    ratio_big = compute_matched_loss_ratio(hero, big, "val_loss_code", "nats")
    assert ratio_big is not None and ratio_big > 1.2

    out_png = tmp_path / "poster.png"
    written = render_poster(hero, [base, big], out_path=out_png, metric="val_loss_code", unit="bpb", dpi=120)
    assert out_png.exists() and out_png.stat().st_size > 20_000
    assert out_png.with_suffix(".svg").exists()
    assert len(written) == 2
