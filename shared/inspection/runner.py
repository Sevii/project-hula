"""Model-agnostic CLI runner for Project Hula's X-Ray inspection suite (quick / deep).

Examples:
  uv run python -m shared.inspection.runner \
    --ckpt runs/probeloop50/stage2a_probeloop50/ckpt_final.pt \
    --base-ckpt runs/probeloop50/stage1_warmstart/ckpt_final.pt \
    --data-dir ~/Projects/trainingdata/probeloop50_shards \
    --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
    --tier quick --export-html
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.data import MultiDomainDataLoader
from shared.inspection.adapter import ModelAdapter
from shared.inspection.dead_units import analyze_dead_units
from shared.inspection.html_export import write_standalone_html
from shared.inspection.logit_lens import analyze_probes_logit_lens
from shared.inspection.probes import get_diagnostic_probes
from shared.inspection.spectral import (
    analyze_activation_pca,
    analyze_core_jacobian,
    analyze_weight_spectra,
)


def run_inspection(
    ckpt_path: Path,
    tokenizer_path: Path,
    data_dir: Path | None = None,
    base_ckpt_path: Path | None = None,
    tier: str = "quick",
    device_str: str = "cuda",
    output_dir: Path | None = None,
    export_html: bool = True,
    val_seq_len: int = 512,
) -> dict[str, Any]:
    """Run quick or deep inspection on any native Project Hula checkpoint."""
    t0 = time.perf_counter()
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    model, ckpt = load_model_from_ckpt(ckpt_path, device)
    adapter = ModelAdapter(model)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    base_sd = None
    if base_ckpt_path is not None and base_ckpt_path.exists():
        base_sd = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]

    deep = tier == "deep"
    probes = get_diagnostic_probes()

    # Build validation batches for dead-unit Taylor scoring, pruning curve, and activation PCA
    val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if data_dir is not None and data_dir.exists():
        # Detect available domains cleanly (supports 3-domain v1 and 4-domain v2)
        domains = [d for d in ("prose", "science", "code", "synth") if (data_dir / d).exists()]
        if domains:
            weights = {d: 1.0 / len(domains) for d in domains}
            seq_l = min(val_seq_len, model.cfg.max_seq_len)
            dl = MultiDomainDataLoader(data_dir, seq_len=seq_l, micro_batch_size=1, weights=weights, split="val")
            per_dom = 4 if deep else 2
            for d in domains:
                val_batches.extend(dl.domain_val_batches(d, num_batches=per_dom, batch_size=1, device=device))

    # Fallback: construct synthetic token batches from the frozen diagnostic probes if no shard dir provided
    if not val_batches:
        for p in probes[: (8 if deep else 4)]:
            ids = tokenizer.encode(p["prompt"] + p["target"]).ids
            if len(ids) >= 8:
                t_ids = torch.tensor([ids], dtype=torch.long, device=device)
                val_batches.append((t_ids[:, :-1], t_ids[:, 1:]))

    print(f"[inspect] {adapter.arch} ({model.cfg.mode}) tier={tier} on {device} | batches={len(val_batches)}", flush=True)

    # 1. Logit lens, loop effort, attention atlas, cross-round hop tracing
    logit_lens_res = analyze_probes_logit_lens(adapter, tokenizer, probes)

    # 2. Dead neurons, dead heads, Taylor importance (+ verified pruning & head knockout in deep)
    dead_res = analyze_dead_units(
        adapter,
        val_batches,
        run_pruning_curve=deep,
        run_head_knockout=deep,
    )

    # 3. Weight SVD (+ ΔW if base ckpt given, + OV/QK in deep)
    spectral_res = analyze_weight_spectra(adapter, base_state_dict=base_sd, include_ov_qk=deep)

    # 4. Activation PCA across stages & loop iterations
    pca_inputs = [x for x, _ in val_batches[: (8 if deep else 4)]]
    pca_res = analyze_activation_pca(adapter, pca_inputs)

    # 5. Exact Core Jacobian J_F(h) eigenvalues + ProbeLoop probe alignment
    jac_probes = [
        torch.tensor([tokenizer.encode(p["prompt"]).ids], dtype=torch.long, device=device)
        for p in probes[: (4 if deep else 2)]
        if len(tokenizer.encode(p["prompt"]).ids) >= 4
    ]
    jac_res = analyze_core_jacobian(adapter, jac_probes, positions_per_seq=(2 if deep else 1))

    # 6. Submodule / bypass attribution (e.g. ProbeLoop U slice attribution or Loop30 gates)
    attr_x = jac_probes[0] if jac_probes else val_batches[0][0][:1, :128]
    attr_res = adapter.submodule_attribution(attr_x)

    elapsed = time.perf_counter() - t0
    step = int(ckpt.get("step", 0))
    report: dict[str, Any] = {
        "meta": {
            "ts": time.time(),
            "arch": adapter.arch,
            "mode": str(model.cfg.mode),
            "param_count": int(model.count_parameters()),
            "ckpt": str(ckpt_path),
            "base_ckpt": str(base_ckpt_path) if base_ckpt_path is not None else None,
            "step": step,
            "tokens_seen": int(ckpt.get("tokens_seen", 0)),
            "tier": tier,
            "device": str(device),
            "elapsed_s": elapsed,
        },
        "dead_units": dead_res,
        "spectral": spectral_res,
        "activation_pca": pca_res,
        "jacobian": jac_res,
        "logit_lens": logit_lens_res,
        "submodule_attribution": attr_res,
    }

    out_root = output_dir if output_dir is not None else (ckpt_path.parent / "inspect" / str(step) / tier)
    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "report.json"
    report_path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    if export_html:
        write_standalone_html(report, out_root / "report.html")

    du = dead_res["totals"]
    print(
        f"[inspect] Done in {elapsed:.1f}s -> {report_path}\n"
        f"  MLP dead={du['mlp_dead']}/{du['mlp_neurons']} ({du['mlp_dead_frac']*100:.1f}%), "
        f"low-Taylor={du['mlp_low_importance_frac']*100:.1f}% | "
        f"Jacobian rho={jac_res['mean_spectral_radius']:.3f} "
        f"(expansive={jac_res['mean_expansive_frac']*100:.1f}%, contractive={jac_res['mean_contractive_frac']*100:.1f}%)",
        flush=True,
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Project Hula Model X-Ray & Inspection Suite")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--base-ckpt", type=Path, default=None, help="Optional Stage-1 checkpoint for ΔW SVD")
    p.add_argument("--tier", default="quick", choices=("quick", "deep"))
    p.add_argument("--val-seq-len", type=int, default=512, help="Sequence length for Taylor/PCA batches")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--no-html", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    run_inspection(
        ckpt_path=args.ckpt,
        tokenizer_path=args.tokenizer,
        data_dir=args.data_dir,
        base_ckpt_path=args.base_ckpt,
        tier=args.tier,
        device_str=args.device,
        output_dir=args.output,
        export_html=not args.no_html,
        val_seq_len=args.val_seq_len,
    )


if __name__ == "__main__":
    main()
