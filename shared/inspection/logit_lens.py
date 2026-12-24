"""Logit Lens, Per-Token Loop Effort, Attention Head Atlas, and Cross-Round Hop Tracing."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from shared.inspection.adapter import ModelAdapter


def _find_edge_token_spans(
    prompt: str,
    offsets: list[tuple[int, int]],
    hop_edges: list[str],
) -> dict[str, list[int]]:
    """Map annotated hop edge substrings, query suffix, and distractor edges onto exact token indices."""
    hop_token_sets: list[list[int]] = []
    hop_union: set[int] = set()
    for edge in hop_edges:
        pos = prompt.find(edge)
        if pos < 0:
            hop_token_sets.append([])
            continue
        end = pos + len(edge)
        idxs = [ti for ti, (s, e) in enumerate(offsets) if e > pos and s < end]
        hop_token_sets.append(idxs)
        hop_union.update(idxs)

    q_start = prompt.rfind("|")
    query_idxs = [ti for ti, (s, e) in enumerate(offsets) if q_start >= 0 and e > q_start]
    query_set = set(query_idxs)
    distractor_idxs = [ti for ti in range(len(offsets)) if ti not in hop_union and ti not in query_set]

    out: dict[str, list[int]] = {f"hop_{i}": idxs for i, idxs in enumerate(hop_token_sets)}
    out["distractors"] = distractor_idxs
    out["query"] = query_idxs
    return out


@torch.no_grad()
def analyze_probes_logit_lens(
    adapter: ModelAdapter,
    tokenizer: Tokenizer,
    probes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run Logit Lens, per-token Loop Effort, Attention Head Atlas, and Cross-Round Hop Tracing on diagnostic probes."""
    dev = adapter.device
    probe_reports: list[dict[str, Any]] = []
    head_accum: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for probe in probes:
        enc = tokenizer.encode(probe["prompt"])
        ids_list = enc.ids
        offsets = enc.offsets
        if not ids_list or len(ids_list) >= adapter.cfg.max_seq_len:
            continue
        tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in ids_list]
        target_ids = tokenizer.encode(probe["target"]).ids
        target_first_id = int(target_ids[0]) if target_ids else -1
        target_tok_str = tokenizer.decode([target_first_id], skip_special_tokens=False) if target_first_id >= 0 else ""

        x = torch.tensor([ids_list], dtype=torch.long, device=dev)
        trace = adapter.trace_forward(x, capture_attn=True)
        t = len(ids_list)

        stage_names: list[str] = []
        final_pos_trace: list[dict[str, Any]] = []
        entropy_grid: list[list[float]] = []  # [n_stages, T]
        stage_probs: list[torch.Tensor] = []  # keep only for loop effort

        for s_name, h in trace.stages:
            stage_names.append(s_name)
            logits = adapter.project_logits(h)[0]  # [T, V]
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log_softmax(logits, dim=-1)
            ent = -(probs * log_probs).sum(dim=-1)  # [T]
            entropy_grid.append([round(float(v), 3) for v in ent.tolist()])
            stage_probs.append(probs)

            last_p = probs[-1]
            top_vals, top_idxs = torch.topk(last_p, k=3)
            top3 = [
                {
                    "tok": tokenizer.decode([int(i)], skip_special_tokens=False),
                    "id": int(i),
                    "prob": round(float(v), 4),
                }
                for v, i in zip(top_vals.tolist(), top_idxs.tolist())
            ]
            t_prob = float(last_p[target_first_id].item()) if target_first_id >= 0 else 0.0
            final_pos_trace.append(
                {
                    "stage": s_name,
                    "target_prob": round(t_prob, 5),
                    "entropy": round(float(ent[-1].item()), 4),
                    "top3": top3,
                }
            )

        # Per-token loop effort: compare first vs last loop checkpoint (or in_end -> out_end for 1-pass)
        if len(trace.loop_stage_indices) >= 2:
            i_start, i_end = trace.loop_stage_indices[0], trace.loop_stage_indices[-1]
        else:
            i_start, i_end = 1, len(trace.stages) - 1
        h_start = trace.stages[i_start][1][0]  # [T, D]
        h_end = trace.stages[i_end][1][0]      # [T, D]
        resid_effort = (h_end - h_start).norm(dim=-1) / h_start.norm(dim=-1).clamp(min=1e-6)

        p_start = stage_probs[i_start].clamp(min=1e-9)
        p_end = stage_probs[i_end].clamp(min=1e-9)
        kl_effort = (p_end * (p_end.log() - p_start.log())).sum(dim=-1)
        top1_flip = (p_end.argmax(dim=-1) != p_start.argmax(dim=-1)).float()

        extra_tok_sigs = {
            k: [round(float(v), 4) for v in vec[0].tolist()]
            for k, vec in trace.token_signals.items()
        }

        # Attention Head Atlas statistics (across all captured layers)
        pos_idx = torch.arange(t, device=dev, dtype=torch.float32)
        dist_mat = (pos_idx.unsqueeze(1) - pos_idx.unsqueeze(0)).clamp(min=0.0)  # [T, T]
        for layer_label, probs_bh in trace.attn_probs.items():
            # probs_bh: [1, Hq, T, T]
            p = probs_bh[0].clamp(min=1e-9)  # [Hq, T, T]
            ent_h = -(p * p.log()).sum(dim=-1).mean(dim=-1)  # [Hq]
            dist_h = (p * dist_mat.unsqueeze(0)).sum(dim=-1).mean(dim=-1)  # [Hq]
            bos_h = p[:, :, 0].mean(dim=-1)  # [Hq]
            diag_idx = torch.arange(t, device=dev)
            self_h = p[:, diag_idx, diag_idx].mean(dim=-1)  # [Hq]
            for h_idx in range(p.shape[0]):
                hkey = f"{layer_label}:h{h_idx}"
                head_accum[hkey]["entropy"].append(float(ent_h[h_idx].item()))
                head_accum[hkey]["distance"].append(float(dist_h[h_idx].item()))
                head_accum[hkey]["bos_sink"].append(float(bos_h[h_idx].item()))
                head_accum[hkey]["self_attend"].append(float(self_h[h_idx].item()))

        # Cross-Round Hop Tracer for multi-hop pointer/edit prompts
        hop_trace: dict[str, Any] | None = None
        if "hop_edges" in probe:
            spans = _find_edge_token_spans(probe["prompt"], offsets, probe["hop_edges"])
            # Group core attention layers by pass/round tag (e.g. "p1","p2" for loop30 or "r1".."r4" for probeloop50)
            round_groups: dict[str, list[torch.Tensor]] = defaultdict(list)
            for layer_label, probs_bh in trace.attn_probs.items():
                if layer_label.startswith("in") or layer_label.startswith("out"):
                    continue
                if "_p" in layer_label:
                    tag = "p" + layer_label.split("_p")[1]
                elif layer_label.startswith("r") and "_c" in layer_label:
                    tag = layer_label.split("_c")[0]
                else:
                    tag = layer_label
                # Attention from final '=' token (t-1) across all heads: [Hq, T]
                round_groups[tag].append(probs_bh[0, :, -1, :])

            span_names = list(spans.keys())
            mean_matrix: dict[str, dict[str, float]] = {}
            max_head_matrix: dict[str, dict[str, float]] = {}
            for tag in sorted(round_groups.keys()):
                # Stack all layers*heads in this round: [L*Hq, T]
                all_heads = torch.cat(round_groups[tag], dim=0)
                mean_row: dict[str, float] = {}
                max_row: dict[str, float] = {}
                for sname in span_names:
                    idxs = spans[sname]
                    if not idxs:
                        mean_row[sname] = 0.0
                        max_row[sname] = 0.0
                    else:
                        mass_per_head = all_heads[:, idxs].sum(dim=-1)  # [L*Hq]
                        mean_row[sname] = round(float(mass_per_head.mean().item()), 4)
                        max_row[sname] = round(float(mass_per_head.max().item()), 4)
                mean_matrix[tag] = mean_row
                max_head_matrix[tag] = max_row

            hop_trace = {
                "spans": span_names,
                "rounds": sorted(round_groups.keys()),
                "mean_mass": mean_matrix,
                "max_head_mass": max_head_matrix,
            }

        probe_reports.append(
            {
                "id": probe["id"],
                "domain": probe["domain"],
                "prompt": probe["prompt"],
                "target": probe["target"],
                "target_tok": target_tok_str,
                "tokens": tok_strs,
                "stage_names": stage_names,
                "loop_stage_names": [stage_names[i] for i in trace.loop_stage_indices],
                "final_pos_trace": final_pos_trace,
                "entropy_grid": entropy_grid,
                "loop_effort": {
                    "from_stage": stage_names[i_start],
                    "to_stage": stage_names[i_end],
                    "resid_rel": [round(float(v), 4) for v in resid_effort.tolist()],
                    "kl": [round(float(v), 4) for v in kl_effort.tolist()],
                    "top1_flip_frac": round(float(top1_flip.mean().item()), 4),
                    "final_tok_correct": int(final_pos_trace[-1]["top3"][0]["id"] == target_first_id),
                },
                "token_signals": extra_tok_sigs,
                "hop_trace": hop_trace,
            }
        )

    # Finalize Head Atlas summary
    head_atlas: list[dict[str, Any]] = []
    for hkey in sorted(head_accum.keys()):
        layer_label, h_str = hkey.split(":h")
        stats = head_accum[hkey]
        head_atlas.append(
            {
                "layer": layer_label,
                "head": int(h_str),
                "entropy": round(sum(stats["entropy"]) / len(stats["entropy"]), 4),
                "distance": round(sum(stats["distance"]) / len(stats["distance"]), 3),
                "bos_sink": round(sum(stats["bos_sink"]) / len(stats["bos_sink"]), 4),
                "self_attend": round(sum(stats["self_attend"]) / len(stats["self_attend"]), 4),
            }
        )

    return {
        "probes": probe_reports,
        "head_atlas": head_atlas,
    }
