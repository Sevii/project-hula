"""Leakage-free full-episode DFS rollout + wall-recovery corpus and Mantis-Turbo continuation trainer.

Strictly holds out:
  - All 5 Tiny MazeEval base layouts (all 8 dihedral symmetries)
  - All 24 demo A/B layouts (all 8 symmetries)
  - All 6,500 layout pairs in `pilot/boards.jsonl` (train/val/long/control)
  - The first 128 deterministic `fresh()` evaluation episodes
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from random import Random

import torch
from tokenizers import Tokenizer

from models.trapdoor24.icot import _sample_r_burrow
from scripts.loop_fuel.schema import check, digest, sides
from shared.evaluation import maze
from shared.evaluation.maze import DIRECTIONS, VISIT_LIMIT, move
from shared.evaluation.maze.runner import prompt
from shared.optim import ModelEMA, save_checkpoint

from . import TOKENIZER, TOKENIZER_SHA
from .corpus import load
from .evaluate import fresh
from .layouts import layout_id, pack, reserved
from .observations import direction
from .schedule import SEED, direct
from .train import _is_mantis, batch, draw, initialize, inputs, update

ROLLOUT_SEED = 20261227


def visible_goal_direction(goal, pos, view) -> str | None:
    """Return direction d if goal lies along an open straight ray from pos."""
    for d, dist in view.items():
        if not dist:
            continue
        q = pos
        for _ in range(dist):
            q = move(q, d)
            if q == goal:
                return d
    return None


def dfs_goal_policy(goal, history, choices=tuple(DIRECTIONS)):
    """Purely observable DFS + visible-goal policy (tolerant of prior wall hits and detours).

    1. Move straight toward a visible goal if one lies in the current open ray.
    2. Otherwise move to the first unvisited open neighbor (canonical N, E, S, W order).
    3. Otherwise backtrack to the first-entry parent cell of the current position.
    """
    current = history[-1]
    pos = current["position"]
    view = current["view"]

    vis_d = visible_goal_direction(goal, pos, view)
    if vis_d is not None and vis_d in choices:
        return vis_d, "rollout_visible"

    visited = {t["position"] for t in history}
    open_dirs = [d for d in choices if view[d] > 0]
    check(bool(open_dirs), "no legal exits")

    unvisited = [d for d in open_dirs if move(pos, d) not in visited]
    if unvisited:
        kind = "rollout_forced" if len(open_dirs) == 1 else "rollout_explore"
        return unvisited[0], kind

    # Backtrack to the cell from which `pos` was FIRST entered (skipping any stationary wall hits).
    first_idx = next(i for i, t in enumerate(history) if t["position"] == pos)
    parent = None
    for j in range(first_idx - 1, -1, -1):
        if history[j]["position"] != pos:
            parent = history[j]["position"]
            break
    if parent is not None:
        back_d = direction(pos, parent)
        if back_d in open_dirs:
            return back_d, "rollout_backtrack"

    # Fallback if a detour somehow started at root with all neighbors already visited
    return open_dirs[0], "rollout_backtrack"


def collect_excluded_layouts(pilot_folder: Path, fresh_holdout: int = 128) -> set[str]:
    """Union of Tiny MazeEval, demo boards, all pilot boards, and first `fresh_holdout` fresh boards."""
    excluded = set(reserved()[0])
    with (pilot_folder / "boards.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            excluded.update(layout_id(b[0]) for b in row["boards"])
    for b in fresh(pilot_folder, fresh_holdout):
        excluded.add(layout_id(pack(b, "")[0]))
    return excluded


def generate_episode_rows(
    board: maze.Maze,
    rng: Random,
    tok: Tokenizer,
    *,
    inject_perturbation: bool = False,
    max_tokens: int = 980,
) -> list[dict]:
    """Roll out a full episode on `board` from t=0 to goal, optionally injecting 1 wall hit or detour."""
    pos = board.start
    visits = Counter([pos])
    history: list[dict] = []
    rows: list[dict] = []
    budget = 2 * board.size**2
    perturbed = False
    perturb_turn = rng.randint(0, max(0, min(8, board.size * 2))) if inject_perturbation else -1

    for turn_idx in range(budget):
        view = board.view(pos)
        history.append({"position": pos, "view": view})
        text = prompt(board.goal, history)
        n_tok = len(tok.encode(text, add_special_tokens=False).ids)
        if n_tok > max_tokens:
            break

        opt_action, kind = dfs_goal_policy(board.goal, history)
        prev_was_wall = (
            len(history) >= 2
            and history[-2]["position"] == pos
            and history[-2]["view"][history[-2]["action"]] == 0
        )
        row_kind = "rollout_wall_recovery" if prev_was_wall else kind
        rows.append(
            {
                "prompt": text,
                "answer": opt_action,
                "kind": row_kind,
                "size": board.size,
                "turn": turn_idx,
            }
        )

        # Choose the executed action for the rollout (normally optimal; occasionally inject 1 wall hit
        # or 1 alternate legal open exit so subsequent turns teach recovery from off-policy prefixes).
        exec_action = opt_action
        if inject_perturbation and (not perturbed) and turn_idx >= perturb_turn:
            blocked = [d for d in DIRECTIONS if view[d] == 0]
            alt_unvisited = [
                d
                for d in DIRECTIONS
                if view[d] > 0
                and d != opt_action
                and move(pos, d) not in {t["position"] for t in history}
            ]
            if blocked and rng.random() < 0.65:
                exec_action = rng.choice(blocked)
                perturbed = True
            elif alt_unvisited:
                exec_action = rng.choice(alt_unvisited)
                perturbed = True

        history[-1]["action"] = exec_action
        if view[exec_action] > 0:
            pos = move(pos, exec_action)
        visits[pos] += 1
        if pos == board.goal or visits[pos] >= VISIT_LIMIT:
            break

    return rows


def build_rollout_corpus(
    pilot_folder: Path,
    out_dir: Path,
    *,
    target_rows: int = 16_000,
    seed: int = ROLLOUT_SEED,
    fresh_holdout: int = 128,
) -> dict:
    """Build an audited, leakage-free full-episode DFS rollout corpus."""
    check(digest(TOKENIZER) == TOKENIZER_SHA, "wrong tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    excluded = collect_excluded_layouts(pilot_folder, fresh_holdout=fresh_holdout)
    seen_new: set[str] = set()
    rng = Random(seed)

    # Size mix matches Tiny MazeEval (2,3,4) and fresh() (4,5,6)
    size_pool = [2] * 5 + [3] * 15 + [4] * 30 + [5] * 25 + [6] * 25
    board_seed = 200_000
    all_rows: list[dict] = []
    kind_counts: Counter[str] = Counter()
    size_counts: Counter[int] = Counter()
    n_boards = 0

    while len(all_rows) < target_rows:
        size = rng.choice(size_pool)
        rotation = rng.randrange(4)
        board_seed += 1
        board = maze.generate(size, board_seed, rotation)
        key = layout_id(pack(board, "")[0])
        if key in excluded or key in seen_new:
            continue
        seen_new.add(key)
        ep_rows = generate_episode_rows(
            board, rng, tok, inject_perturbation=(rng.random() < 0.30)
        )
        if not ep_rows:
            continue
        n_boards += 1
        for row in ep_rows:
            row["board_key"] = key
            all_rows.append(row)
            kind_counts[row["kind"]] += 1
            size_counts[row["size"]] += 1
            if len(all_rows) >= target_rows:
                break

    # Final independent zero-overlap verification
    check(not (seen_new & excluded), "LEAKAGE DETECTED in rollout corpus!")
    rng.shuffle(all_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_rollouts.jsonl"
    with train_path.open("w") as f:
        for row in all_rows:
            print(json.dumps(row), file=f)

    manifest = {
        "seed": seed,
        "target_rows": target_rows,
        "rows": len(all_rows),
        "distinct_boards": n_boards,
        "excluded_layouts": len(excluded),
        "fresh_holdout": fresh_holdout,
        "overlaps_with_excluded": len(seen_new & excluded),
        "kinds": dict(sorted(kind_counts.items())),
        "sizes": {str(k): v for k, v in sorted(size_counts.items())},
        "tokenizer_sha256": TOKENIZER_SHA,
        "pilot_manifest_sha256": digest(pilot_folder / "manifest.json"),
        "train_rollouts_sha256": digest(train_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_hard_fork_corpus(
    pilot_folder: Path,
    out_dir: Path,
    *,
    target_rows: int = 12_000,
    seed: int = ROLLOUT_SEED + 100,
    fresh_holdout: int = 128,
    extra_exclude_jsonl: Path | None = None,
) -> dict:
    """Build a leakage-free dataset oversampling hard multi-visit junction turns:
      - 40% hard_exhausted_fork: 3rd/4th visit to a degree>=3 fork where all child branches are
        exhausted and the model must backtrack to the first-entry parent.
      - 30% hard_remaining_branch: 2nd/3rd visit to a degree>=3 fork where >=1 child branch was
        cleared and >=1 unvisited side-branch still remains (must NOT backtrack early).
      - 30% general_episode: regular DFS explore / visible-goal / forced / wall-recovery turns.
    """
    check(digest(TOKENIZER) == TOKENIZER_SHA, "wrong tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    excluded = collect_excluded_layouts(pilot_folder, fresh_holdout=fresh_holdout)
    if extra_exclude_jsonl and extra_exclude_jsonl.is_file():
        for line in extra_exclude_jsonl.read_text().splitlines():
            if line.strip():
                k = json.loads(line).get("board_key")
                if k:
                    excluded.add(k)

    quotas = {
        "hard_exhausted_fork": int(round(0.40 * target_rows)),
        "hard_remaining_branch": int(round(0.30 * target_rows)),
        "general_episode": target_rows
        - int(round(0.40 * target_rows))
        - int(round(0.30 * target_rows)),
    }
    buckets: dict[str, list[dict]] = {k: [] for k in quotas}
    seen_new: set[str] = set()
    rng = Random(seed)
    size_pool = [3] * 10 + [4] * 35 + [5] * 30 + [6] * 25
    board_seed = 500_000
    n_boards = 0
    size_counts: Counter[int] = Counter()

    def _done() -> bool:
        return all(len(buckets[k]) >= quotas[k] for k in quotas)

    while not _done():
        size = rng.choice(size_pool)
        rotation = rng.randrange(4)
        board_seed += 1
        board = maze.generate(size, board_seed, rotation)
        key = layout_id(pack(board, "")[0])
        if key in excluded or key in seen_new:
            continue
        seen_new.add(key)

        pos = board.start
        visits = Counter([pos])
        history: list[dict] = []
        used_board = False
        budget = 2 * board.size**2
        inject_wall = rng.random() < 0.20
        wall_done = False
        wall_turn = rng.randint(0, max(0, min(8, board.size * 2))) if inject_wall else -1

        for turn_idx in range(budget):
            view = board.view(pos)
            history.append({"position": pos, "view": view})
            text = prompt(board.goal, history)
            if len(tok.encode(text, add_special_tokens=False).ids) > 980:
                break

            opt_action, base_kind = dfs_goal_policy(board.goal, history)
            open_dirs = [d for d in DIRECTIONS if view[d] > 0]
            visited_set = {t["position"] for t in history}
            unvisited = [d for d in open_dirs if move(pos, d) not in visited_set]
            prior_visits_here = sum(1 for t in history[:-1] if t["position"] == pos)

            # Classify into our 3 balanced target buckets
            if (
                base_kind == "rollout_backtrack"
                and len(open_dirs) >= 3
                and prior_visits_here >= 2
                and not unvisited
            ):
                bname = "hard_exhausted_fork"
            elif (
                base_kind == "rollout_explore"
                and len(open_dirs) >= 3
                and prior_visits_here >= 1
                and bool(unvisited)
            ):
                bname = "hard_remaining_branch"
            else:
                bname = "general_episode"

            if len(buckets[bname]) < quotas[bname]:
                buckets[bname].append(
                    {
                        "prompt": text,
                        "answer": opt_action,
                        "kind": bname,
                        "base_kind": base_kind,
                        "size": board.size,
                        "turn": turn_idx,
                        "prior_visits_here": prior_visits_here,
                        "board_key": key,
                    }
                )
                size_counts[board.size] += 1
                used_board = True

            exec_action = opt_action
            if inject_wall and (not wall_done) and turn_idx >= wall_turn:
                blocked = [d for d in DIRECTIONS if view[d] == 0]
                if blocked:
                    exec_action = rng.choice(blocked)
                    wall_done = True
            history[-1]["action"] = exec_action
            if view[exec_action] > 0:
                pos = move(pos, exec_action)
            visits[pos] += 1
            if pos == board.goal or visits[pos] >= VISIT_LIMIT:
                break

        if used_board:
            n_boards += 1

    check(not (seen_new & excluded), "LEAKAGE DETECTED in hard-fork corpus!")
    all_rows = [r for k in quotas for r in buckets[k]]
    rng.shuffle(all_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_rollouts.jsonl"
    with train_path.open("w") as f:
        for row in all_rows:
            print(json.dumps(row), file=f)

    manifest = {
        "mode": "hard_fork_mining",
        "seed": seed,
        "target_rows": target_rows,
        "rows": len(all_rows),
        "distinct_boards": n_boards,
        "excluded_layouts": len(excluded),
        "fresh_holdout": fresh_holdout,
        "overlaps_with_excluded": len(seen_new & excluded),
        "kinds": {k: len(buckets[k]) for k in sorted(buckets)},
        "sizes": {str(k): v for k, v in sorted(size_counts.items())},
        "tokenizer_sha256": TOKENIZER_SHA,
        "pilot_manifest_sha256": digest(pilot_folder / "manifest.json"),
        "train_rollouts_sha256": digest(train_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train_rollout(
    pilot_folder: Path,
    rollout_dir: Path,
    ckpt: Path,
    release_root: Path,
    shards: Path,
    out_dir: Path,
    *,
    steps: int = 1000,
    kernels: str = "custom",
    lr_scale: float = 0.6,
    rollout_frac: float = 0.5,
) -> dict:
    """Continue from `ckpt` mixing full-episode DFS rollouts + counterfactual twins + Stage 2 & pretrain replay."""
    check(torch.cuda.is_available(), "rollout training requires CUDA")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    ckpt = Path(ckpt)
    initial_sha = digest(ckpt)
    model, tok, opt = initialize(ckpt, device, kernels=kernels)
    is_mantis = _is_mantis(model)
    arch = getattr(model, "ARCH", "trapdoor24")
    source, replay = inputs(release_root, shards, tok)

    # Load full-episode rollouts + pilot counterfactual twins
    rollout_rows = [
        (r["prompt"], [], r["answer"], 0)
        for line in (rollout_dir / "train_rollouts.jsonl").read_text().splitlines()
        if line.strip()
        for r in (json.loads(line),)
    ]
    twin_groups = load(pilot_folder, "train")
    twin_rows = [
        (s["prompt"], s["trace"], s["answer"], len(s["trace"]))
        for g in twin_groups
        for s in sides(g)
    ]
    check(len(rollout_rows) >= 2000 and len(twin_rows) == 12000, "unexpected maze corpus sizes")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": model.cfg.to_dict(),
        "train": {
            "arch": arch,
            "kernels": kernels,
            "arm": "rollout_mix",
            "seed": ROLLOUT_SEED,
            "steps": steps,
            "lr_scale": lr_scale,
            "rollout_frac": rollout_frac,
            "tokenizer_sha256": TOKENIZER_SHA,
            "initial_ckpt": str(ckpt),
            "initial": initial_sha,
            "pilot_corpus": digest(pilot_folder / "manifest.json"),
            "rollout_corpus": digest(rollout_dir / "manifest.json"),
            "release": digest(release_root / "manifest.json"),
            "replay": str(shards),
        },
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    rng = Random(ROLLOUT_SEED + 19)
    depth_rng = Random(ROLLOUT_SEED + 77)
    r_idx = 0
    t_idx = 0
    rng.shuffle(rollout_rows)
    rng.shuffle(twin_rows)

    def next_rollout_batch(n: int = 20):
        nonlocal r_idx
        if r_idx + n > len(rollout_rows):
            rng.shuffle(rollout_rows)
            r_idx = 0
        out_items = rollout_rows[r_idx : r_idx + n]
        r_idx += n
        return out_items

    def next_twin_batch(n: int = 20):
        nonlocal t_idx
        if t_idx + n > len(twin_rows):
            rng.shuffle(twin_rows)
            t_idx = 0
        out_items = twin_rows[t_idx : t_idx + n]
        t_idx += n
        return out_items

    ema_start = int(0.75 * steps)
    ema = None
    total = Counter()
    start = time.monotonic()

    with (out / "updates.jsonl").open("w") as log:
        for step in range(steps):
            if step == ema_start:
                ema = ModelEMA(model)
            r = _sample_r_burrow(
                step, int(0.25 * steps), ema_start, depth_rng, allow_r20=True, is_mantis=is_mantis
            )

            # 2 Stage 2 release_v1 batches + 1 Maze batch (rollout or twin) + 1 5-domain replay batch
            use_rollout = (step % 2 == 0) if rollout_frac == 0.5 else (rng.random() < rollout_frac)
            maze_items = next_rollout_batch(20) if use_rollout else next_twin_batch(20)
            maze_tag = "rollout" if use_rollout else "twin"
            rows = [draw(source), draw(source), maze_items]

            batches = [batch(tok, items, device) for items in rows]
            x, y, w, v, intra, domain = replay.next_microbatch(device)
            batches.append((x, y, w, v, intra, int((x != tok.token_to_id("<|pad|>")).sum())))

            # Apply lr_scale smoothly via cosine LR inside update, scaling base LRs
            metrics = _update_scaled(model, opt, step, steps, r, batches, lr_scale=lr_scale)
            if ema:
                ema.update(model)

            flops_kw = {"cycles": r} if is_mantis else {"r_burrow": r}
            total.update(
                inputs=sum(b[-1] for b in batches),
                padded=sum(b[0].numel() for b in batches),
                flops=sum(
                    model.cfg.training_flops_per_token(b[0].shape[1], **flops_kw) * b[0].numel()
                    for b in batches
                ),
            )
            count = step + 1
            print(
                json.dumps(
                    {
                        "step": count,
                        "r": r,
                        "maze_batch": maze_tag,
                        "replay": domain,
                        "seconds": time.monotonic() - start,
                        "totals": total,
                        **metrics,
                    }
                ),
                file=log,
                flush=True,
            )
            if count % 50 == 0:
                print(count, maze_tag, metrics, total["inputs"], flush=True)
            if count in (ema_start, steps):
                save_checkpoint(
                    out / f"step{count}.pt",
                    model,
                    opt,
                    cfg,
                    count,
                    total["padded"],
                    total["flops"],
                    arch=arch,
                    extra_payload={"tokenizer_sha256": TOKENIZER_SHA},
                )

    with ema.apply_to(model):
        save_checkpoint(
            out / "ckpt_final_ema.pt",
            model,
            opt,
            cfg,
            steps,
            total["padded"],
            total["flops"],
            arch=arch,
            extra_payload={"is_ema": True, "tokenizer_sha256": TOKENIZER_SHA},
        )
    summary = {
        "run": str(out),
        "arch": arch,
        "arm": "rollout_mix",
        "kernels": kernels,
        "steps": steps,
        "lr_scale": lr_scale,
        "seconds": time.monotonic() - start,
        "tokens": total["inputs"],
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        "final_ema_ckpt": str(out / "ckpt_final_ema.pt"),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _update_scaled(model, opt, step: int, total_steps: int, r: int, batches, *, lr_scale: float):
    import math
    from shared.optim import cosine_lr_at_step, weighted_cross_entropy_sum_and_z_loss

    lr = cosine_lr_at_step(step, min(50, max(1, total_steps // 10)), total_steps, 1.0, 0.05) * lr_scale
    opt.set_lrs(adam_lr=lr * 1e-4, muon_lr=lr * 6e-4)
    model.reset_load_stats()
    opt.zero_grad(set_to_none=True)
    is_mantis = _is_mantis(model)
    depth_kw = {"cycles": r} if is_mantis else {"r_burrow": r}
    loss = 0.0
    for x, y, w, v, intra, _ in batches:
        width = max(1, min(len(x), 8192 // max(1, int(x.shape[1])))) if is_mantis else (10 if x.shape[1] > 512 else 20)
        w_sum, n = w.sum(), v.sum()
        check(w_sum.item() > 0 and n.item() > 0, "empty batch")
        for start in range(0, len(x), width):
            s = slice(start, start + width)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                logits, _, _ = model(
                    x[s],
                    targets=None,
                    track_load=True,
                    intra_doc_mask=intra,
                    use_flex_mask=intra,
                    **depth_kw,
                )
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(logits, y[s], w[s], valid_mask=v[s])
            part = (ce / w_sum + z / n) / len(batches)
            part.backward()
            loss += part.detach().item()
            del logits, part, ce, z
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    check(math.isfinite(grad) and math.isfinite(loss), "nonfinite update")
    opt.step()
    model.update_load_balance_biases(5e-4)
    return {"loss": loss, "grad_norm": grad, "lr_mult": lr}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--pilot", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--target-rows", type=int, default=16_000)
    b.add_argument("--seed", type=int, default=ROLLOUT_SEED)
    b.add_argument("--fresh-holdout", type=int, default=128)

    bh = sub.add_parser("build-hard")
    bh.add_argument("--pilot", type=Path, required=True)
    bh.add_argument("--out-dir", type=Path, required=True)
    bh.add_argument("--target-rows", type=int, default=12_000)
    bh.add_argument("--seed", type=int, default=ROLLOUT_SEED + 100)
    bh.add_argument("--fresh-holdout", type=int, default=128)
    bh.add_argument("--extra-exclude", type=Path, default=None)

    t = sub.add_parser("train")
    t.add_argument("--pilot", type=Path, required=True)
    t.add_argument("--rollout-dir", type=Path, required=True)
    t.add_argument("--ckpt", type=Path, required=True)
    t.add_argument("--release", type=Path, required=True)
    t.add_argument("--shards", type=Path, required=True)
    t.add_argument("--out-dir", type=Path, required=True)
    t.add_argument("--steps", type=int, default=1000)
    t.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    t.add_argument("--lr-scale", type=float, default=0.6)
    t.add_argument("--rollout-frac", type=float, default=0.5)

    args = p.parse_args()
    if args.cmd == "build":
        res = build_rollout_corpus(
            args.pilot,
            args.out_dir,
            target_rows=args.target_rows,
            seed=args.seed,
            fresh_holdout=args.fresh_holdout,
        )
    elif args.cmd == "build-hard":
        res = build_hard_fork_corpus(
            args.pilot,
            args.out_dir,
            target_rows=args.target_rows,
            seed=args.seed,
            fresh_holdout=args.fresh_holdout,
            extra_exclude_jsonl=args.extra_exclude,
        )
    else:
        res = train_rollout(
            args.pilot,
            args.rollout_dir,
            args.ckpt,
            args.release,
            args.shards,
            args.out_dir,
            steps=args.steps,
            kernels=args.kernels,
            lr_scale=args.lr_scale,
            rollout_frac=args.rollout_frac,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
