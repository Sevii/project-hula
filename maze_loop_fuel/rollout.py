"""Leakage-free full-episode DFS rollout + wall-recovery corpus and Mantis-Turbo continuation trainer.

Strictly holds out:
  - All 5 Tiny MazeEval base layouts (all 8 dihedral symmetries)
  - All 24 demo A/B layouts (all 8 symmetries)
  - All 6,500 layout pairs in `pilot/boards.jsonl` (train/val/long/control)
  - The first 128 deterministic `fresh()` evaluation episodes by default
  - All Arcade Benchmark v1 dev/test maze layouts and opening observations
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch
from tokenizers import Tokenizer

from models.trapdoor24.icot import _sample_r_burrow
from scripts.loop_fuel.schema import check, digest, fingerprint, sides
from shared.evaluation import maze
from shared.evaluation.maze import DIRECTIONS, VISIT_LIMIT, move
from shared.evaluation.maze.runner import prompt
from shared.optim import ModelEMA, cosine_lr_at_step, save_checkpoint

from . import TOKENIZER, TOKENIZER_SHA
from .corpus import SPLITS, exclusion, load, verify_files
from .holdouts import Holdouts, board_key, opening
from .observations import direction, parse
from .train import _is_mantis, _update_at_lr, batch, draw, initialize, inputs

ROLLOUT_SEED = 20261227
VERSION = "maze-rollouts-v3"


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
    return Holdouts(pilot_folder, fresh_holdout).layouts


def _extra_layouts(path):
    if path is None:
        return set()
    with path.open() as stream:
        keys = {json.loads(line)["board_key"] for line in stream}
    check(
        keys and all(isinstance(k, str) and len(k) == 32 for k in keys),
        "invalid extra exclusions",
    )
    return keys


def _write_corpus(pilot, out, rows, holdouts, *, seed, mode, extra=None):
    out.mkdir(parents=True, exist_ok=False)
    path = out / "train_rollouts.jsonl"
    with path.open("x") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    manifest = {
        "version": VERSION,
        "mode": mode,
        "seed": seed,
        "target_rows": len(rows),
        "rows": len(rows),
        "distinct_boards": len({r["board_key"] for r in rows}),
        "fresh_holdout": len(holdouts.fresh),
        **holdouts.metadata(),
        "extra_exclude_sha256": digest(extra) if extra else None,
        "overlaps_with_excluded": len(
            holdouts.layouts.intersection(r["board_key"] for r in rows)
        ),
        "kinds": dict(sorted(Counter(r["kind"] for r in rows).items())),
        "sizes": dict(sorted(Counter(str(r["size"]) for r in rows).items())),
        "tokenizer_sha256": TOKENIZER_SHA,
        "pilot_manifest_sha256": digest(pilot / "manifest.json"),
        "train_rollouts_sha256": digest(path),
    }
    # Publish the manifest only after checking the persisted rows.
    _verify_rows(path, manifest, holdouts, pilot)
    pending = out / "manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.rename(out / "manifest.json")
    return manifest


def _held_out_prompts(pilot):
    _, prompts, _ = exclusion()
    for split in SPLITS:
        if split != "train":
            with (pilot / f"{split}.jsonl").open() as stream:
                for line in stream:
                    prompts.update(side["prompt"] for side in sides(json.loads(line)))
    return prompts


def _verify_rows(path, manifest, holdouts, pilot):
    """Reconstruct geometry and observed history. Never trust board_key alone."""
    check(digest(path) == manifest["train_rollouts_sha256"], "changed rollout rows")
    protected_prompts = _held_out_prompts(pilot)
    boards, turns, rows = {}, defaultdict(dict), []
    check(manifest["mode"] in ("routes", "hard_fork_mining"), "unknown rollout mode")
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["board_key"]
            spec = row["size"], row["board_seed"], row["rotation"]
            if key not in boards:
                board = maze.generate(*spec)
                check(board_key(board) == key, "incorrect rollout layout ID")
                check(key not in holdouts.layouts, "reserved rollout layout")
                check(opening(board) not in holdouts.openings, "reserved opening")
                boards[key] = spec, board
            original, board = boards[key]
            check(original == spec, "layout reused across boards")
            check(row["prompt"] not in protected_prompts, "held-out maze prompt")
            goal, history = parse(row["prompt"])
            turn = row["turn"]
            check(
                goal == board.goal and turn == len(history) - 1,
                "wrong rollout position",
            )
            check(turn not in turns[key] and turn < 2 * board.size**2, "invalid turn")
            check(all("action" in h for h in history[:-1]), "incomplete move history")
            pos = board.start
            visits = Counter()
            for h in history:
                visits[pos] += 1
                check(
                    pos != goal and visits[pos] < VISIT_LIMIT, "history past terminal"
                )
                check(
                    h["position"] == pos and h["view"] == board.view(pos),
                    "wrong observation",
                )
                if "action" in h and h["view"][h["action"]]:
                    pos = move(pos, h["action"])
            check(
                row["answer"] == dfs_goal_policy(goal, history)[0],
                "wrong rollout answer",
            )
            prefix = "".join(h["action"] for h in history[:-1])
            turns[key][turn] = (prefix, move(pos, row["answer"]) == goal)
            rows.append(row)
    if manifest["mode"] == "routes":
        # Earlier actions may include one deliberately injected mistake. Check
        # the actual prefixes, not a replay that follows only teacher labels.
        for route in turns.values():
            prefix, solved = route[max(route)]
            check(solved and len(route) == len(prefix) + 1, "incomplete route")
            check(
                all(prefix[:t] == v[0] for t, v in route.items()), "inconsistent route"
            )
    check(
        len(rows) == manifest["rows"] == manifest["target_rows"] > 0, "wrong row count"
    )
    check(len(boards) == manifest["distinct_boards"], "wrong board count")
    check(Counter(r["kind"] for r in rows) == manifest["kinds"], "wrong kind counts")
    check(
        Counter(str(r["size"]) for r in rows) == manifest["sizes"], "wrong size counts"
    )
    return rows


def audit_rollouts(pilot, out, extra_exclude_jsonl=None):
    """Validate the exact data used by training, including the current benchmark."""
    manifest = json.loads((out / "manifest.json").read_text())
    check(
        manifest.get("version") == VERSION,
        "legacy rollout corpus, rebuild with Arcade exclusions",
    )
    verify_files(pilot)
    check(
        digest(pilot / "manifest.json") == manifest["pilot_manifest_sha256"],
        "wrong pilot",
    )
    check(
        digest(TOKENIZER) == manifest["tokenizer_sha256"] == TOKENIZER_SHA,
        "wrong tokenizer",
    )
    extra = extra_exclude_jsonl
    check(
        (digest(extra) if extra else None) == manifest["extra_exclude_sha256"],
        "wrong extra exclusions",
    )
    holdouts = Holdouts(pilot, manifest["fresh_holdout"])
    holdouts.layouts.update(_extra_layouts(extra))
    check(
        all(manifest.get(k) == v for k, v in holdouts.metadata().items()),
        "changed holdouts",
    )
    check(manifest["overlaps_with_excluded"] == 0, "reported layout overlap")
    return _verify_rows(out / "train_rollouts.jsonl", manifest, holdouts, pilot)


def decision_summary(rows):
    """Expose action preferences that are easy to miss in overall counts."""
    counts = {
        k: Counter(dict.fromkeys(DIRECTIONS, 0))
        for k in ("all", "multiple_exits", "opening_with_multiple_exits")
    }
    first_open = 0
    for row in rows:
        answer = row["answer"]
        counts["all"][answer] += 1
        _, history = parse(row["prompt"])
        exits = [d for d, n in history[-1]["view"].items() if n > 0]
        if len(exits) > 1:
            counts["multiple_exits"][answer] += 1
            first_open += answer == exits[0]
            if row["turn"] == 0:
                counts["opening_with_multiple_exits"][answer] += 1
    return {
        "verified": len(rows),
        "boards": len({r["board_key"] for r in rows}),
        "distinct_prompts": len({r["prompt"] for r in rows}),
        "answers": counts,
        "first_open_matches_on_multiple_exits": first_open,
    }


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
    perturb_turn = (
        rng.randint(0, max(0, min(8, board.size * 2))) if inject_perturbation else -1
    )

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

    return rows if pos == board.goal else []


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
    verify_files(pilot_folder)
    check(target_rows > 0, "expected positive target_rows")
    check(not out_dir.exists(), "refusing to overwrite rollout corpus")
    holdouts = Holdouts(pilot_folder, fresh_holdout)
    excluded = holdouts.layouts
    seen_new: set[str] = set()
    rng = Random(seed)

    # Proposal frequencies precede the layout and opening exclusions.
    size_pool = [2] * 5 + [3] * 15 + [4] * 30 + [5] * 25 + [6] * 25
    board_seed = 200_000
    all_rows: list[dict] = []
    while len(all_rows) < target_rows:
        check(
            board_seed - 200_000 < max(1000, target_rows * 10),
            "cannot fill complete routes",
        )
        size = rng.choice(size_pool)
        rotation = rng.randrange(4)
        board_seed += 1
        board = maze.generate(size, board_seed, rotation)
        key = board_key(board)
        if key in excluded or key in seen_new or opening(board) in holdouts.openings:
            continue
        seen_new.add(key)
        ep_rows = generate_episode_rows(
            board, rng, tok, inject_perturbation=(rng.random() < 0.30)
        )
        # Do not cut off the final trajectory or keep an unsuccessful prefix.
        remaining = target_rows - len(all_rows) - len(ep_rows)
        if not ep_rows or remaining < 0 or 0 < remaining < 8:
            continue
        for row in ep_rows:
            row.update(board_key=key, board_seed=board_seed, rotation=rotation)
        all_rows.extend(ep_rows)

    rng.shuffle(all_rows)
    return _write_corpus(
        pilot_folder, out_dir, all_rows, holdouts, seed=seed, mode="routes"
    )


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
    verify_files(pilot_folder)
    check(target_rows > 0, "expected positive target_rows")
    check(not out_dir.exists(), "refusing to overwrite rollout corpus")
    holdouts = Holdouts(pilot_folder, fresh_holdout)
    excluded = holdouts.layouts
    excluded.update(_extra_layouts(extra_exclude_jsonl))

    exhausted, remaining = round(0.40 * target_rows), round(0.30 * target_rows)
    quotas = {
        "hard_exhausted_fork": exhausted,
        "hard_remaining_branch": remaining,
        "general_episode": target_rows - exhausted - remaining,
    }
    buckets: dict[str, list[dict]] = {k: [] for k in quotas}
    seen_new: set[str] = set()
    rng = Random(seed)
    size_pool = [3] * 10 + [4] * 35 + [5] * 30 + [6] * 25
    board_seed = 500_000

    def _done() -> bool:
        return all(len(buckets[k]) >= quotas[k] for k in quotas)

    while not _done():
        check(
            board_seed - 500_000 < max(5000, target_rows * 100),
            "cannot fill fork quotas",
        )
        size = rng.choice(size_pool)
        rotation = rng.randrange(4)
        board_seed += 1
        board = maze.generate(size, board_seed, rotation)
        key = board_key(board)
        if key in excluded or key in seen_new or opening(board) in holdouts.openings:
            continue
        seen_new.add(key)

        pos = board.start
        visits = Counter([pos])
        history: list[dict] = []
        budget = 2 * board.size**2
        inject_wall = rng.random() < 0.20
        wall_done = False
        wall_turn = (
            rng.randint(0, max(0, min(8, board.size * 2))) if inject_wall else -1
        )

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
                        "board_seed": board_seed,
                        "rotation": rotation,
                    }
                )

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

    all_rows = [r for k in quotas for r in buckets[k]]
    rng.shuffle(all_rows)
    return _write_corpus(
        pilot_folder,
        out_dir,
        all_rows,
        holdouts,
        seed=seed,
        mode="hard_fork_mining",
        extra=extra_exclude_jsonl,
    )


def recovery_batches(rollouts, twins, recovery, arm):
    """Common first ten rows, then either more replay or five two-row units."""
    check(arm in ("control", "targeted"), "unknown recovery arm")
    check(
        len(rollouts) == 16000 and len(twins) == 12000 and len(recovery) == 3000,
        "invalid recovery inputs",
    )
    rng = Random(ROLLOUT_SEED + 19)
    routes = list(range(len(rollouts)))
    pairs = list(range(len(twins) // 2))
    rng.shuffle(routes)
    rng.shuffle(pairs)
    n = 10 if arm == "targeted" else 20
    for step in range(300):
        start = step // 2
        if step % 2 == 0:
            indices = routes[start * 20 : start * 20 + n]
            rows = [rollouts[i] for i in indices]
        else:
            indices = []
            rows = [
                twins[2 * i + j]
                for i in pairs[start * 10 : start * 10 + n // 2]
                for j in (0, 1)
            ]
        if n == 10:
            rows.extend(recovery[step * 10 : step * 10 + 10])
        yield rows, indices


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
    extra_exclude_jsonl: Path | None = None,
    parent_sha256: str | None = None,
    manifest_sha256: str | None = None,
    recovery_arm: str | None = None,
    recovery_sha256: str | None = None,
) -> dict:
    """Continue from `ckpt` mixing full-episode DFS rollouts + counterfactual twins + Stage 2 & pretrain replay."""
    check(0 <= rollout_frac <= 1, "rollout fraction must be in [0, 1]")
    if manifest_sha256 is not None:
        check(
            digest(rollout_dir / "manifest.json") == manifest_sha256,
            "wrong rollout manifest",
        )
    verified = audit_rollouts(pilot_folder, rollout_dir, extra_exclude_jsonl)
    manifest = json.loads((rollout_dir / "manifest.json").read_text())
    check(
        manifest["fresh_holdout"] >= 128,
        "training requires all 128 fresh holdouts",
    )
    check(
        manifest["mode"] != "hard_fork_mining" or extra_exclude_jsonl is not None,
        "hard-fork training requires route exclusions",
    )
    ckpt = Path(ckpt)
    initial_sha = digest(ckpt)
    check(
        parent_sha256 is None or initial_sha == parent_sha256, "wrong parent checkpoint"
    )
    check(
        bool(recovery_arm) == bool(recovery_sha256),
        "pin both recovery arm and manifest",
    )
    if recovery_arm:
        from .recovery import release, units
        from .rl.readiness import POOLS

        check(
            steps == 300
            and rollout_frac == 0.5
            and parent_sha256
            and manifest_sha256 == POOLS["maze_rollouts_v3"],
            "wrong recovery recipe",
        )
        check(
            not out_dir.exists() or not any(out_dir.iterdir()), "existing recovery run"
        )
        root = rollout_dir.parent
        recovery = units(
            release(
                pilot_folder,
                root,
                root / "maze_recovery_v1",
                expected_sha=recovery_sha256,
            )["train"]
        )
    check(torch.cuda.is_available(), "rollout training requires CUDA")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    model, tok, opt = initialize(ckpt, device, kernels=kernels)
    is_mantis = _is_mantis(model)
    arch = getattr(model, "ARCH", "trapdoor24")
    source, replay = inputs(release_root, shards, tok)

    # Load full-episode rollouts + pilot counterfactual twins
    rollout_rows = [(r["prompt"], [], r["answer"], 0) for r in verified]
    board_by_row = [r["board_key"] for r in verified]
    board_sizes = Counter(board_by_row)
    del verified
    twin_groups = load(pilot_folder, "train")
    twin_rows = [
        (s["prompt"], s["trace"], s["answer"], len(s["trace"]))
        for g in twin_groups
        for s in sides(g)
    ]
    check(
        len(rollout_rows) >= 2000 and len(twin_rows) == 12000,
        "unexpected maze corpus sizes",
    )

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
    if recovery_arm:
        recovery_plan = list(
            recovery_batches(rollout_rows, twin_rows, recovery, recovery_arm)
        )
        cfg["train"].update(
            arm=recovery_arm,
            profile="sft_v1/maze_recovery_v1",
            recovery_manifest_sha256=recovery_sha256,
            common_schedule=fingerprint([items[:10] for items, _ in recovery_plan]),
            maze_schedule=fingerprint([items for items, _ in recovery_plan]),
        )
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    rng = Random(ROLLOUT_SEED + 19)
    depth_rng = Random(ROLLOUT_SEED + 77)
    r_idx = 0
    t_idx = 0
    order = list(range(len(rollout_rows)))
    rng.shuffle(order)
    consumed = Counter()
    if not recovery_arm:
        rng.shuffle(twin_rows)

    def next_rollout_batch(n: int = 20):
        nonlocal r_idx
        if r_idx + n > len(rollout_rows):
            rng.shuffle(order)
            r_idx = 0
        indices = order[r_idx : r_idx + n]
        consumed.update(indices)
        r_idx += n
        return [rollout_rows[i] for i in indices]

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
                step,
                int(0.25 * steps),
                ema_start,
                depth_rng,
                allow_r20=True,
                is_mantis=is_mantis,
            )

            # 2 Stage 2 release_v1 batches + 1 Maze batch (rollout or twin) + 1 5-domain replay batch
            use_rollout = (
                (step % 2 == 0)
                if rollout_frac == 0.5
                else (rng.random() < rollout_frac)
            )
            maze_tag = "rollout" if use_rollout else "twin"
            if recovery_arm:
                maze_items, indices = recovery_plan[step]
                consumed.update(indices)
                if recovery_arm == "targeted":
                    maze_tag += "+recovery"
            else:
                maze_items = (
                    next_rollout_batch(20) if use_rollout else next_twin_batch(20)
                )
            rows = [draw(source), draw(source), maze_items]

            batches = [batch(tok, items, device) for items in rows]
            x, y, w, v, intra, domain = replay.next_microbatch(device)
            batches.append(
                (x, y, w, v, intra, int((x != tok.token_to_id("<|pad|>")).sum()))
            )

            # Apply lr_scale smoothly via cosine LR inside update, scaling base LRs
            metrics = _update_scaled(
                model, opt, step, steps, r, batches, lr_scale=lr_scale
            )
            if ema:
                ema.update(model)

            flops_kw = {"cycles": r} if is_mantis else {"r_burrow": r}
            total.update(
                inputs=sum(b[-1] for b in batches),
                padded=sum(b[0].numel() for b in batches),
                flops=sum(
                    model.cfg.training_flops_per_token(b[0].shape[1], **flops_kw)
                    * b[0].numel()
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
            if count in (ema_start, steps) or (recovery_arm and count in (100, 200)):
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
    by_board = Counter(board_by_row[i] for i in consumed)
    summary = {
        "run": str(out),
        "arch": arch,
        "arm": cfg["train"]["arm"],
        "kernels": kernels,
        "steps": steps,
        "rollout_presentations": sum(consumed.values()),
        "distinct_rollout_rows": len(consumed),
        "distinct_rollout_boards": len(by_board),
        "fully_sampled_boards": sum(n == board_sizes[k] for k, n in by_board.items()),
        "lr_scale": lr_scale,
        "seconds": time.monotonic() - start,
        "tokens": total["inputs"],
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        "final_ema_ckpt": str(out / "ckpt_final_ema.pt"),
    }
    if recovery_arm:
        summary["recovery_presentations"] = 3000 if recovery_arm == "targeted" else 0
        summary["paired_presentations"] = (
            steps * 20 - sum(consumed.values()) - summary["recovery_presentations"]
        )
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _update_scaled(
    model, opt, step: int, total_steps: int, r: int, batches, *, lr_scale: float
):
    warmup = min(50, max(1, total_steps // 10))
    lr = cosine_lr_at_step(step, warmup, total_steps, 1.0, 0.05) * lr_scale
    return {**_update_at_lr(model, opt, r, batches, lr), "lr_mult": lr}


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

    a = sub.add_parser("audit")
    a.add_argument("--pilot", type=Path, required=True)
    a.add_argument("--rollout-dir", type=Path, required=True)
    a.add_argument("--extra-exclude", type=Path, default=None)

    t = sub.add_parser("train")
    t.add_argument("--parent-sha256")
    t.add_argument("--manifest-sha256")
    t.add_argument("--recovery-arm", choices=("control", "targeted"))
    t.add_argument("--recovery-sha256")
    t.add_argument("--extra-exclude", type=Path, default=None)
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
    elif args.cmd == "audit":
        rows = audit_rollouts(args.pilot, args.rollout_dir, args.extra_exclude)
        res = decision_summary(rows)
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
            extra_exclude_jsonl=args.extra_exclude,
            parent_sha256=args.parent_sha256,
            manifest_sha256=args.manifest_sha256,
            recovery_arm=args.recovery_arm,
            recovery_sha256=args.recovery_sha256,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
