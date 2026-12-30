"""Regression checks for the gated B/C screen. No cloud operations."""

import json
import subprocess

import pytest
import torch

from scripts import kestrel_bc as bc
from scripts import modal_kestrel_bc as cloud


@pytest.mark.parametrize(
    "budget,steps,positions",
    [
        (300, 5952, 300056576),
        (270, 5356, 270008320),
        (100, 1984, 100007936),
        (90, 1786, 90046464),
        (80, 1588, 80052224),
        (70, 1390, 70057984),
        (50, 992, 50003968),
        (20, 398, 20054016),
    ],
)
def test_schedule(budget, steps, positions):
    cfg = bc.recipe("/tmp/data", budget)
    points = bc.milestones(cfg)
    assert max(points) == steps and points[steps] == positions and points[0] == 0
    assert cfg.stable_end_tokens == budget * 800000
    assert cfg.to_dict() == json.loads(json.dumps(cfg.to_dict()))
    if budget == 100:
        assert tuple(points) == bc.original.STEPS
        assert cfg.to_dict() == bc.original.recipe("/tmp/data").to_dict()
    elif budget < 100:
        assert steps < 1984
    else:
        for marker in (90, 100, 150, 200, 240, 270, budget):
            assert any(
                marker * 1_000_000 <= seen < marker * 1_000_000 + cfg.batch_tokens
                for seen in points.values()
            )
        assert steps > 1984


def test_controls():
    gen = torch.Generator().manual_seed(19)
    base = torch.randn((180, 160), generator=gen)
    ids = torch.arange(8, 154)
    q = {
        "ids": ids,
        "perm": torch.arange(len(ids)).roll(1),
        "fit": 120,
        "qwen": torch.randn((len(ids), 128), generator=gen)
        * torch.linspace(0.1, 4, 128),
    }
    old = torch.random.get_rng_state()
    tabs = bc.tables(base, q, 1729)
    assert torch.equal(old, torch.random.get_rng_state())
    for t in tabs.values():
        assert torch.equal(t[:8], base[:8, : t.shape[1]])
        assert torch.equal(t[154:], base[154:, : t.shape[1]])
    aligned = tabs["Q"][ids]
    for k in ("Spec", "RMS"):
        torch.testing.assert_close(tabs[k][ids].norm(), aligned.norm())
    torch.testing.assert_close(
        torch.linalg.svdvals(tabs["Spec"][ids].double()),
        torch.linalg.svdvals(aligned.double()),
        atol=1e-6,
        rtol=1e-4,
    )
    assert not torch.allclose(tabs["Spec"], tabs["RMS"])
    for a, b in (("Q", "Qs"), ("Q64", "Qs64")):
        assert torch.equal(tabs[b][ids], tabs[a][ids[q["perm"]]])
    ratios = tabs["Q64"][ids] / q["qwen"][:, -64:]
    torch.testing.assert_close(ratios, ratios.mean().expand_as(ratios))


def test_quality():
    ref = {
        "positions": 100,
        "domain_bpb": dict.fromkeys(bc.DOMAINS, 1.0),
        "raw_bpb": 1,
        "weighted_loss": 2,
    }
    q = {
        **ref,
        "raw_bpb": 0.97,
        "positions": 80,
        "lua_vs_reference": {"ci95_pp": [-1, 0.1]},
    }
    scores = {"Q": q, "Qs": {"raw_bpb": 1.02}, "S": {"raw_bpb": 1.1}}
    d = bc.screen(scores, ref)
    assert d["candidate"] and d["advance"] and d["reduction"] == pytest.approx(0.2)
    scores["S"]["raw_bpb"] = 0.99
    assert not bc.screen(scores, ref)["candidate"]
    q["weighted_loss"] = 2.02
    q["domain_bpb"] = {**ref["domain_bpb"], "prose": 1.02}
    q["lua_vs_reference"]["ci95_pp"] = [-2, -0.01]
    d = bc.screen(scores, ref)
    assert not d["advance"] and set(d["flags"]) == {"prose", "weighted_loss", "lua"}


def test_confirmation_is_paired_on_both_sets():
    ref = {
        "positions": 300056576,
        "domain_bpb": dict.fromkeys(bc.DOMAINS, 1.0),
        "raw_bpb": 1.0,
        "reserved_bpb": 1.1,
        "weighted_loss": 2.0,
    }
    q = {
        **ref,
        "positions": 270008320,
        "raw_bpb": 0.96,
        "reserved_bpb": 1.04,
        "lua_vs_reference": {"ci95_pp": [-1, 0.2]},
    }
    scores = {
        "S": {**ref, "raw_bpb": 1.01, "reserved_bpb": 1.11},
        "Q": q,
        "Qs": {**ref, "raw_bpb": 1.02, "reserved_bpb": 1.15},
    }
    result = bc.screen(scores, ref, reference_budget=300)
    assert result["candidate"] and result["matches_S300"]["Q"]
    assert result["q_vs_reference_pct"]["raw_bpb"] == pytest.approx(-4)
    for arm, value in [("S", 1.09), ("Qs", 1.03), ("Q", 1.12)]:
        modified = {**scores, arm: {**scores[arm], "reserved_bpb": value}}
        assert not bc.screen(modified, ref, reference_budget=300)["candidate"]


def test_pairing_and_dynamic_reader(tmp_path):
    pts = bc.milestones(bc.recipe("data", 80))
    end = max(pts)
    meta = {
        "arms": {"S": {"sha256": "patch"}},
        "pilot_params": 25,
        "manifest_sha256": "v3",
        "seed": 1729,
        "cohort_hash": "cohort",
    }
    bc.write(tmp_path / "config.json", {"seed": 1729, "spectral_sha256": "patch"})
    bc.write(
        tmp_path / "summary.json",
        {
            "manifest_sha256": "v3",
            "params": 25,
            "tokens_seen": pts[end],
            "updates": end,
            "minutes": 7,
            "peak_alloc_gib": 5,
            "rows_by_pool": {},
        },
    )
    rows = [
        {
            "step": i,
            "tokens_seen": n,
            "cohort_hash": "cohort",
            "arm": "S",
            "cursor_hash": str(i),
            "last_depth": 8,
            "is_ema": False,
            "validation": "spectral_bpb",
            "bits_per_byte": 1.0,
        }
        for i, n in pts.items()
    ]
    rows.append({**rows[-1], "is_ema": True})
    rows.extend(
        [{"step": end, "val_loss_rb12": 2.0, "is_ema": ema} for ema in (True, False)]
    )
    path = tmp_path / "evals.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    r = bc.read_curve(tmp_path, "S", meta, milestones=pts)
    copy = json.loads(json.dumps(r))
    bc.check_pair(copy, r)
    copy["curve"]["0"]["cursor_hash"] = "mismatch"
    with pytest.raises(ValueError, match="Unpaired"):
        bc.check_pair(copy, r)
    path.write_text("".join(json.dumps(x) + "\n" for x in rows[1:]))
    with pytest.raises(ValueError, match="Missing"):
        bc.read_curve(tmp_path, "S", meta, milestones=pts)


def simulate(root, won, confirm=0, seconds=6900, timeout=None, overhead=140, seed=0):
    clock = [0]
    calls = []

    def invoke(folder, seed, action, budget, arm, remaining):
        if action == "prepare":
            folder.mkdir()
            clock[0] += 200
            return
        assert remaining > 0 and arm
        calls.append((seed, budget, arm))
        if arm == timeout:
            raise subprocess.TimeoutExpired(arm, 0)
        clock[0] += overhead + 3.6 * budget
        target = folder / f"{budget}M" / arm
        target.mkdir(parents=True)
        bc.write(target / "metrics.json", {"raw_bpb": 1.0})
        if arm == "Qs":
            bc.write(target.parent / "decision.json", {"advance": budget in won})

    state = cloud.supervise(
        root,
        seconds,
        invoke,
        lambda: None,
        now=lambda: clock[0],
        confirm=confirm,
        only_seed=seed,
    )
    assert state == bc.read(root / "status.json")
    return state, calls


def test_supervisor(tmp_path):
    state, calls = simulate(tmp_path / "pass", {90, 80, 50})
    assert state["state"] == "complete"
    assert [b for _, b, a in calls if a == "S"] == [90, 80, 50, 20]
    assert [a for _, b, a in calls if b == 100] == ["RMS", "Spec", "Q64", "Qs64"]
    _, calls = simulate(tmp_path / "fail", set())
    assert [b for _, b, a in calls if a == "S"] == [90]
    assert len(calls) == 7
    state, calls = simulate(tmp_path / "bound", {90, 80}, seconds=7200)
    assert state["state"] == "budget_stop" and state["skipped"][-1]["budget"] == 70
    _, calls = simulate(tmp_path / "bracket", {90, 80}, seconds=7200, overhead=125)
    assert calls[-1][1:] == (70, "Qs")
    state, calls = simulate(tmp_path / "short", {90}, seconds=3600)
    assert state["state"] == "budget_stop"
    assert (1729, 100, "Spec") in calls and (1729, 80, "S") not in calls
    state, calls = simulate(tmp_path / "deadline", {90}, timeout="Q")
    assert state["state"] == "interrupted_at_deadline" and len(state["completed"]) == 1
    with pytest.raises(FileExistsError):
        simulate(tmp_path / "deadline", {90})
    state, calls = simulate(tmp_path / "confirmation", {80}, confirm=80)
    assert len(calls) == 10 and {seed for seed, _, _ in calls} == {1730, 1731}


@pytest.mark.parametrize("seed", [1730, 1731])
def test_long_confirmation(tmp_path, seed):
    cloud.validate_request(135, 270, seed)
    state, calls = simulate(
        tmp_path / "long", set(), confirm=270, seconds=8100, overhead=230, seed=seed
    )
    assert state["state"] == "complete"
    assert state["decisions"][f"{seed}/270M"] == {"advance": False}
    assert calls == [
        (seed, 300, "S"),
        (seed, 300, "Q"),
        (seed, 270, "S"),
        (seed, 270, "Q"),
        (seed, 270, "Qs"),
    ]
    state, calls = simulate(
        tmp_path / "short", set(), confirm=270, seconds=6000, seed=seed
    )
    assert not calls and state["state"] == "budget_stop"
    for args in (
        (135, 270, 0),
        (135, 270, 1729),
        (135, 90, seed),
        (115, 270, seed),
        (150, 270, seed),
        (115, 0, seed),
    ):
        with pytest.raises(ValueError):
            cloud.validate_request(*args)
