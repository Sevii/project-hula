"""Deterministic long-context world generators, counterfactual triples, and exact trace verifier for Osprey-50M.

Task families (docs/model_concepts/osprey50_concept.md):
  1. `shipment_join`     : Order -> shipment manifest, receiving count, and latest damage amendment.
  2. `pointer_path`      : Multi-hop node pointer chain with late edge overrides and terminal lookup.
  3. `ledger_correction` : Account ledger with credits, debits, and superseded-entry corrections.
  4. `lua_state_trace`   : Scattered config keys/patches feeding a short deterministic Lua state block.

Every world and its verified trace are constructed BEFORE inserting distractor records. Splits
(`train`, `dev`, `test`) partition latent worlds before generating `(base, edit, control)` and
`(reason, direct)` variants so every descendant of a world stays in the same split.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

from models.osprey50.config import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    DIRECT_ID,
    EOS_ID,
    OPEN_ID,
    REASON_ID,
)

FAMILIES: tuple[str, ...] = (
    "shipment_join",
    "pointer_path",
    "ledger_correction",
    "lua_state_trace",
)

PLACEMENTS: tuple[str, ...] = (
    "spread",
    "early",
    "middle",
    "late",
    "near",
    "long_prompt_short_trace",
)

_SPLIT_OFFSETS = {"train": 100_000, "dev": 2_000_000, "test": 9_000_000}


@dataclass(frozen=True)
class RecordEntry:
    """One atomic verifiable record embedded in the document."""

    rec_id: str
    kind: str
    text: str
    fields: dict[str, Any]


@dataclass(frozen=True)
class OspreyWorldExample:
    """One rendered problem instance (part of a base/edit/control counterfactual triple)."""

    world_id: str
    split: str
    family: str
    variant: str  # "base" | "edit" | "control"
    placement: str
    chain_depth: int
    question: str
    document: str
    prompt_text: str
    work_text: str
    answer_text: str
    records: dict[str, dict[str, Any]]
    required_ids: tuple[str, ...]
    expected_facts: dict[str, Any]
    evidence_fractions: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "split": self.split,
            "family": self.family,
            "variant": self.variant,
            "placement": self.placement,
            "chain_depth": self.chain_depth,
            "question": self.question,
            "document": self.document,
            "prompt_text": self.prompt_text,
            "work_text": self.work_text,
            "answer_text": self.answer_text,
            "records": self.records,
            "required_ids": list(self.required_ids),
            "expected_facts": self.expected_facts,
            "evidence_fractions": list(self.evidence_fractions),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OspreyWorldExample:
        return cls(
            world_id=str(data["world_id"]),
            split=str(data["split"]),
            family=str(data["family"]),
            variant=str(data["variant"]),
            placement=str(data["placement"]),
            chain_depth=int(data["chain_depth"]),
            question=str(data["question"]),
            document=str(data["document"]),
            prompt_text=str(data["prompt_text"]),
            work_text=str(data["work_text"]),
            answer_text=str(data["answer_text"]),
            records=dict(data["records"]),
            required_ids=tuple(data["required_ids"]),
            expected_facts=dict(data["expected_facts"]),
            evidence_fractions=tuple(float(x) for x in data["evidence_fractions"]),
        )


def _world_rng(split: str, family: str, world_index: int, seed: int) -> random.Random:
    key = f"osprey50_world_v1|{split}|{family}|{world_index}|{seed}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _split_tag(split: str) -> str:
    return {"train": "T", "dev": "D", "test": "X"}[split]


def _estimate_distractor_count(target_prompt_tokens: int, approx_tokens_per_record: float = 16.0) -> int:
    # Reserve ~64 tokens for header/question + core records.
    usable = max(0, target_prompt_tokens - 96)
    return max(4, int(usable / approx_tokens_per_record))


def _place_records(
    core_records: list[RecordEntry],
    distractors: list[RecordEntry],
    placement: str,
    rng: random.Random,
) -> tuple[list[RecordEntry], tuple[float, ...]]:
    """Insert `core_records` in chronological order at controlled positions among `distractors`."""
    n_dist = len(distractors)
    n_core = len(core_records)
    total = n_dist + n_core
    if n_dist == 0 or n_core == 0:
        combined = list(core_records) + list(distractors)
        fracs = tuple((i + 0.5) / max(1, len(combined)) for i in range(len(core_records)))
        return combined, fracs

    if placement == "early":
        lo, hi = 0.02, 0.25
    elif placement == "middle":
        lo, hi = 0.35, 0.65
    elif placement == "late":
        lo, hi = 0.72, 0.98
    elif placement == "near":
        # Short prompt or closely clustered evidence near end.
        lo, hi = 0.60, 0.95
    elif placement == "long_prompt_short_trace":
        lo, hi = 0.08, 0.92
    else:  # "spread"
        lo, hi = 0.04, 0.95

    # Choose strictly increasing target slots in [0, n_dist] so core record relative order is preserved
    # (critical so amendments/overrides always appear AFTER the records they supersede).
    if n_core == 1:
        fracs_req = [rng.uniform(lo, hi)]
    else:
        span = hi - lo
        fracs_req = []
        for idx in range(n_core):
            center = lo + span * (idx / (n_core - 1))
            jitter = rng.uniform(-0.04, 0.04) * span
            fracs_req.append(min(hi, max(lo, center + jitter)))
        fracs_req.sort()

    slots = [int(round(f * n_dist)) for f in fracs_req]
    out: list[RecordEntry] = []
    core_positions: list[int] = []
    d_cursor = 0
    for core_rec, slot in zip(core_records, slots, strict=True):
        while d_cursor < slot and d_cursor < n_dist:
            out.append(distractors[d_cursor])
            d_cursor += 1
        core_positions.append(len(out))
        out.append(core_rec)
    while d_cursor < n_dist:
        out.append(distractors[d_cursor])
        d_cursor += 1

    actual_fracs = tuple(round((pos + 0.5) / max(1, total), 4) for pos in core_positions)
    return out, actual_fracs


def _render_prompt(question: str, records: list[RecordEntry]) -> tuple[str, str]:
    """Place the question first (inside the 128-token ROLM header), followed by chronological records."""
    doc = "\n".join(r.text for r in records)
    prompt = f"Question: {question}\nRecords:\n{doc}\n"
    return doc, prompt


# ---------------------------------------------------------------------------
# Family 1: shipment_join
# ---------------------------------------------------------------------------


def _build_shipment_world(
    split: str,
    world_index: int,
    seed: int,
    target_prompt_tokens: int,
    placement: str,
    chain_depth: int,
    *,
    oracle_only: bool = False,
    remove_evidence: bool = False,
) -> dict[str, OspreyWorldExample]:
    rng = _world_rng(split, "shipment_join", world_index, seed)
    world_id = f"{split}_ship_{world_index:06d}"
    id_base = _SPLIT_OFFSETS[split] + world_index * 17

    order_id = 10 + (id_base % 890)
    shipment_id = 100 + ((id_base * 7 + rng.randint(1, 799)) % 890)
    received = rng.randint(40, 180)
    damaged_init = rng.randint(3, min(25, received - 15))
    damaged_base = rng.randint(1, min(30, received - 10))
    while damaged_base == damaged_init:
        damaged_base = rng.randint(1, min(30, received - 10))

    delta_edit = rng.choice((-3, -2, 2, 3, 4))
    damaged_edit = max(0, min(received - 1, damaged_base + delta_edit))
    if damaged_edit == damaged_base:
        damaged_edit = damaged_base + 1

    use_two_amendments = chain_depth >= 4 and placement != "long_prompt_short_trace"

    n_dist = 0 if oracle_only else _estimate_distractor_count(target_prompt_tokens, 16.5)
    # Build distractor pool with non-colliding order & shipment IDs.
    used_orders = {order_id}
    used_shipments = {shipment_id}
    dist_base_specs: list[tuple[str, str, int, int, int]] = []
    for k in range(n_dist):
        d_ord = rng.randint(10, 999)
        while d_ord in used_orders:
            d_ord = (d_ord + 1) % 990 + 10
        d_ship = rng.randint(100, 999)
        while d_ship in used_shipments:
            d_ship = (d_ship + 1) % 899 + 100
        d_val = rng.randint(12, 190)
        kind = ("manifest", "receiving", "amendment")[k % 3]
        prefix = {"manifest": "M", "receiving": "R", "amendment": "A"}[kind]
        rec_id = f"{prefix}{100 + k}"
        dist_base_specs.append((rec_id, kind, d_ord, d_ship, d_val))

    def _make_variant(variant: str) -> OspreyWorldExample:
        dmg_final = damaged_edit if variant == "edit" else damaged_base
        usable = received - dmg_final

        m_id = f"M{rng.randint(10, 89)}"
        r_id = f"R{rng.randint(10, 89)}"
        a1_id = f"A{rng.randint(10, 49)}"
        a2_id = f"A{rng.randint(50, 89)}"

        core: list[RecordEntry] = [
            RecordEntry(
                rec_id=m_id,
                kind="manifest",
                text=f"{m_id} | manifest | order={order_id} | shipment={shipment_id}",
                fields={"order": order_id, "shipment": shipment_id},
            ),
            RecordEntry(
                rec_id=r_id,
                kind="receiving",
                text=f"{r_id} | receiving | shipment={shipment_id} | received={received}",
                fields={"shipment": shipment_id, "received": received},
            ),
        ]
        if use_two_amendments:
            core.append(
                RecordEntry(
                    rec_id=a1_id,
                    kind="amendment",
                    text=f"{a1_id} | amendment | shipment={shipment_id} | damaged={damaged_init}",
                    fields={"shipment": shipment_id, "damaged": damaged_init},
                )
            )
            final_a_id = a2_id
            core.append(
                RecordEntry(
                    rec_id=a2_id,
                    kind="amendment",
                    text=f"{a2_id} | amendment | shipment={shipment_id} | damaged={dmg_final}",
                    fields={"shipment": shipment_id, "damaged": dmg_final},
                )
            )
        else:
            final_a_id = a1_id
            core.append(
                RecordEntry(
                    rec_id=a1_id,
                    kind="amendment",
                    text=f"{a1_id} | amendment | shipment={shipment_id} | damaged={dmg_final}",
                    fields={"shipment": shipment_id, "damaged": dmg_final},
                )
            )

        distractors: list[RecordEntry] = []
        for idx, (rid, kind, d_ord, d_ship, d_val) in enumerate(dist_base_specs):
            val = d_val + 5 if (variant == "control" and idx == len(dist_base_specs) // 2) else d_val
            if kind == "manifest":
                txt = f"{rid} | manifest | order={d_ord} | shipment={d_ship}"
                flds = {"order": d_ord, "shipment": d_ship}
            elif kind == "receiving":
                txt = f"{rid} | receiving | shipment={d_ship} | received={val}"
                flds = {"shipment": d_ship, "received": val}
            else:
                txt = f"{rid} | amendment | shipment={d_ship} | damaged={val % 35}"
                flds = {"shipment": d_ship, "damaged": val % 35}
            distractors.append(RecordEntry(rec_id=rid, kind=kind, text=txt, fields=flds))

        place_rng = _world_rng(split, "shipment_place", world_index, seed)
        visible_core = [] if remove_evidence else core
        ordered, fracs = _place_records(visible_core, distractors, placement, place_rng)
        question = f"How many units of order {order_id} remain usable?"
        doc, prompt = _render_prompt(question, ordered)

        work_lines = [
            f"{m_id}   shipment({order_id}) = {shipment_id}",
            f"{r_id}   received({shipment_id}) = {received}",
            f"{final_a_id}   damaged({shipment_id}) = {dmg_final}",
            f"usable = {received} - {dmg_final} = {usable}",
        ]
        work_text = "\n".join(work_lines)
        answer_text = str(usable)
        rec_map = {r.rec_id: {"kind": r.kind, **r.fields} for r in ordered}
        return OspreyWorldExample(
            world_id=world_id,
            split=split,
            family="shipment_join",
            variant=variant,
            placement=placement,
            chain_depth=len(core),
            question=question,
            document=doc,
            prompt_text=prompt,
            work_text=work_text,
            answer_text=answer_text,
            records=rec_map,
            required_ids=(m_id, r_id, final_a_id),
            expected_facts={
                "order": order_id,
                "shipment": shipment_id,
                "received": received,
                "damaged": dmg_final,
                "usable": usable,
                "latest_amendment_id": final_a_id,
            },
            evidence_fractions=fracs,
        )

    # Fix core IDs across base/edit/control by resetting RNG per variant? Better: capture IDs cleanly!
    # Re-seed rng identically inside each variant so base/edit/control share identical record IDs & positions.
    saved_state = rng.getstate()
    variants: dict[str, OspreyWorldExample] = {}
    for vname in ("base", "edit", "control"):
        rng.setstate(saved_state)
        variants[vname] = _make_variant(vname)
    return variants


# ---------------------------------------------------------------------------
# Family 2: pointer_path
# ---------------------------------------------------------------------------


def _build_pointer_world(
    split: str,
    world_index: int,
    seed: int,
    target_prompt_tokens: int,
    placement: str,
    chain_depth: int,
    *,
    oracle_only: bool = False,
    remove_evidence: bool = False,
) -> dict[str, OspreyWorldExample]:
    rng = _world_rng(split, "pointer_path", world_index, seed)
    world_id = f"{split}_ptr_{world_index:06d}"
    tag = _split_tag(split)
    hops = 2 if placement == "long_prompt_short_trace" else max(2, min(6, chain_depth))

    # Build a distinct chain of nodes plus one overridden branch and one decisive edit branch.
    pool = [f"{tag}{i:03d}" for i in range(1, 500)]
    rng.shuffle(pool)
    chain = pool[: hops + 1]
    stale_next = pool[hops + 1]
    edit_node = pool[hops + 2]
    override_hop = rng.randint(0, hops - 1)
    term_val_base = rng.randint(100, 899)
    term_val_edit = ((term_val_base - 100 + rng.randint(17, 211)) % 799) + 100
    stale_val = ((term_val_base - 100 + 333) % 799) + 100

    n_dist = 0 if oracle_only else _estimate_distractor_count(target_prompt_tokens, 15.0)
    used_nodes = set(chain) | {stale_next, edit_node}
    dist_nodes = [n for n in pool[hops + 3 :] if n not in used_nodes]

    e_ids = [f"E{10 + i}" for i in range(hops)]
    u_id = f"U{10 + override_hop}"
    t_base_id = "T11"
    t_edit_id = "T12"
    t_stale_id = "T13"

    dist_specs: list[tuple[str, str, str, str | int]] = []
    for k in range(n_dist):
        a = dist_nodes[(2 * k) % len(dist_nodes)]
        b = dist_nodes[(2 * k + 1) % len(dist_nodes)]
        if k % 3 == 0:
            dist_specs.append((f"E{100 + k}", "edge", a, b))
        elif k % 3 == 1:
            dist_specs.append((f"U{100 + k}", "override", a, b))
        else:
            dist_specs.append((f"T{100 + k}", "terminal", a, rng.randint(100, 999)))

    def _make_variant(variant: str) -> OspreyWorldExample:
        core: list[RecordEntry] = []
        active_ids: list[str] = []
        work_lines: list[str] = []

        for idx in range(hops):
            src = chain[idx]
            dst = stale_next if idx == override_hop else chain[idx + 1]
            core.append(
                RecordEntry(
                    rec_id=e_ids[idx],
                    kind="edge",
                    text=f"{e_ids[idx]} | edge | from={src} | to={dst}",
                    fields={"src": src, "dst": dst},
                )
            )
            if idx != override_hop:
                active_ids.append(e_ids[idx])

        # Override appears AFTER the base edge it supersedes.
        ov_src = chain[override_hop]
        ov_dst = edit_node if (variant == "edit" and override_hop == hops - 1) else chain[override_hop + 1]
        core.append(
            RecordEntry(
                rec_id=u_id,
                kind="override",
                text=f"{u_id} | override | from={ov_src} | to={ov_dst}",
                fields={"src": ov_src, "dst": ov_dst},
            )
        )
        active_ids.append(u_id)

        # Terminal values for base target, edit target, and stale distractor target.
        base_term_val = term_val_edit if (variant == "edit" and override_hop != hops - 1) else term_val_base
        core.append(
            RecordEntry(
                rec_id=t_stale_id,
                kind="terminal",
                text=f"{t_stale_id} | terminal | node={stale_next} | value={stale_val}",
                fields={"node": stale_next, "value": stale_val},
            )
        )
        core.append(
            RecordEntry(
                rec_id=t_base_id,
                kind="terminal",
                text=f"{t_base_id} | terminal | node={chain[-1]} | value={base_term_val}",
                fields={"node": chain[-1], "value": base_term_val},
            )
        )
        if override_hop == hops - 1:
            core.append(
                RecordEntry(
                    rec_id=t_edit_id,
                    kind="terminal",
                    text=f"{t_edit_id} | terminal | node={edit_node} | value={term_val_edit}",
                    fields={"node": edit_node, "value": term_val_edit},
                )
            )

        # Trace path cleanly from chain[0].
        cur = chain[0]
        for idx in range(hops):
            if idx == override_hop:
                nxt = ov_dst
                rid = u_id
            else:
                nxt = chain[idx + 1]
                rid = e_ids[idx]
            work_lines.append(f"{rid}   next({cur}) = {nxt}")
            cur = nxt
        final_tid = t_edit_id if (variant == "edit" and override_hop == hops - 1) else t_base_id
        final_val = term_val_edit if variant == "edit" else term_val_base
        work_lines.append(f"{final_tid}   value({cur}) = {final_val}")
        active_ids.append(final_tid)

        distractors: list[RecordEntry] = []
        for idx, (rid, kind, a, b_val) in enumerate(dist_specs):
            if kind == "terminal":
                v = int(b_val) + (7 if (variant == "control" and idx == len(dist_specs) // 2) else 0)
                txt = f"{rid} | terminal | node={a} | value={v}"
                flds = {"node": a, "value": v}
            else:
                target_b = b_val
                if variant == "control" and idx == len(dist_specs) // 2:
                    target_b = dist_nodes[(2 * idx + 3) % len(dist_nodes)]
                txt = f"{rid} | {kind} | from={a} | to={target_b}"
                flds = {"src": a, "dst": target_b}
            distractors.append(RecordEntry(rec_id=rid, kind=kind, text=txt, fields=flds))

        place_rng = _world_rng(split, "pointer_place", world_index, seed)
        visible_core = [] if remove_evidence else core
        ordered, fracs = _place_records(visible_core, distractors, placement, place_rng)
        question = (
            f"Starting at node {chain[0]}, follow {hops} edges using the latest override for each node. "
            f"What value is at the terminal node?"
        )
        doc, prompt = _render_prompt(question, ordered)
        rec_map = {r.rec_id: {"kind": r.kind, **r.fields} for r in ordered}
        return OspreyWorldExample(
            world_id=world_id,
            split=split,
            family="pointer_path",
            variant=variant,
            placement=placement,
            chain_depth=hops,
            question=question,
            document=doc,
            prompt_text=prompt,
            work_text="\n".join(work_lines),
            answer_text=str(final_val),
            records=rec_map,
            required_ids=tuple(active_ids),
            expected_facts={
                "start": chain[0],
                "hops": hops,
                "terminal_node": cur,
                "value": final_val,
                "override_id": u_id,
            },
            evidence_fractions=fracs,
        )

    return {v: _make_variant(v) for v in ("base", "edit", "control")}


# ---------------------------------------------------------------------------
# Family 3: ledger_correction
# ---------------------------------------------------------------------------


def _build_ledger_world(
    split: str,
    world_index: int,
    seed: int,
    target_prompt_tokens: int,
    placement: str,
    chain_depth: int,
    *,
    oracle_only: bool = False,
    remove_evidence: bool = False,
) -> dict[str, OspreyWorldExample]:
    rng = _world_rng(split, "ledger_correction", world_index, seed)
    world_id = f"{split}_led_{world_index:06d}"
    tag = _split_tag(split)
    acct = f"AC{tag}{10 + (world_index % 89)}"

    opening = rng.randint(120, 480)
    n_tx = 2 if placement == "long_prompt_short_trace" else max(2, min(5, chain_depth))
    txs: list[tuple[str, str, int]] = []
    for i in range(n_tx):
        kind = "credit" if rng.random() < 0.55 else "debit"
        amt = rng.randint(10, 85)
        txs.append((f"L{20 + i}", kind, amt))
    corr_idx = rng.randint(0, n_tx - 1)
    corr_id = f"C{20 + corr_idx}"
    corr_kind = txs[corr_idx][1]
    corr_amt_base = txs[corr_idx][2] + rng.choice((-9, -6, 6, 9, 12))
    corr_amt_base = max(5, corr_amt_base)
    if corr_amt_base == txs[corr_idx][2]:
        corr_amt_base += 5
    corr_amt_edit = corr_amt_base + rng.choice((4, 7, 11))

    n_dist = 0 if oracle_only else _estimate_distractor_count(target_prompt_tokens, 17.5)
    dist_specs: list[tuple[str, str, str, int]] = []
    for k in range(n_dist):
        other_acct = f"AC{tag}{100 + (k % 200)}"
        kind = ("opening", "credit", "debit")[k % 3]
        dist_specs.append((f"L{100 + k}", other_acct, kind, rng.randint(15, 250)))

    def _make_variant(variant: str) -> OspreyWorldExample:
        corr_amt = corr_amt_edit if variant == "edit" else corr_amt_base
        l0_id = "L10"
        core: list[RecordEntry] = [
            RecordEntry(
                rec_id=l0_id,
                kind="opening",
                text=f"{l0_id} | ledger | account={acct} | kind=opening | amount={opening}",
                fields={"account": acct, "tx_kind": "opening", "amount": opening},
            )
        ]
        for lid, kind, amt in txs:
            core.append(
                RecordEntry(
                    rec_id=lid,
                    kind=kind,
                    text=f"{lid} | ledger | account={acct} | kind={kind} | amount={amt}",
                    fields={"account": acct, "tx_kind": kind, "amount": amt},
                )
            )
        replaced_id = txs[corr_idx][0]
        core.append(
            RecordEntry(
                rec_id=corr_id,
                kind="correction",
                text=f"{corr_id} | correction | replaces={replaced_id} | account={acct} | kind={corr_kind} | amount={corr_amt}",
                fields={"replaces": replaced_id, "account": acct, "tx_kind": corr_kind, "amount": corr_amt},
            )
        )

        bal = opening
        work_lines = [f"{l0_id}   opening({acct}) = {opening}"]
        active_ids = [l0_id]
        for idx, (lid, kind, amt) in enumerate(txs):
            if idx == corr_idx:
                use_id, use_kind, use_amt = corr_id, corr_kind, corr_amt
                signed = use_amt if use_kind == "credit" else -use_amt
                bal += signed
                sign_str = f"+{use_amt}" if signed >= 0 else f"-{use_amt}"
                work_lines.append(f"{use_id}   replaces({replaced_id}) {use_kind}({acct}) = {sign_str} -> {bal}")
            else:
                use_id, use_kind, use_amt = lid, kind, amt
                signed = use_amt if use_kind == "credit" else -use_amt
                bal += signed
                sign_str = f"+{use_amt}" if signed >= 0 else f"-{use_amt}"
                work_lines.append(f"{use_id}   {use_kind}({acct}) = {sign_str} -> {bal}")
            active_ids.append(use_id)
        work_lines.append(f"balance = {bal}")

        distractors: list[RecordEntry] = []
        for idx, (rid, other_acct, kind, amt) in enumerate(dist_specs):
            v = amt + (13 if (variant == "control" and idx == len(dist_specs) // 2) else 0)
            txt = f"{rid} | ledger | account={other_acct} | kind={kind} | amount={v}"
            distractors.append(
                RecordEntry(rec_id=rid, kind=kind, text=txt, fields={"account": other_acct, "kind": kind, "amount": v})
            )

        place_rng = _world_rng(split, "ledger_place", world_index, seed)
        visible_core = [] if remove_evidence else core
        ordered, fracs = _place_records(visible_core, distractors, placement, place_rng)
        question = f"What is the final balance of account {acct} after all valid corrections?"
        doc, prompt = _render_prompt(question, ordered)
        rec_map = {r.rec_id: {"kind": r.kind, **r.fields} for r in ordered}
        return OspreyWorldExample(
            world_id=world_id,
            split=split,
            family="ledger_correction",
            variant=variant,
            placement=placement,
            chain_depth=n_tx + 1,
            question=question,
            document=doc,
            prompt_text=prompt,
            work_text="\n".join(work_lines),
            answer_text=str(bal),
            records=rec_map,
            required_ids=tuple(active_ids),
            expected_facts={
                "account": acct,
                "opening": opening,
                "balance": bal,
                "correction_id": corr_id,
                "replaced_id": replaced_id,
            },
            evidence_fractions=fracs,
        )

    return {v: _make_variant(v) for v in ("base", "edit", "control")}


# ---------------------------------------------------------------------------
# Family 4: lua_state_trace
# ---------------------------------------------------------------------------


def _build_lua_state_world(
    split: str,
    world_index: int,
    seed: int,
    target_prompt_tokens: int,
    placement: str,
    chain_depth: int,
    *,
    oracle_only: bool = False,
    remove_evidence: bool = False,
) -> dict[str, OspreyWorldExample]:
    rng = _world_rng(split, "lua_state_trace", world_index, seed)
    world_id = f"{split}_lua_{world_index:06d}"
    tag = _split_tag(split).lower()
    fn_name = f"fn_{tag}_{world_index % 97:02d}"

    k1_name = f"alpha_{tag}"
    k2_name = f"beta_{tag}"
    k1_val = rng.randint(3, 18)
    k2_init = rng.randint(4, 20)
    k2_patch_base = rng.randint(4, 22)
    while k2_patch_base == k2_init:
        k2_patch_base = rng.randint(4, 22)
    k2_patch_edit = k2_patch_base + rng.choice((3, 5, 7))

    mult = rng.randint(2, 4)
    bias = rng.randint(1, 11)
    thresh = rng.randint(18, 45)
    branch_add = rng.randint(2, 9)
    branch_sub = rng.randint(2, 8)
    extra_steps = 0 if placement == "long_prompt_short_trace" else max(0, min(3, chain_depth - 2))
    extra_ops = [(rng.choice(("+", "-")), rng.randint(1, 7)) for _ in range(extra_steps)]

    # Guarantee the decisive edit always changes the routine's final output (avoid exact branch-crossing collision).
    def _eval_lua(val_k2: int) -> int:
        c0_v = k1_val * mult + val_k2
        c1_v = (c0_v - branch_sub) if c0_v > thresh else (c0_v + branch_add)
        for op_s, num_i in extra_ops:
            c1_v = c1_v + num_i if op_s == "+" else c1_v - num_i
        return c1_v - bias

    base_out = _eval_lua(k2_patch_base)
    while _eval_lua(k2_patch_edit) == base_out:
        k2_patch_edit += 1

    n_dist = 0 if oracle_only else _estimate_distractor_count(target_prompt_tokens, 16.0)
    dist_specs: list[tuple[str, str, str, int]] = []
    for k in range(n_dist):
        dk = f"cfg_{tag}_{100 + k}"
        kind = "config" if k % 2 == 0 else "patch"
        pref = "K" if kind == "config" else "P"
        dist_specs.append((f"{pref}{100 + k}", kind, dk, rng.randint(1, 60)))

    def _make_variant(variant: str) -> OspreyWorldExample:
        k2_val = k2_patch_edit if variant == "edit" else k2_patch_base
        k1_id, k2_id, p2_id, s_id = "K11", "K12", "P14", "S15"

        lua_parts = [
            f"local a = cfg.{k1_name}",
            f"local b = cfg.{k2_name}",
            f"local c = a * {mult} + b",
            f"if c > {thresh} then c = c - {branch_sub} else c = c + {branch_add} end",
        ]
        for op, num in extra_ops:
            lua_parts.append(f"c = c {op} {num}")
        lua_parts.append(f"local out = c - {bias}")
        lua_parts.append("return out")
        lua_code = "; ".join(lua_parts)

        core: list[RecordEntry] = [
            RecordEntry(
                rec_id=k1_id,
                kind="config",
                text=f"{k1_id} | config | key={k1_name} | val={k1_val}",
                fields={"key": k1_name, "val": k1_val},
            ),
            RecordEntry(
                rec_id=k2_id,
                kind="config",
                text=f"{k2_id} | config | key={k2_name} | val={k2_init}",
                fields={"key": k2_name, "val": k2_init},
            ),
            RecordEntry(
                rec_id=p2_id,
                kind="patch",
                text=f"{p2_id} | patch | key={k2_name} | val={k2_val}",
                fields={"key": k2_name, "val": k2_val},
            ),
            RecordEntry(
                rec_id=s_id,
                kind="lua",
                text=f"{s_id} | lua | fn={fn_name} | {lua_code}",
                fields={"fn": fn_name, "code": lua_code},
            ),
        ]

        # Exact Python execution of the Lua 5.4 integer routine.
        a = k1_val
        b = k2_val
        c0 = a * mult + b
        work_lines = [
            f"{k1_id}   cfg({k1_name}) = {a}",
            f"{p2_id}   cfg({k2_name}) = {b}",
            f"{s_id}   c = {a} * {mult} + {b} = {c0}",
        ]
        if c0 > thresh:
            c1 = c0 - branch_sub
            work_lines.append(f"{s_id}   c = {c0} - {branch_sub} = {c1}")
        else:
            c1 = c0 + branch_add
            work_lines.append(f"{s_id}   c = {c0} + {branch_add} = {c1}")
        c_cur = c1
        for op, num in extra_ops:
            c_nxt = c_cur + num if op == "+" else c_cur - num
            work_lines.append(f"{s_id}   c = {c_cur} {op} {num} = {c_nxt}")
            c_cur = c_nxt
        out = c_cur - bias
        work_lines.append(f"{s_id}   out = {c_cur} - {bias} = {out}")

        distractors: list[RecordEntry] = []
        for idx, (rid, kind, dk, val) in enumerate(dist_specs):
            v = val + (9 if (variant == "control" and idx == len(dist_specs) // 2) else 0)
            txt = f"{rid} | {kind} | key={dk} | val={v}"
            distractors.append(RecordEntry(rec_id=rid, kind=kind, text=txt, fields={"key": dk, "val": v}))

        place_rng = _world_rng(split, "lua_place", world_index, seed)
        visible_core = [] if remove_evidence else core
        ordered, fracs = _place_records(visible_core, distractors, placement, place_rng)
        question = f"Using the latest config values, what integer does routine {fn_name} return?"
        doc, prompt = _render_prompt(question, ordered)
        rec_map = {r.rec_id: {"kind": r.kind, **r.fields} for r in ordered}
        return OspreyWorldExample(
            world_id=world_id,
            split=split,
            family="lua_state_trace",
            variant=variant,
            placement=placement,
            chain_depth=3 + extra_steps,
            question=question,
            document=doc,
            prompt_text=prompt,
            work_text="\n".join(work_lines),
            answer_text=str(out),
            records=rec_map,
            required_ids=(k1_id, p2_id, s_id),
            expected_facts={
                "fn": fn_name,
                "k1": k1_val,
                "k2": k2_val,
                "out": out,
                "patch_id": p2_id,
            },
            evidence_fractions=fracs,
        )

    return {v: _make_variant(v) for v in ("base", "edit", "control")}


_BUILDERS = {
    "shipment_join": _build_shipment_world,
    "pointer_path": _build_pointer_world,
    "ledger_correction": _build_ledger_world,
    "lua_state_trace": _build_lua_state_world,
}


def generate_world_triple(
    *,
    split: str,
    family: str,
    world_index: int,
    seed: int = 1729,
    target_prompt_tokens: int = 1024,
    placement: str = "spread",
    chain_depth: int = 3,
    oracle_only: bool = False,
    remove_evidence: bool = False,
) -> dict[str, OspreyWorldExample]:
    """Generate a matched counterfactual triple `{"base", "edit", "control"}` for one world."""
    if split not in _SPLIT_OFFSETS:
        raise ValueError(f"Unknown split {split!r}")
    if family not in _BUILDERS:
        raise ValueError(f"Unknown family {family!r}")
    triple = _BUILDERS[family](
        split=split,
        world_index=world_index,
        seed=seed,
        target_prompt_tokens=target_prompt_tokens,
        placement=placement,
        chain_depth=chain_depth,
        oracle_only=oracle_only,
        remove_evidence=remove_evidence,
    )
    if not remove_evidence:
        assert triple["base"].answer_text != triple["edit"].answer_text, (
            f"Decisive edit did not change answer in {family} world {world_index}"
        )
        assert triple["base"].answer_text == triple["control"].answer_text, (
            f"Control edit changed answer in {family} world {world_index}"
        )
    return triple


# ---------------------------------------------------------------------------
# Exact ID-level completion parser & independent trace verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedCompletion:
    ok: bool
    mode: str
    reason: str
    work_ids: tuple[int, ...]
    answer_ids: tuple[int, ...]


def parse_completion_ids(
    generated_ids: list[int],
    *,
    mode: str,
    max_work_tokens: int,
    max_answer_tokens: int,
) -> ParsedCompletion:
    """Parse raw emitted token IDs BEFORE stripping special tokens."""
    if mode not in ("reason", "direct"):
        raise ValueError(f"Unknown mode {mode!r}")

    if EOS_ID not in generated_ids:
        return ParsedCompletion(False, mode, "missing_eos", (), ())
    eos_idx = generated_ids.index(EOS_ID)
    seq = generated_ids[:eos_idx]
    forbidden = {BOS_ID, REASON_ID, DIRECT_ID}
    if any(t in forbidden for t in seq):
        return ParsedCompletion(False, mode, "illegal_control_token", (), ())

    if mode == "direct":
        if not seq or seq[0] != ANSWER_ID:
            return ParsedCompletion(False, mode, "missing_answer_marker", (), ())
        ans = seq[1:]
        if any(t in (OPEN_ID, CLOSE_ID, ANSWER_ID) for t in ans):
            return ParsedCompletion(False, mode, "malformed_direct_control", (), ())
        if not ans:
            return ParsedCompletion(False, mode, "empty_answer", (), ())
        if len(ans) > max_answer_tokens:
            return ParsedCompletion(False, mode, "answer_over_budget", (), tuple(ans))
        return ParsedCompletion(True, mode, "ok", (), tuple(ans))

    # Reasoning mode: OPEN <work> CLOSE ANSWER <answer> EOS
    if not seq or seq[0] != OPEN_ID:
        return ParsedCompletion(False, mode, "missing_open_marker", (), ())
    if CLOSE_ID not in seq:
        return ParsedCompletion(False, mode, "missing_close_marker", (), ())
    close_idx = seq.index(CLOSE_ID)
    work = seq[1:close_idx]
    if any(t in (OPEN_ID, CLOSE_ID, ANSWER_ID) for t in work):
        return ParsedCompletion(False, mode, "malformed_work_control", tuple(work), ())
    if len(work) > max_work_tokens:
        return ParsedCompletion(False, mode, "work_over_budget", tuple(work), ())

    rest = seq[close_idx + 1 :]
    if not rest or rest[0] != ANSWER_ID:
        return ParsedCompletion(False, mode, "missing_answer_marker", tuple(work), ())
    ans = rest[1:]
    if any(t in (OPEN_ID, CLOSE_ID, ANSWER_ID) for t in ans):
        return ParsedCompletion(False, mode, "malformed_answer_control", tuple(work), tuple(ans))
    if not ans:
        return ParsedCompletion(False, mode, "empty_answer", tuple(work), ())
    if len(ans) > max_answer_tokens:
        return ParsedCompletion(False, mode, "answer_over_budget", tuple(work), tuple(ans))
    return ParsedCompletion(True, mode, "ok", tuple(work), tuple(ans))


@dataclass(frozen=True)
class TraceVerification:
    """Detailed verification verdict separating answer accuracy from trace validity."""

    final_exact_match: bool
    trace_valid: bool
    strict_pass: bool
    malformed: bool
    truncated: bool
    first_invalid_step: int | None
    bad_citations: int
    total_steps: int
    parsed_answer: str
    reason: str


_REC_ID_RE = re.compile(r"^([A-Z]\d+)\s+(.*)$")
_ARITH_RE = re.compile(r"([a-zA-Z_]\w*)\s*=\s*(-?\d+)\s*([+\-*])\s*(-?\d+)(?:\s*([+\-])\s*(-?\d+))?\s*=\s*(-?\d+)$")
_EQ_INT_RE = re.compile(r"([a-zA-Z_]\w*)\s*=\s*(-?\d+)$")


def _eval_simple_arith(line: str) -> tuple[bool, int | None]:
    m = _ARITH_RE.search(line.strip())
    if not m:
        return False, None
    a = int(m.group(2))
    op1 = m.group(3)
    b = int(m.group(4))
    val = a + b if op1 == "+" else (a - b if op1 == "-" else a * b)
    if m.group(5) is not None:
        op2 = m.group(5)
        c = int(m.group(6))
        val = val + c if op2 == "+" else val - c
    claimed = int(m.group(7))
    return val == claimed, claimed


def _verify_work_lines(example: OspreyWorldExample, work_text: str) -> tuple[bool, int | None, int, int, str]:
    """Verify every record citation, join/override rule, and arithmetic step in `<work>`."""
    lines = [ln.strip() for ln in work_text.strip().splitlines() if ln.strip()]
    if not lines:
        return False, 1, 0, 0, "empty_work"

    records = example.records
    bad_citations = 0
    first_invalid: int | None = None
    cited_valid_ids: set[str] = set()
    derived_final: str | None = None

    # Track running balance for ledger_correction verification.
    running_balance: int | None = None
    expected = example.expected_facts

    for idx, line in enumerate(lines, start=1):
        m_rec = _REC_ID_RE.match(line)
        step_ok = True
        if m_rec:
            rid, body = m_rec.group(1), m_rec.group(2).strip()
            if rid not in records:
                bad_citations += 1
                step_ok = False
            else:
                rec = records[rid]
                cited_valid_ids.add(rid)
                # Verify body agrees with the cited record's actual fields.
                fam = example.family
                if fam == "shipment_join":
                    m_kv = re.match(r"(shipment|received|damaged)\((\d+)\)\s*=\s*(-?\d+)$", body)
                    if not m_kv:
                        step_ok = False
                    else:
                        fn, arg_i, val_i = m_kv.group(1), int(m_kv.group(2)), int(m_kv.group(3))
                        if fn == "shipment":
                            step_ok = rec.get("kind") == "manifest" and rec.get("order") == arg_i and rec.get("shipment") == val_i
                        elif fn == "received":
                            step_ok = rec.get("kind") == "receiving" and rec.get("shipment") == arg_i and rec.get("received") == val_i
                        elif fn == "damaged":
                            step_ok = (
                                rec.get("kind") == "amendment"
                                and rec.get("shipment") == arg_i
                                and rec.get("damaged") == val_i
                                and (arg_i != expected.get("shipment") or rid == expected.get("latest_amendment_id"))
                            )
                elif fam == "pointer_path":
                    m_nx = re.match(r"next\(([A-Za-z0-9_]+)\)\s*=\s*([A-Za-z0-9_]+)$", body)
                    m_vl = re.match(r"value\(([A-Za-z0-9_]+)\)\s*=\s*(-?\d+)$", body)
                    if m_nx:
                        src, dst = m_nx.group(1), m_nx.group(2)
                        step_ok = rec.get("kind") in ("edge", "override") and rec.get("src") == src and rec.get("dst") == dst
                    elif m_vl:
                        node, val_i = m_vl.group(1), int(m_vl.group(2))
                        step_ok = rec.get("kind") == "terminal" and rec.get("node") == node and rec.get("value") == val_i
                        if step_ok and node == expected.get("terminal_node"):
                            derived_final = str(val_i)
                    else:
                        step_ok = False
                elif fam == "ledger_correction":
                    m_op = re.match(r"opening\(([A-Za-z0-9_]+)\)\s*=\s*(-?\d+)$", body)
                    m_tx = re.match(r"(?:replaces\(([A-Za-z0-9_]+)\)\s+)?(credit|debit)\(([A-Za-z0-9_]+)\)\s*=\s*([+-]\d+)\s*->\s*(-?\d+)$", body)
                    if m_op:
                        ac, amt = m_op.group(1), int(m_op.group(2))
                        step_ok = rec.get("kind") == "opening" and rec.get("account") == ac and rec.get("amount") == amt
                        if step_ok:
                            running_balance = amt
                    elif m_tx:
                        rep_id, tkind, ac, signed_s, after_s = m_tx.groups()
                        signed_v = int(signed_s)
                        after_v = int(after_s)
                        expected_signed = rec.get("amount", 0) if tkind == "credit" else -rec.get("amount", 0)
                        rec_match = (
                            rec.get("account") == ac
                            and rec.get("tx_kind", rec.get("kind")) == tkind
                            and signed_v == expected_signed
                            and (
                                (rec.get("kind") == "correction" and rep_id == rec.get("replaces"))
                                or (rec.get("kind") != "correction" and rep_id is None)
                            )
                        )
                        arith_ok = running_balance is not None and (running_balance + signed_v == after_v)
                        step_ok = rec_match and arith_ok
                        if step_ok:
                            running_balance = after_v
                    else:
                        step_ok = False
                elif fam == "lua_state_trace":
                    m_cfg = re.match(r"cfg\(([A-Za-z0-9_]+)\)\s*=\s*(-?\d+)$", body)
                    if m_cfg:
                        key_s, val_i = m_cfg.group(1), int(m_cfg.group(2))
                        step_ok = rec.get("kind") in ("config", "patch") and rec.get("key") == key_s and rec.get("val") == val_i
                    elif rec.get("kind") == "lua":
                        arith_ok, claimed = _eval_simple_arith(body)
                        step_ok = arith_ok
                        if step_ok and body.startswith("out") and claimed is not None:
                            derived_final = str(claimed)
                    else:
                        step_ok = False
        else:
            # Arithmetic summary line without record prefix (e.g. `usable = 84 - 12 = 72` or `balance = 263`).
            arith_ok, claimed = _eval_simple_arith(line)
            if arith_ok and claimed is not None:
                derived_final = str(claimed)
                step_ok = True
            else:
                m_eq = _EQ_INT_RE.match(line)
                if m_eq and example.family == "ledger_correction" and running_balance is not None:
                    val_i = int(m_eq.group(2))
                    step_ok = val_i == running_balance
                    if step_ok:
                        derived_final = str(val_i)
                else:
                    step_ok = False

        if not step_ok and first_invalid is None:
            first_invalid = idx

    # Verify all required source record IDs were actually grounded in the trace
    # and that the verified trace derives the true answer.
    missing_req = [rid for rid in example.required_ids if rid not in cited_valid_ids]
    if missing_req:
        return False, first_invalid or len(lines), bad_citations, len(lines), f"missing_required_ids:{','.join(missing_req)}"
    if first_invalid is not None:
        return False, first_invalid, bad_citations, len(lines), "invalid_transition"
    if derived_final is not None and derived_final != example.answer_text:
        return False, len(lines), bad_citations, len(lines), "derived_answer_mismatch"
    if derived_final is None:
        return False, len(lines), bad_citations, len(lines), "missing_derived_conclusion"
    return True, None, bad_citations, len(lines), "ok"


def verify_osprey_completion(
    example: OspreyWorldExample,
    *,
    mode: str,
    generated_ids: list[int] | None = None,
    tokenizer: Any | None = None,
    work_text: str | None = None,
    answer_text: str | None = None,
    max_work_tokens: int = 4096,
    max_answer_tokens: int = 512,
) -> TraceVerification:
    """Verify an Osprey-50M completion either from raw generated IDs or pre-decoded text."""
    if generated_ids is not None:
        if tokenizer is None:
            raise ValueError("tokenizer is required when verifying generated_ids")
        parsed = parse_completion_ids(
            generated_ids,
            mode=mode,
            max_work_tokens=max_work_tokens,
            max_answer_tokens=max_answer_tokens,
        )
        if not parsed.ok:
            truncated = parsed.reason in ("missing_eos", "work_over_budget", "answer_over_budget")
            return TraceVerification(
                final_exact_match=False,
                trace_valid=False,
                strict_pass=False,
                malformed=not truncated,
                truncated=truncated,
                first_invalid_step=1 if mode == "reason" else None,
                bad_citations=0,
                total_steps=0,
                parsed_answer="",
                reason=parsed.reason,
            )
        work_text = tokenizer.decode(list(parsed.work_ids), skip_special_tokens=False)
        answer_text = tokenizer.decode(list(parsed.answer_ids), skip_special_tokens=False)

    ans_norm = (answer_text or "").strip()
    exact_match = ans_norm == example.answer_text.strip()

    if mode == "direct":
        return TraceVerification(
            final_exact_match=exact_match,
            trace_valid=True,
            strict_pass=exact_match,
            malformed=False,
            truncated=False,
            first_invalid_step=None,
            bad_citations=0,
            total_steps=0,
            parsed_answer=ans_norm,
            reason="ok" if exact_match else "wrong_answer",
        )

    trace_ok, first_bad, bad_cites, n_steps, trace_reason = _verify_work_lines(example, work_text or "")
    strict = exact_match and trace_ok
    return TraceVerification(
        final_exact_match=exact_match,
        trace_valid=trace_ok,
        strict_pass=strict,
        malformed=False,
        truncated=False,
        first_invalid_step=first_bad,
        bad_citations=bad_cites,
        total_steps=n_steps,
        parsed_answer=ans_norm,
        reason="ok" if strict else (trace_reason if not trace_ok else "wrong_answer"),
    )
