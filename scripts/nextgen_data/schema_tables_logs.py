"""Verified schemas, tables, and structured logs generator (`schema_tables_logs`) for `nextgen_1b_v1`.

Four deterministic sub-families verified by exact Python execution over the ground-truth records:
  1. SQL `CREATE TABLE` + row dump -> verified `COUNT / SUM / MAX / FILTER / GROUP` answers
  2. Markdown / CSV multi-column tables -> multi-condition lookup, argmax, and delta computation
  3. JSON nested service/config schemas -> nested path resolution, default fallback, override lookup
  4. Timestamped system / request / sensor logs -> status counts, threshold filter, first/last match
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

_SERVICES = ("auth", "billing", "cache", "dispatch", "ingest", "ledger", "metrics", "proxy", "queue", "search")
_REGIONS = ("us-east", "us-west", "eu-west", "eu-central", "ap-south", "ap-north")
_TIERS = ("gold", "silver", "bronze", "core", "edge")
_STATUS_CODES = (200, 201, 204, 400, 401, 403, 404, 429, 500, 502, 503)
_TABLES = ("orders", "shipments", "tickets", "sensors", "deployments", "batches")


def _pool(seq: tuple[Any, ...], split: str) -> list[Any]:
    if split == "val":
        return [v for i, v in enumerate(seq) if i % 3 == 0]
    return [v for i, v in enumerate(seq) if i % 3 != 0]


def _make_sql_example(rng: random.Random, split: str) -> dict[str, str]:
    tbl = rng.choice(_pool(_TABLES, split))
    regions = _pool(_REGIONS, split)
    tiers = _pool(_TIERS, split)
    n_rows = rng.randint(5, 10)
    rows = [
        {
            "id": 100 + i,
            "region": rng.choice(regions),
            "tier": rng.choice(tiers),
            "units": rng.randint(2, 45),
            "ok": rng.choice((0, 1)),
        }
        for i in range(n_rows)
    ]
    schema = f"CREATE TABLE {tbl} (id INT, region TEXT, tier TEXT, units INT, ok INT);"
    inserts = "\n".join(
        f"({r['id']}, '{r['region']}', '{r['tier']}', {r['units']}, {r['ok']})" for r in rows
    )
    q_kind = rng.randrange(3)
    reg = rng.choice(regions)
    if q_kind == 0:
        ok_val = rng.choice((0, 1))
        ans = sum(r["units"] for r in rows if r["region"] == reg and r["ok"] == ok_val)
        query = f"SELECT COALESCE(SUM(units), 0) FROM {tbl} WHERE region='{reg}' AND ok={ok_val};"
    elif q_kind == 1:
        tier = rng.choice(tiers)
        ans = sum(1 for r in rows if r["region"] == reg and r["tier"] == tier)
        query = f"SELECT COUNT(*) FROM {tbl} WHERE region='{reg}' AND tier='{tier}';"
    else:
        matched = [r["id"] for r in rows if r["ok"] == 1]
        if matched:
            best = max((r for r in rows if r["ok"] == 1), key=lambda r: (r["units"], -r["id"]))
            ans = best["id"]
        else:
            ans = "NONE"
        query = f"SELECT id FROM {tbl} WHERE ok=1 ORDER BY units DESC, id ASC LIMIT 1;"
    prompt = f"Schema:\n{schema}\nRows:\n{inserts}\nQuery:\n{query}\nResult: "
    return {"prompt": prompt, "answer": str(ans), "family": "schema_sql"}


def _make_table_example(rng: random.Random, split: str) -> dict[str, str]:
    svcs = _pool(_SERVICES, split)
    regs = _pool(_REGIONS, split)
    n_rows = rng.randint(5, 9)
    rows = [
        {
            "key": f"{rng.choice(svcs)}-{i + 1}",
            "region": rng.choice(regs),
            "p95_ms": rng.randint(15, 280),
            "err": rng.randint(0, 18),
        }
        for i in range(n_rows)
    ]
    use_csv = rng.random() < 0.5
    if use_csv:
        lines = ["key,region,p95_ms,err"] + [
            f"{r['key']},{r['region']},{r['p95_ms']},{r['err']}" for r in rows
        ]
        body = "\n".join(lines)
        fmt = "CSV Table"
    else:
        lines = [
            "| key | region | p95_ms | err |",
            "|---|---|---|---|",
            *[f"| {r['key']} | {r['region']} | {r['p95_ms']} | {r['err']} |" for r in rows],
        ]
        body = "\n".join(lines)
        fmt = "Markdown Table"

    q_kind = rng.randrange(3)
    if q_kind == 0:
        thresh = rng.randint(60, 190)
        ans = sum(1 for r in rows if r["p95_ms"] > thresh)
        q = f"How many rows have p95_ms > {thresh}?"
    elif q_kind == 1:
        best = min(rows, key=lambda r: (r["p95_ms"], r["key"]))
        ans = best["key"]
        q = "Which key has the lowest p95_ms (break ties alphabetically)?"
    else:
        reg = rng.choice(regs)
        ans = sum(r["err"] for r in rows if r["region"] == reg)
        q = f"What is the total err across rows in region {reg}?"
    return {"prompt": f"{fmt}:\n{body}\n\nQuestion: {q}\nAnswer: ", "answer": str(ans), "family": "schema_table"}


def _make_json_example(rng: random.Random, split: str) -> dict[str, str]:
    svcs = _pool(_SERVICES, split)
    regs = _pool(_REGIONS, split)
    chosen = rng.sample(svcs, k=min(len(svcs), rng.randint(3, 5)))
    defaults = {
        "timeout_ms": rng.choice((100, 250, 500, 1000)),
        "retries": rng.randint(1, 5),
        "region": rng.choice(regs),
    }
    overrides = {}
    for svc in chosen:
        entry: dict[str, Any] = {"enabled": rng.choice((True, False))}
        if rng.random() < 0.65:
            entry["timeout_ms"] = rng.choice((150, 300, 450, 800, 1200))
        if rng.random() < 0.65:
            entry["retries"] = rng.randint(0, 6)
        if rng.random() < 0.50:
            entry["region"] = rng.choice(regs)
        overrides[svc] = entry

    cfg = {"defaults": defaults, "services": overrides}
    target = rng.choice(chosen)
    prop = rng.choice(("timeout_ms", "retries", "region"))
    eff_val = overrides[target].get(prop, defaults[prop])
    prompt = (
        f"Config JSON:\n{json.dumps(cfg, indent=2)}\n\n"
        f"Question: Using service override when present and defaults otherwise, what is the effective {prop} for {target}?\n"
        f"Answer: "
    )
    return {"prompt": prompt, "answer": str(eff_val), "family": "schema_json"}


def _make_log_example(rng: random.Random, split: str) -> dict[str, str]:
    svcs = _pool(_SERVICES, split)
    codes = _STATUS_CODES
    n_lines = rng.randint(6, 12)
    entries = []
    sec = rng.randint(10, 40)
    for i in range(n_lines):
        sec += rng.randint(1, 4)
        entries.append(
            {
                "ts": f"12:{sec // 60:02d}:{sec % 60:02d}",
                "req": f"r{200 + i}",
                "svc": rng.choice(svcs),
                "code": rng.choice(codes),
                "ms": rng.randint(8, 450),
            }
        )
    log_text = "\n".join(
        f"{e['ts']} req={e['req']} svc={e['svc']} status={e['code']} dur_ms={e['ms']}" for e in entries
    )
    q_kind = rng.randrange(3)
    if q_kind == 0:
        ans = sum(1 for e in entries if e["code"] >= 500)
        q = "How many log lines returned a 5xx server error (status >= 500)?"
    elif q_kind == 1:
        errs = [e for e in entries if e["code"] >= 400]
        ans = errs[-1]["req"] if errs else "NONE"
        q = "What is the req ID of the last error line (status >= 400), or NONE?"
    else:
        svc = rng.choice(svcs)
        matched = [e["ms"] for e in entries if e["svc"] == svc]
        ans = max(matched) if matched else 0
        q = f"What is the maximum dur_ms for svc={svc} (0 if absent)?"
    return {"prompt": f"Logs:\n{log_text}\n\nQuestion: {q}\nAnswer: ", "answer": str(ans), "family": "schema_logs"}


def generate_schema_tables_logs(
    out_path: Path,
    *,
    num_examples: int,
    split: str = "train",
    seed: int = 20261230,
    exclusions: Any = None,
) -> dict[str, Any]:
    """Generate `num_examples` deduplicated, verified schema/table/log items."""
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    makers = (_make_sql_example, _make_table_example, _make_json_example, _make_log_example)
    seen: set[bytes] = set()
    counts = {k: 0 for k in ("schema_sql", "schema_table", "schema_json", "schema_logs")}
    kept = skipped = 0

    with out_path.open("w", encoding="utf-8") as fh:
        idx = 0
        while kept < num_examples:
            row = makers[idx % len(makers)](rng, split)
            idx += 1
            h = hashlib.sha256(row["prompt"].encode()).digest()
            if h in seen:
                skipped += 1
                continue
            if exclusions is not None and exclusions.overlaps(row["prompt"]):
                skipped += 1
                continue
            seen.add(h)
            counts[row["family"]] += 1
            fh.write(json.dumps({"prompt": row["prompt"], "answer": row["answer"]}, ensure_ascii=False) + "\n")
            kept += 1

    return {"out": str(out_path), "split": split, "examples": kept, "skipped": skipped, "families": counts}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-examples", type=int, default=2000)
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--seed", type=int, default=20261230)
    args = p.parse_args(argv)
    print(json.dumps(generate_schema_tables_logs(args.out, num_examples=args.num_examples, split=args.split, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
