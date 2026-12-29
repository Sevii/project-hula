"""Lightweight versioning, cryptographic provenance, and lineage inspection for Project Hula.

Covers four explicit versioning axes without external MLOps dependencies:
  1. Tokenizer generation (`tokenizer_id` + `tokenizer_sha256`)
  2. Data generation (`manifest_schema_version`, `dataset_id`, `version`, file & exclusion digests)
  3. Checkpoint schema (`ckpt_schema_version`: 1 = legacy, 2 = standardized provenance)
  4. Model lineage (`parent` + ordered `lineage` chain embedded in `.pt` payloads & run summaries)

CLI:
  python -m shared.provenance inspect <ckpt|manifest|summary> [--json]
  python -m shared.provenance diff <ckpt_a> <ckpt_b> [--json]
  python -m shared.provenance verify <ckpt|manifest> [--tokenizer PATH] [--tokenizer-sha256 SHA]
  python -m shared.provenance audit-catalog [plans/training_curriculum_v1.yaml] [--json]
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

CKPT_SCHEMA_VERSION = 2
DATA_MANIFEST_SCHEMA_VERSION = 1

# Pinned known tokenizers -> human-readable generation IDs.
KNOWN_TOKENIZERS: dict[str, str] = {
    "de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d": "tok_v1",
    "fe6b10c901cfc66507f0322bf53fc190c54795de44749664d7eefbb09dd20b35": "gecko_16k",
}


def now_utc_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def tokenizer_id_for_sha(sha: str | None) -> str | None:
    if not sha:
        return None
    return KNOWN_TOKENIZERS.get(sha, f"tok_{sha[:12]}")


@functools.lru_cache(maxsize=8)
def git_info(cwd: str | None = None) -> dict[str, Any]:
    """Return git HEAD SHA and dirty flag, or None when running outside a git checkout."""
    target = cwd or os.getcwd()
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=target,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return {"git_sha": None, "git_dirty": None}
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=target,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        dirty: bool | None = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return {"git_sha": sha or None, "git_dirty": dirty}


def extract_tokenizer_sha(state: dict[str, Any]) -> str | None:
    """Resolve tokenizer SHA-256 from any checkpoint schema (v1 legacy or v2)."""
    prov = state.get("provenance")
    if isinstance(prov, dict) and prov.get("tokenizer_sha256"):
        return str(prov["tokenizer_sha256"])
    if state.get("tokenizer_sha256"):
        return str(state["tokenizer_sha256"])
    train_cfg = state.get("train_config")
    if isinstance(train_cfg, dict):
        if train_cfg.get("tokenizer_sha256"):
            return str(train_cfg["tokenizer_sha256"])
        tok_path = train_cfg.get("tokenizer_path")
        if tok_path and Path(tok_path).is_file():
            return sha256_file(Path(tok_path))
    return None


def extract_lineage(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a copy of the checkpoint's ancestry list."""
    prov = state.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("lineage"), list):
        return [dict(item) for item in prov["lineage"]]
    return []


def summarize_parent(
    parent_path: Path | str,
    parent_state: dict[str, Any] | None = None,
    *,
    parent_sha256: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build `(parent_record, inherited_lineage)` from a parent checkpoint path and loaded state."""
    p = Path(parent_path)
    sha = parent_sha256 or (sha256_file(p) if p.is_file() else None)
    state = parent_state or {}
    prov = state.get("provenance") if isinstance(state.get("provenance"), dict) else {}
    train_cfg = state.get("train_config") if isinstance(state.get("train_config"), dict) else {}
    parent_stage = prov.get("stage") or train_cfg.get("stage")
    parent_arch = state.get("arch") or prov.get("arch")
    parent_rec: dict[str, Any] = {
        "path": str(parent_path),
        "sha256": sha,
        "arch": parent_arch,
        "stage": parent_stage,
        "step": state.get("step"),
        "tokens_seen": state.get("tokens_seen"),
        "is_ema": bool(state.get("is_ema", False)),
        "tokenizer_sha256": extract_tokenizer_sha(state),
    }
    lineage = extract_lineage(state)
    lineage.append(
        {
            "arch": parent_arch,
            "stage": parent_stage,
            "run_id": prov.get("run_id") or train_cfg.get("run_name") or p.parent.name,
            "ckpt_path": str(parent_path),
            "ckpt_sha256": sha,
            "step": state.get("step"),
            "is_ema": bool(state.get("is_ema", False)),
            "tokenizer_sha256": parent_rec["tokenizer_sha256"],
            "manifest_sha256": state.get("manifest_sha256") or prov.get("manifest_sha256"),
        }
    )
    return parent_rec, lineage


def verify_parent_tokenizer(
    parent_state: dict[str, Any],
    tokenizer_path: Path | str | None = None,
    *,
    expected_sha256: str | None = None,
    vocab_size: int | None = None,
) -> str | None:
    """Verify tokenizer consistency between a parent checkpoint, tokenizer file, and expected digest.

    Raises `ValueError` on any mismatch. Returns the verified tokenizer SHA-256 (or None if unavailable).
    """
    file_sha = sha256_file(tokenizer_path) if tokenizer_path and Path(tokenizer_path).is_file() else None
    if expected_sha256 and file_sha and file_sha != expected_sha256:
        raise ValueError(
            f"Tokenizer file {tokenizer_path} sha256={file_sha} != expected {expected_sha256}"
        )
    resolved = expected_sha256 or file_sha
    parent_sha = extract_tokenizer_sha(parent_state)
    if parent_sha and resolved and parent_sha != resolved:
        raise ValueError(
            f"Parent checkpoint tokenizer sha256={parent_sha} != training tokenizer {resolved}"
        )
    if vocab_size is not None:
        mcfg = parent_state.get("model_config")
        if isinstance(mcfg, dict) and mcfg.get("vocab_size") not in (None, vocab_size):
            raise ValueError(
                f"Parent checkpoint vocab_size={mcfg.get('vocab_size')} != tokenizer vocab_size={vocab_size}"
            )
    return resolved or parent_sha


def build_provenance(
    *,
    arch: str,
    stage: str | None = None,
    recipe: str | None = None,
    run_id: str | None = None,
    tokenizer_path: Path | str | None = None,
    tokenizer_sha256: str | None = None,
    data_manifests: dict[str, Any] | None = None,
    parent_path: Path | str | None = None,
    parent_state: dict[str, Any] | None = None,
    parent_sha256: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized checkpoint provenance block."""
    tok_sha = tokenizer_sha256
    if tok_sha is None and tokenizer_path and Path(tokenizer_path).is_file():
        tok_sha = sha256_file(tokenizer_path)
    if tok_sha is None and parent_state is not None:
        tok_sha = extract_tokenizer_sha(parent_state)

    parent_rec = None
    lineage: list[dict[str, Any]] = []
    if parent_path is not None:
        parent_rec, lineage = summarize_parent(
            parent_path, parent_state, parent_sha256=parent_sha256
        )

    git = git_info()
    prov: dict[str, Any] = {
        "schema_version": CKPT_SCHEMA_VERSION,
        "arch": arch,
        "stage": stage,
        "recipe": recipe,
        "run_id": run_id,
        "created_utc": now_utc_iso(),
        "git_sha": git["git_sha"],
        "git_dirty": git["git_dirty"],
        "queue_batch_id": os.environ.get("HULA_QUEUE_BATCH_ID") or None,
        "queue_job_uid": os.environ.get("HULA_QUEUE_JOB_UID") or None,
        "tokenizer_id": tokenizer_id_for_sha(tok_sha),
        "tokenizer_sha256": tok_sha,
        "data_manifests": dict(data_manifests) if data_manifests else {},
        "parent": parent_rec,
        "lineage": lineage,
    }
    if extra:
        prov.update(extra)
    return prov


def build_data_manifest(
    *,
    dataset_id: str,
    version: str,
    out_dir: Path | str,
    file_names: list[str],
    seed: int | None = None,
    generator_path: Path | str | None = None,
    tokenizer_path: Path | str | None = None,
    tokenizer_sha256: str | None = None,
    renderer_version: str | None = None,
    parent_datasets: dict[str, str] | None = None,
    excluded_rosters: dict[str, str] | None = None,
    row_counts: dict[str, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized, content-addressed data generation manifest."""
    root = Path(out_dir)
    tok_sha = tokenizer_sha256
    if tok_sha is None and tokenizer_path and Path(tokenizer_path).is_file():
        tok_sha = sha256_file(tokenizer_path)
    gen_sha = sha256_file(generator_path) if generator_path and Path(generator_path).is_file() else None
    files: dict[str, dict[str, Any]] = {}
    for rel in sorted(file_names):
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Expected dataset file missing: {fp}")
        entry: dict[str, Any] = {
            "sha256": sha256_file(fp),
            "bytes": fp.stat().st_size,
        }
        if row_counts and rel in row_counts:
            entry["rows"] = int(row_counts[rel])
        files[rel] = entry

    git = git_info()
    manifest: dict[str, Any] = {
        "manifest_schema_version": DATA_MANIFEST_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "version": version,
        "created_utc": now_utc_iso(),
        "git_sha": git["git_sha"],
        "git_dirty": git["git_dirty"],
        "generator_sha256": gen_sha,
        "seed": seed,
        "tokenizer_id": tokenizer_id_for_sha(tok_sha),
        "tokenizer_sha256": tok_sha,
        "renderer_version": renderer_version,
        "parent_datasets": dict(parent_datasets) if parent_datasets else {},
        "excluded_rosters": dict(excluded_rosters) if excluded_rosters else {},
        "files": files,
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_data_manifest(
    out_dir: Path | str,
    manifest: dict[str, Any],
    *,
    filename: str = "manifest.json",
    overwrite: bool = False,
) -> Path:
    """Atomically write a data manifest. Refuses to overwrite an existing release unless overwrite=True."""
    dest = Path(out_dir) / filename
    if dest.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite released manifest {dest}. Bump the data version directory instead."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def verify_data_manifest(
    manifest_path: Path | str,
    *,
    expected_manifest_sha256: str | None = None,
    expected_tokenizer_sha256: str | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Verify both standardized (v1) and legacy Hula data manifests on disk."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    actual_sha = sha256_file(path)
    if expected_manifest_sha256 and actual_sha != expected_manifest_sha256:
        raise ValueError(f"Manifest {path} sha256={actual_sha} != expected {expected_manifest_sha256}")

    data = json.loads(path.read_text(encoding="utf-8"))
    tok_sha = data.get("tokenizer_sha256") or data.get("tokenizer")
    if expected_tokenizer_sha256 and tok_sha and tok_sha != expected_tokenizer_sha256:
        raise ValueError(
            f"Manifest {path} tokenizer={tok_sha} != expected {expected_tokenizer_sha256}"
        )

    checked_files: dict[str, str] = {}
    if verify_files:
        root = path.parent
        # Format A: standardized `files: {name: {sha256, bytes}}` or legacy `files: {name: sha256}`
        if isinstance(data.get("files"), dict):
            for rel, meta in data["files"].items():
                expected = meta["sha256"] if isinstance(meta, dict) else meta
                if not isinstance(expected, str):
                    continue
                fp = root / rel
                if not fp.is_file():
                    raise FileNotFoundError(f"Manifest file missing: {fp}")
                got = sha256_file(fp)
                if got != expected:
                    raise ValueError(f"SHA-256 mismatch for {fp}: {got} != {expected}")
                checked_files[rel] = got
        # Format B: pretraining shard manifest `sha256: {relpath: digest}`
        elif isinstance(data.get("sha256"), dict):
            for rel, expected in data["sha256"].items():
                fp = root / rel
                if not fp.is_file():
                    raise FileNotFoundError(f"Shard file missing: {fp}")
                got = sha256_file(fp)
                if got != expected:
                    raise ValueError(f"SHA-256 mismatch for {fp}: {got} != {expected}")
                checked_files[rel] = got
        # Format C: maze_rollouts_v3 `train_rollouts_sha256`
        elif isinstance(data.get("train_rollouts_sha256"), str):
            fp = root / "train_rollouts.jsonl"
            if not fp.is_file():
                raise FileNotFoundError(f"Rollout file missing: {fp}")
            got = sha256_file(fp)
            if got != data["train_rollouts_sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch for {fp}: {got} != {data['train_rollouts_sha256']}"
                )
            checked_files["train_rollouts.jsonl"] = got

    return {
        "manifest_path": str(path),
        "manifest_sha256": actual_sha,
        "dataset_id": data.get("dataset_id") or data.get("recipe") or path.parent.name,
        "version": data.get("version") or data.get("recipe"),
        "tokenizer_sha256": tok_sha,
        "tokenizer_id": tokenizer_id_for_sha(tok_sha),
        "files_verified": len(checked_files),
    }


def append_registry_entry(registry_path: Path | str, entry: dict[str, Any]) -> None:
    """Append one immutable JSONL provenance record under an exclusive file lock."""
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def inspect_artifact(path: Path | str) -> dict[str, Any]:
    """Inspect a `.pt` checkpoint or `.json` manifest/summary and return normalized provenance."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Artifact not found: {p}")
    digest = sha256_file(p)
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        kind = "manifest" if ("files" in data or "sha256" in data or "manifest_schema_version" in data) else "json"
        tok_sha = data.get("tokenizer_sha256") or data.get("tokenizer")
        return {
            "kind": kind,
            "path": str(p),
            "sha256": digest,
            "dataset_id": data.get("dataset_id") or data.get("recipe") or data.get("arch"),
            "version": data.get("version") or data.get("manifest_schema_version"),
            "tokenizer_id": tokenizer_id_for_sha(tok_sha),
            "tokenizer_sha256": tok_sha,
            "provenance": data.get("provenance"),
            "keys": sorted(data.keys()),
        }

    state = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    tok_sha = extract_tokenizer_sha(state)
    train_cfg = state.get("train_config") if isinstance(state.get("train_config"), dict) else {}
    model_cfg = state.get("model_config") if isinstance(state.get("model_config"), dict) else {}
    prov = state.get("provenance") if isinstance(state.get("provenance"), dict) else {}
    return {
        "kind": "checkpoint",
        "path": str(p),
        "sha256": digest,
        "ckpt_schema_version": int(state.get("ckpt_schema_version", 1)),
        "arch": state.get("arch") or model_cfg.get("arch"),
        "step": state.get("step"),
        "tokens_seen": state.get("tokens_seen"),
        "is_ema": bool(state.get("is_ema", False)),
        "stage": prov.get("stage") or train_cfg.get("stage"),
        "recipe": prov.get("recipe") or train_cfg.get("recipe"),
        "run_id": prov.get("run_id") or train_cfg.get("run_name"),
        "tokenizer_id": tokenizer_id_for_sha(tok_sha),
        "tokenizer_sha256": tok_sha,
        "manifest_sha256": state.get("manifest_sha256") or prov.get("manifest_sha256"),
        "git_sha": prov.get("git_sha"),
        "git_dirty": prov.get("git_dirty"),
        "queue_batch_id": prov.get("queue_batch_id"),
        "data_manifests": prov.get("data_manifests", {}),
        "parent": prov.get("parent"),
        "lineage": extract_lineage(state),
        "model_config": model_cfg,
        "train_config": train_cfg,
    }


def diff_checkpoints(path_a: Path | str, path_b: Path | str) -> dict[str, Any]:
    """Compare architecture, model/train configs, tokenizer, and lineage of two checkpoints."""
    a = inspect_artifact(path_a)
    b = inspect_artifact(path_b)

    def _dict_diff(da: dict[str, Any], db: dict[str, Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(set(da) | set(db)):
            va, vb = da.get(k), db.get(k)
            if va != vb:
                out[k] = {"a": va, "b": vb}
        return out

    summary_keys = (
        "arch",
        "ckpt_schema_version",
        "stage",
        "recipe",
        "step",
        "tokens_seen",
        "is_ema",
        "tokenizer_id",
        "tokenizer_sha256",
        "manifest_sha256",
        "git_sha",
        "queue_batch_id",
    )
    return {
        "a": {"path": a["path"], "sha256": a["sha256"]},
        "b": {"path": b["path"], "sha256": b["sha256"]},
        "summary_diff": _dict_diff({k: a.get(k) for k in summary_keys}, {k: b.get(k) for k in summary_keys}),
        "model_config_diff": _dict_diff(a.get("model_config") or {}, b.get("model_config") or {}),
        "train_config_diff": _dict_diff(a.get("train_config") or {}, b.get("train_config") or {}),
        "lineage_depth": {"a": len(a.get("lineage") or []), "b": len(b.get("lineage") or [])},
    }


def audit_catalog(catalog_path: Path | str, root: Path | str | None = None) -> dict[str, Any]:
    """Verify pinned SHA-256 digests in a curriculum catalog YAML against local disk."""
    import yaml

    cat_path = Path(catalog_path)
    base = Path(root) if root else Path.cwd()
    doc = yaml.safe_load(cat_path.read_text(encoding="utf-8"))

    checked: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    def _check_file(label: str, rel_path: str, expected: str) -> None:
        fp = base / rel_path
        if not fp.is_file():
            missing.append({"label": label, "path": rel_path, "expected": expected})
            return
        got = sha256_file(fp)
        rec = {"label": label, "path": rel_path, "expected": expected, "actual": got}
        if got == expected:
            checked.append(rec)
        else:
            mismatches.append(rec)

    def _walk(node: Any, prefix: str = "") -> None:
        if not isinstance(node, dict):
            return
        if "release" in node and "manifest_sha256" in node:
            _check_file(f"{prefix}.manifest", f"{node['release']}/manifest.json", str(node["manifest_sha256"]))
        if "route_pool" in node and "route_manifest_sha256" in node:
            _check_file(f"{prefix}.route_manifest", f"{node['route_pool']}/manifest.json", str(node["route_manifest_sha256"]))
        for k, v in node.items():
            if k.endswith("_sha256") and isinstance(v, str):
                stem = k.removesuffix("_sha256")
                if stem in node and isinstance(node[stem], str):
                    _check_file(f"{prefix}.{stem}", node[stem], v)
            elif isinstance(v, dict):
                _walk(v, f"{prefix}.{k}" if prefix else k)

    _walk(doc)
    return {
        "catalog": str(cat_path),
        "ok": len(mismatches) == 0,
        "verified": len(checked),
        "missing_local": len(missing),
        "mismatches": mismatches,
        "missing": missing,
    }


def _print_inspect(info: dict[str, Any]) -> None:
    print(f"[{info['kind']}] {info['path']}")
    print(f"  sha256:    {info['sha256']}")
    if info["kind"] == "checkpoint":
        print(f"  schema:    v{info['ckpt_schema_version']} | arch={info['arch']} | stage={info['stage']} | is_ema={info['is_ema']}")
        print(f"  progress:  step={info['step']} | tokens_seen={info['tokens_seen']}")
        print(f"  tokenizer: {info['tokenizer_id']} ({info['tokenizer_sha256']})")
        if info.get("git_sha"):
            print(f"  git:       {info['git_sha'][:12]} (dirty={info.get('git_dirty')})")
        if info.get("queue_batch_id"):
            print(f"  queue:     {info['queue_batch_id']}")
        if info.get("manifest_sha256"):
            print(f"  manifest:  {info['manifest_sha256']}")
        if info.get("data_manifests"):
            print(f"  datasets:  {json.dumps(info['data_manifests'], sort_keys=True)}")
        lineage = info.get("lineage") or []
        if lineage:
            print(f"  lineage ({len(lineage)} ancestor(s)):")
            for idx, anc in enumerate(lineage, 1):
                sha = (anc.get("ckpt_sha256") or "unknown")[:12]
                print(f"    {idx}. {anc.get('arch')} | {anc.get('stage')} | step={anc.get('step')} | ema={anc.get('is_ema')} | {sha} ({anc.get('ckpt_path')})")
    else:
        print(f"  dataset:   {info.get('dataset_id')} | version={info.get('version')}")
        print(f"  tokenizer: {info.get('tokenizer_id')} ({info.get('tokenizer_sha256')})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect, diff, and verify Project Hula model/data provenance.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect a checkpoint or data manifest")
    p_insp.add_argument("path", type=Path)
    p_insp.add_argument("--json", action="store_true", dest="as_json")

    p_diff = sub.add_parser("diff", help="Diff two checkpoints' configs and lineage")
    p_diff.add_argument("path_a", type=Path)
    p_diff.add_argument("path_b", type=Path)
    p_diff.add_argument("--json", action="store_true", dest="as_json")

    p_ver = sub.add_parser("verify", help="Verify a data manifest or checkpoint tokenizer consistency")
    p_ver.add_argument("path", type=Path)
    p_ver.add_argument("--tokenizer", type=Path, default=None)
    p_ver.add_argument("--tokenizer-sha256", type=str, default=None)
    p_ver.add_argument("--manifest-sha256", type=str, default=None)
    p_ver.add_argument("--json", action="store_true", dest="as_json")

    p_cat = sub.add_parser("audit-catalog", help="Verify local pinned SHA-256 digests in a curriculum catalog YAML")
    p_cat.add_argument("catalog", type=Path, nargs="?", default=Path("plans/training_curriculum_v1.yaml"))
    p_cat.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        info = inspect_artifact(args.path)
        if args.as_json:
            slim = {k: v for k, v in info.items() if k not in ("model_config", "train_config")}
            print(json.dumps(slim, indent=2, sort_keys=True))
        else:
            _print_inspect(info)
        return 0

    if args.cmd == "diff":
        res = diff_checkpoints(args.path_a, args.path_b)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "verify":
        if args.path.suffix == ".json":
            res = verify_data_manifest(
                args.path,
                expected_manifest_sha256=args.manifest_sha256,
                expected_tokenizer_sha256=args.tokenizer_sha256
                or (sha256_file(args.tokenizer) if args.tokenizer else None),
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0
        state = torch.load(args.path, map_location="cpu", weights_only=False, mmap=True)
        tok_sha = verify_parent_tokenizer(
            state, args.tokenizer, expected_sha256=args.tokenizer_sha256
        )
        res = {
            "ok": True,
            "path": str(args.path),
            "sha256": sha256_file(args.path),
            "ckpt_schema_version": int(state.get("ckpt_schema_version", 1)),
            "tokenizer_id": tokenizer_id_for_sha(tok_sha),
            "tokenizer_sha256": tok_sha,
        }
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "audit-catalog":
        res = audit_catalog(args.catalog)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
