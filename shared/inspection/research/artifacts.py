"""Shared, model-free capture format."""

import hashlib
import json
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

NAME = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,120}")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(info):
    return hashlib.sha256(
        json.dumps(info, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")


@contextmanager
def publish(target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent, prefix=".building-") as tmp:
        work = Path(tmp)
        yield work
        work.rename(target)


def file_at(root, name):
    if not NAME.fullmatch(name):
        raise ValueError("Invalid artifact name")
    path = root / name
    if path.is_symlink():
        raise ValueError("Invalid artifact link")
    return path


@lru_cache(maxsize=256)
def _verify(path, stamp, size, checksum):
    if digest(path) != checksum:
        raise ValueError("Capture checksum mismatch")


def checked(root, meta, name):
    path = file_at(root, name)
    stat = path.stat()
    _verify(path, stat.st_mtime_ns, stat.st_size, meta["files"][name])
    return path


def matrix(root, meta, site):
    if site not in meta["sites"]:
        raise ValueError("Unknown site")
    array = np.load(
        checked(root, meta, site + ".npy"), mmap_mode="r", allow_pickle=False
    )
    if array.dtype != np.float32 or array.shape != (meta["count"], meta["sites"][site]):
        raise ValueError("Capture dimensions disagree")
    return array


def signature(meta, site):
    return {
        k: meta[k]
        for k in ("arch", "checkpoint", "tokenizer", "depth", "mode", "schema")
    } | {"site": site, "width": meta["sites"][site], "normalization": "raw"}
