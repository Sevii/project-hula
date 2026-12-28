"""Read-only, bounded queries over published research artifacts. No torch imports."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from shared.inspection.research.artifacts import checked, file_at, matrix, signature

ID = re.compile("[a-f0-9]{24}")


def catalog(runs):
    root = runs.resolve()
    found = {}
    errors = 0
    for manifest in root.rglob("research/*/*/manifest.json"):
        path = manifest.parent
        if (
            not ID.fullmatch(path.name)
            or path.resolve() != path
            or manifest.is_symlink()
        ):
            continue
        try:
            meta = json.loads(manifest.read_text())
            if (
                meta["id"] != path.name
                or meta["schema"] != 1
                or not 1 <= meta["count"] <= 8192
                or meta["split"] not in ("diagnostic", "discovery", "test", "val")
            ):
                raise ValueError("Unrecognized capture")
            run = path.parents[2]
            desc = {
                k: meta[k]
                for k in (
                    "id",
                    "arch",
                    "mode",
                    "depth",
                    "step",
                    "ema",
                    "created",
                    "split",
                    "count",
                    "sites",
                    "width",
                )
            }
            desc["run"] = str(run.relative_to(root))
            desc["dictionaries"] = {}
            for fp in sorted((run / "features" / path.name).glob("*/manifest.json")):
                if fp.resolve() != fp or not ID.fullmatch(fp.parent.name):
                    continue
                try:
                    f = json.loads(fp.read_text())
                    if (
                        f["capture"] != path.name
                        or f["id"] != fp.parent.name
                        or f["provenance"]["signature"] != signature(meta, f["site"])
                    ):
                        raise ValueError("Unaligned dictionary")
                    desc["dictionaries"][f["id"]] = {
                        "width": f["width"],
                        "site": f["site"],
                        "k": f["provenance"].get("k"),
                        "metrics": f.get("metrics", {}),
                        "discovery": f.get("discovery"),
                        "test": f.get("test"),
                    }
                except (OSError, KeyError, ValueError, TypeError):
                    errors += 1
            found[path.name] = (path, meta, desc)
        except (OSError, KeyError, ValueError, TypeError):
            errors += 1
    return found, errors


def number(params, key, default, limit):
    n = int(params.get(key, default))
    if not 0 <= n < limit:
        raise ValueError(f"Invalid {key}")
    return n


@lru_cache(maxsize=12)
def tokens(file, checksum):
    return pq.read_table(file).to_pylist()


@lru_cache(maxsize=3)
def sparse(file, checksum, n, width):
    if width * n > 36_000_000:
        raise ValueError("Use a smaller exploration capture")
    t = pq.read_table(file)
    rows, cols, values = (t[k].to_numpy() for k in ("row", "unit", "value"))
    if (rows < 0).any() or (cols < 0).any() or not np.isfinite(values).all():
        raise ValueError("Invalid feature index")
    arr = np.zeros((n, width), dtype=np.float32)
    arr[rows, cols] = values
    return arr


def dictionary(path, meta, desc, key):
    if key not in desc["dictionaries"]:
        raise ValueError("Unknown dictionary")
    root = path.parents[2] / "features" / meta["id"] / key
    if root.resolve() != root:
        raise ValueError("Invalid feature path")
    info = json.loads(file_at(root, "manifest.json").read_text())
    file = checked(root, info, "features.parquet")
    labels = json.loads(checked(root, info, "labels.json").read_text())
    decoder = np.load(
        checked(root, info, "decoder.npy"), mmap_mode="r", allow_pickle=False
    )
    arr = sparse(file, info["files"][file.name], meta["count"], info["width"])
    return arr, labels, decoder, file, info["files"][file.name]


def statistics(values, rows):
    result = []
    for i in range(0, values.shape[1], 256):
        block = values[rows, i : i + 256]
        mag = np.abs(block)
        result.append(
            np.stack([mag.mean(0), mag.max(0), block.std(0), (block != 0).mean(0)])
        )
    return np.concatenate(result, axis=1)


@lru_cache(maxsize=32)
def cached_statistics(file, checksum, n, width, encoded, selection):
    values = (
        sparse(file, checksum, n, width)
        if encoded
        else np.load(file, mmap_mode="r", allow_pickle=False)
    )
    return statistics(values, np.frombuffer(selection, dtype=np.int64))


def cosine(a, b):
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / scale, -1, 1)) if scale else None


def compare(a, b):
    union = (a != 0) | (b != 0)
    return {
        "correlation": cosine(a - a.mean(), b - b.mean()),
        "overlap": float(np.mean(((a != 0) & (b != 0))[union]))
        if union.any()
        else None,
    }


def query(entry, p):
    root, meta, desc = entry
    file = checked(root, meta, "tokens.parquet")
    data = tokens(file, meta["files"][file.name])
    if len(data) != meta["count"]:
        raise ValueError("Token count mismatch")
    key = p.get("sae")
    site = p.get("site", next(iter(meta["sites"])))
    labels = {}
    if key:
        arr, labels, decoder, source, checksum = dictionary(root, meta, desc, key)
        site = desc["dictionaries"][key]["site"]
    else:
        arr = matrix(root, meta, site)
        source = root / (site + ".npy")
        checksum = meta["files"][source.name]
    n, width = arr.shape
    if width * n > 36_000_000:
        raise ValueError("Use a smaller exploration capture")
    groups = {}
    for i, t in enumerate(data):
        groups.setdefault(t["sample"], []).append(i)
    first = number(p, "first", 0, n)
    last = number(p, "last", n - 1, n)
    if first > last:
        raise ValueError("Invalid token range")
    search = p.get("q", "").casefold()
    docs = [
        s
        for s, indices in groups.items()
        if (not p.get("domain") or data[indices[0]]["domain"] == p["domain"])
        and (
            search in s.casefold()
            or search in "".join(data[i]["piece"] for i in indices).casefold()
        )
    ]
    rows = np.array(
        [
            i
            for s in docs
            for i in groups[s]
            if first <= i <= last
            and (not p.get("token") or str(data[i]["token"]) == p["token"])
        ],
        dtype=int,
    )
    result = {
        "domains": sorted({t["domain"] for t in data}),
        "count": len(rows),
        "width": width,
        "site": site,
    }
    if not len(rows):
        return result
    row = number(p, "row", rows[0], n)
    if row not in rows:
        row = int(rows[0])
    sample = data[row]["sample"]
    sample_rows = groups[sample]
    offset = number(
        p, "offset", max(0, (data[row]["pos"] // 32) * 32), len(sample_rows)
    )
    if not offset <= data[row]["pos"] < offset + 32:
        offset = data[row]["pos"] // 32 * 32
    window = sample_rows[offset : offset + 32]
    active = set(rows.tolist())
    starts = [
        {"name": s, "row": i}
        for s in docs
        if (i := next((j for j in groups[s] if j in active), None)) is not None
    ]
    avg, peak, std, rate = cached_statistics(
        source,
        checksum,
        n,
        width,
        bool(key),
        rows.astype(np.int64, copy=False).tobytes(),
    )
    scores = {
        "mean": avg,
        "peak": peak,
        "std": std,
        "rate": rate,
        "value": arr[row],
        "negative": arr[row],
        "magnitude": np.abs(arr[row]),
    }
    sort = p.get("sort", "mean")
    if sort not in scores:
        raise ValueError("Unknown sort")
    order = np.argsort(
        scores[sort] if sort == "negative" else -scores[sort], kind="stable"
    )
    term = p.get("find", "").lower()
    if term:
        order = [
            int(i)
            for i in order
            if (
                str(i) == term
                if term.isdecimal()
                else term in labels.get(str(i), {}).get("label", "").lower()
            )
        ]
    if not len(order):
        return result | {"noUnits": True}
    page = number(p, "page", 0, (len(order) + 15) // 16)
    ranked = [int(i) for i in order[page * 16 : page * 16 + 16]]
    unit = number(p, "unit", ranked[0], width)
    shown = ([unit] + [i for i in ranked if i != unit])[:14]
    cells = arr[np.ix_(window, shown)].T.tolist()
    headings = [f"#{i}" for i in shown]
    rounds = []
    if not key and re.match(r"core\d+\.r\d+\.", site):
        rounds = [
            s
            for s in meta["sites"]
            if re.sub(r"\.r\d+\.", ".", s) == re.sub(r"\.r\d+\.", ".", site)
        ]
        if p.get("rounds") and len(rounds) > 1:
            headings = rounds[:64]
            cells = [matrix(root, meta, s)[window, unit].tolist() for s in headings]
    vector = arr[:, unit]
    x = vector[rows]
    hist, edges = np.histogram(vector, bins=24)
    counts = np.histogram(x, bins=edges)[0]
    result.update(
        row=row,
        unit=unit,
        sample=sample,
        samples=starts,
        offset=offset,
        previous=next((i for i in reversed(sample_rows[:offset]) if i in active), None),
        following=next((i for i in sample_rows[offset + 32 :] if i in active), None),
        length=len(sample_rows),
        rounds=len(rounds),
        headings=headings,
        cells=cells,
        window=[data[i] | {"row": i, "match": i in active} for i in window],
        matches=len(order),
        page=page,
        ranked=[
            {
                "unit": i,
                "score": float(scores[sort][i]),
                "value": float(arr[row, i]),
                "label": labels.get(str(i), {}).get("label", ""),
            }
            for i in ranked
        ],
        label=labels.get(str(unit)),
        value=float(vector[row]),
        hist=hist.tolist(),
        edges=edges.tolist(),
        counts=counts.tolist(),
        mean=float(x.mean()),
        std=float(x.std()),
        zero=int((x == 0).sum()),
        quantiles=np.quantile(x, [0, 0.5, 0.95, 1]).tolist(),
    )
    if p.get("export"):
        result["table"] = [
            [
                int(i),
                float(avg[i]),
                float(peak[i]),
                float(std[i]),
                float(rate[i]),
                float(arr[row, i]),
            ]
            for i in order
        ]

    def example(i):
        members = groups[data[i]["sample"]]
        j = data[i]["pos"]
        return {
            "row": int(i),
            "value": float(vector[i]),
            "sample": data[i]["sample"],
            "piece": data[i]["piece"],
            "left": "".join(data[k]["piece"] for k in members[max(0, j - 6) : j]),
            "right": "".join(data[k]["piece"] for k in members[j + 1 : j + 6]),
        }

    pool = rows
    if "bin" in p:
        i = number(p, "bin", 0, 24)
        pool = rows[
            (x >= edges[i]) & ((x < edges[i + 1]) if i < 23 else (x <= edges[i + 1]))
        ]

    def diverse(selected):
        seen = set()
        out = []
        for r in selected:
            if data[r]["sample"] not in seen:
                seen.add(data[r]["sample"])
                out.append(example(r))
            if len(out) == 5:
                break
        return out

    sorted_rows = pool[np.argsort(vector[pool])]
    result["examples"] = {
        "Highest": diverse(sorted_rows[::-1]),
        "Lowest": diverse(sorted_rows),
        "Middle": diverse(pool[np.argsort(abs(vector[pool] - np.median(vector[pool])))])
        if len(pool)
        else [],
    }
    rule = labels.get(str(unit), {})
    if "token" in rule and "author" not in rule:
        predicted = np.array(
            [data[i]["token"] == rule["token"] for i in pool], dtype=bool
        )
        observed = vector[pool] > rule["threshold"]
        result["examples"]["Predicted but inactive"] = diverse(
            pool[predicted & ~observed]
        )
        result["examples"]["Active without predicted token"] = diverse(
            pool[~predicted & observed]
        )
    if key and "other" in p:
        other_key = p.get("otherSae", key)
        values, notes, directions, _, _ = dictionary(root, meta, desc, other_key)
        other = number(p, "other", 0, values.shape[1])
        b = values[rows, other]
        both = (x != 0) & (b != 0)
        result["comparison"] = compare(x, b) | {
            "other": other,
            "label": notes.get(str(other)),
            "values": values[window, other].tolist(),
            "shared": int(both.sum()),
            "cosine": cosine(decoder[unit], directions[other])
            if site == desc["dictionaries"][other_key]["site"]
            else None,
        }
        for title, mask in [
            ("Shared", both),
            ("Only A", (x != 0) & (b == 0)),
            ("Only B", (x == 0) & (b != 0)),
        ]:
            mask &= np.isin(rows, pool)
            selection = rows[mask][np.argsort(-(x[mask] + b[mask]))]
            examples = diverse(selection)
            for item in examples:
                item["second"] = float(values[item["row"], other])
            result["examples"][title] = examples
    return result


class ResearchAPI:
    def __init__(self, runs: Path):
        self.runs = runs
        self.entries = {}

    def get(self, path, params):
        if path == "/api/research":
            self.entries, errors = catalog(self.runs)
            items = [desc for _, _, desc in self.entries.values()]
            return {
                "captures": sorted(
                    items, key=lambda d: (d["split"] != "diagnostic", -d["created"])
                ),
                "errors": errors,
            }
        if path != "/api/research/view":
            raise ValueError("Unknown research endpoint")
        identity = params.get("capture", "")
        if identity not in self.entries:
            self.entries, _ = catalog(self.runs)
        if identity not in self.entries:
            raise ValueError("Unknown capture")
        entry = self.entries[identity]
        if entry[0].resolve() != entry[0]:
            raise ValueError("Invalid capture path")
        return query(entry, params)
