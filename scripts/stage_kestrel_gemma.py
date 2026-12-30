"""Project the pinned Gemma 4 E2B base text embeddings for two Kestrel pilots."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts.kestrel_starter import TOKENIZER
from scripts.probe_external_grafts import (
    donor_rows,
    tokenizer,
    usable_rows,
    verify,
)
from scripts.stage_kestrel_bc import BUNDLE
from shared.evaluation.manifest import digest
from shared.spectral_graft.initialization import pca
from shared.spectral_graft.pilot import tensor_hash

AUDIT = Path("docs/audits/kestrel25_gemma_base_overlap_v1.json")
DONOR = "google/gemma-4-E2B"
REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
TENSOR = "model.language_model.embed_tokens.weight"
TABLE_SHA256 = "378eba021b4d5501db9973ca13c8ce27e3616a4a212664b0a5a7812e5c1c668b"


def check_header(path, pin):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size != pin["header_length"]:
            raise ValueError("Unexpected Gemma header size")
        raw = f.read(size)
    if hashlib.sha256(raw).hexdigest() != pin["header_sha256"]:
        raise ValueError("Gemma header changed")
    table = json.loads(raw)[TENSOR]
    start, end = table["data_offsets"]
    if (
        pin["donor"] != DONOR
        or pin["revision"] != REVISION
        or pin["tensor_name"] != TENSOR
        or table != pin["tensor"]
        or table["shape"] != [262144, 1536]
        or table["dtype"] != "BF16"
        or [start + size + 8, end + size + 7] != pin["absolute_byte_range_inclusive"]
        or end - start != pin["tensor_bytes"]
    ):
        raise ValueError("Wrong donor or tensor range")


def byte_alphabet():
    # Inverse of the ByteLevel mapping, including byte values that are not UTF-8.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    mapping = {chr(b): b for b in visible}
    for i, b in enumerate(sorted(set(range(256)) - visible)):
        mapping[chr(256 + i)] = b
    return mapping


def match_rows(path, q, pin):
    hula, _ = tokenizer(TOKENIZER, pin["hula_tokenizer_sha256"])
    verify(path, pin["tokenizer_sha256"])
    if tensor_hash(q["ids"]) != pin["source_ids_sha256"] or q["fit"] != 5480:
        raise ValueError("Wrong archived row order or split")
    gemma = Tokenizer.from_file(str(path))
    gemma.no_padding()
    gemma.no_truncation()
    added = set(gemma.get_added_tokens_decoder())
    by_bytes = {}
    for piece, idx in gemma.get_vocab().items():
        if idx in added or re.fullmatch(
            r"<unused\d+>|<0x[0-9A-Fa-f]{2}>|\[multimodal\]", piece
        ):
            continue
        key = piece.replace("▁", " ").encode()
        by_bytes[key] = idx if key not in by_bytes else None

    alphabet = byte_alphabet()
    fit = 0
    ids, donor = [], []
    for pos, i in enumerate(q["ids"].tolist()):
        raw = bytes(alphabet[c] for c in hula.id_to_token(i))
        j = by_bytes.get(raw)
        if j is None:
            continue
        text = raw.decode()
        if (
            hula.decode([i], skip_special_tokens=False) != text
            or gemma.decode([j], skip_special_tokens=False) != text
            or gemma.encode(text, add_special_tokens=False).ids != [j]
        ):
            continue
        ids.append(i)
        donor.append(j)
        fit += int(pos < q["fit"])
    ids, donor = torch.tensor(ids), torch.tensor(donor)
    if (
        tensor_hash(ids) != pin["matched_hula_sha256"]
        or tensor_hash(donor) != pin["matched_gemma_sha256"]
        or fit != pin["fit_rows"]
        or len(ids) - fit != pin["check_rows"]
        or len(ids) != pin["archived_strict_matches"]
        or donor.unique().numel() != len(ids)
    ):
        raise ValueError(
            f"Gemma row mapping changed ({len(ids)} matches, {fit} fit rows)"
        )
    return ids, donor, fit


@torch.no_grad()
def project(cache, *, with_basis=False):
    pin = json.loads(AUDIT.read_text())
    check_header(cache / "header.part", pin)
    q = torch.load(BUNDLE / "qwen.pt", map_location="cpu", weights_only=True)
    ids, donor, fit = match_rows(cache / "tokenizer.json", q, pin)
    table = cache / "embed.bf16"
    verify(table, TABLE_SHA256)
    rows = donor_rows(table, tuple(pin["tensor"]["shape"]), donor)
    good, counts = usable_rows({"gemma": rows})
    if not good.all():
        raise ValueError(f"Unusable Gemma rows {counts}")
    projected = pca(rows.unsqueeze(0), rows, fit, components=512)
    wide = projected.table.contiguous()
    if not wide.isfinite().all() or (wide[:, -128:].norm(dim=1) < 1e-9).any():
        raise ValueError("Degenerate Gemma projection")
    meta = {
        "donor": DONOR,
        "revision": REVISION,
        "tensor": TENSOR,
        "tensor_sha256": TABLE_SHA256,
        "audit_sha256": digest(AUDIT),
        "fit": fit,
        "check": len(ids) - fit,
        "hula_ids_sha256": tensor_hash(ids),
        "donor_ids_sha256": tensor_hash(donor),
        "min_row_norm": rows.norm(dim=1).min().item(),
        "projection_sha256": tensor_hash(wide),
    }
    result = {"ids": ids, "wide": wide, "fit": fit}
    if with_basis:
        return result, meta, projected.basis, rows
    return result, meta


if __name__ == "__main__":
    from scripts.stage_kestrel_width import stage

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    torch.set_num_threads(4)
    print(stage(p.parse_args().cache, gemma_project=project).resolve())
