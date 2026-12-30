"""Hash-verified Gemma 4 E2B donor weight extraction and S / E / F arm builder for Gemma-48M."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import torch
from tokenizers import Tokenizer

from models.gemma48.config import (
    GEMMA48_COPIED_EMBED_PARAMS,
    GEMMA48_COPIED_TOTAL_PARAMS,
    GEMMA48_DONOR_ID,
    GEMMA48_DONOR_LAYER_SCALAR,
    GEMMA48_DONOR_PREFIX,
    GEMMA48_DONOR_REVISION,
    GEMMA48_EXACT_PARAMS,
    GEMMA48_MATCHED_VOCAB_ROWS,
    Gemma48ModelConfig,
)
from models.gemma48.model import Gemma48Transformer
from shared.evaluation.manifest import digest, fingerprint
from shared.spectral_graft.pilot import inventory, tensor_hash

Gemma48Arm = Literal["S", "E", "F"]

DEFAULT_DONOR_CACHE = Path("outputs/spectral_graft/gemma_e2b_433813a")
DEFAULT_HULA_TOKENIZER = Path("data/lua_sft/tokenizer.json")
DEFAULT_QWEN_IDS = Path("outputs/spectral_graft/h100_starter_v1/qwen.pt")
DEFAULT_OVERLAP_AUDIT = Path("docs/audits/kestrel25_gemma_base_overlap_v1.json")
DEFAULT_PROBE_AUDIT = Path("docs/audits/gemma48_initialization_probe_v1.json")

PINNED_SHA256: dict[str, str] = {
    "config.json": "e5faef0dd1a8f2437f6010721146b85433eaa90e679ef011e803c7ffefae73b8",
    "header_json": "12740d6fe7a66b316040fa4d77471a8e1809498a71992b3364a6d5417d10662e",
    "tokenizer.json": "9cad58a1ba9824a35574be51e8c9dcc2164a662cdfe56b1b008e06a231f80f0b",
    "hula_tokenizer": "de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d",
    "embed.bf16": "378eba021b4d5501db9973ca13c8ce27e3616a4a212664b0a5a7812e5c1c668b",
    "layer0.input.part": "d30a3fc320bb71462bf7cdf0fbe68b3020acf3a30d469ba5de7d9815b885172e",
    "layer0.mlp.bf16": "f073ddcb1bb51a473edd0f352b79cbdcec3c3b7477aa7a79a8e694812ee1f6aa",
    "layer0.attn.part": "3575a08b989b846f3634e600ec11d242158ae05c8677244d2013234287b22d73",
    "source_ids": "214433a60b1109c1fc548f4076b7835ef059071a0f952364f4dcca6d30447e97",
    "matched_hula_ids": "26de27b7718c3ecdc6463fd1b94989a516d37775f972452cde05f2fb67e053ab",
    "matched_gemma_ids": "ec4c07f4cb1df3ad43ff08036c12b595603f47c0cf8a9610d2e53f45f4777aca",
}

LAYER0_PART_SPECS: tuple[tuple[str, int, int, tuple[str, ...]], ...] = (
    (
        "layer0.input.part",
        6_119_918_872,
        6_119_921_945,
        (
            "input_layernorm.weight",
            "layer_scalar",
        ),
    ),
    (
        "layer0.mlp.bf16",
        6_119_921_946,
        6_176_545_049,
        (
            "mlp.down_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        ),
    ),
    (
        "layer0.attn.part",
        6_178_117_914,
        6_192_287_001,
        (
            "post_attention_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "self_attn.k_norm.weight",
            "self_attn.k_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.q_proj.weight",
            "self_attn.v_proj.weight",
        ),
    ),
)

DONOR_LAYER0_SHAPES: dict[str, tuple[int, ...]] = {
    "input_layernorm.weight": (1536,),
    "layer_scalar": (1,),
    "mlp.down_proj.weight": (1536, 6144),
    "mlp.gate_proj.weight": (6144, 1536),
    "mlp.up_proj.weight": (6144, 1536),
    "post_attention_layernorm.weight": (1536,),
    "post_feedforward_layernorm.weight": (1536,),
    "pre_feedforward_layernorm.weight": (1536,),
    "self_attn.k_norm.weight": (256,),
    "self_attn.k_proj.weight": (256, 1536),
    "self_attn.o_proj.weight": (1536, 2048),
    "self_attn.q_norm.weight": (256,),
    "self_attn.q_proj.weight": (2048, 1536),
    "self_attn.v_proj.weight": (256, 1536),
}

DONOR_TRAINABLE_KEYS: tuple[str, ...] = tuple(
    sorted(k for k in DONOR_LAYER0_SHAPES if k != "layer_scalar")
)


def _verify_file(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing pinned donor asset: {path}")
    actual = digest(path)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: got {actual}, expected {expected_sha256}")


def _bf16_hash(tensor: torch.Tensor) -> str:
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 tensor, got {tensor.dtype}")
    raw = tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _byte_alphabet() -> dict[str, int]:
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    mapping = {chr(b): b for b in visible}
    for i, b in enumerate(sorted(set(range(256)) - visible)):
        mapping[chr(256 + i)] = b
    return mapping


def _load_verified_header(cache_dir: Path) -> tuple[dict[str, Any], int]:
    header_path = cache_dir / "header.part"
    if not header_path.is_file():
        raise FileNotFoundError(f"Missing safetensors header: {header_path}")
    with header_path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        raw = f.read(size)
    if len(raw) != size:
        raise ValueError("Truncated safetensors header")
    if hashlib.sha256(raw).hexdigest() != PINNED_SHA256["header_json"]:
        raise ValueError("Gemma safetensors header SHA-256 mismatch")
    return json.loads(raw), size + 8


def match_hula_gemma_rows(
    gemma_tokenizer_path: Path,
    hula_tokenizer_path: Path = DEFAULT_HULA_TOKENIZER,
    qwen_ids_path: Path = DEFAULT_QWEN_IDS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the exact audited 6,702 byte-exact Hula <-> Gemma 4 E2B vocabulary rows."""
    _verify_file(gemma_tokenizer_path, PINNED_SHA256["tokenizer.json"])
    _verify_file(hula_tokenizer_path, PINNED_SHA256["hula_tokenizer"])
    if not qwen_ids_path.is_file():
        raise FileNotFoundError(f"Missing archived Hula row order file: {qwen_ids_path}")
    q = torch.load(qwen_ids_path, map_location="cpu", weights_only=True)
    source_ids = q["ids"]
    if tensor_hash(source_ids) != PINNED_SHA256["source_ids"] or q.get("fit") != 5480:
        raise ValueError("Archived Hula row order or split changed")

    hula = Tokenizer.from_file(str(hula_tokenizer_path))
    hula.no_padding()
    hula.no_truncation()

    gemma = Tokenizer.from_file(str(gemma_tokenizer_path))
    gemma.no_padding()
    gemma.no_truncation()

    added = set(gemma.get_added_tokens_decoder())
    by_bytes: dict[bytes, int | None] = {}
    for piece, idx in gemma.get_vocab().items():
        if idx in added or re.fullmatch(
            r"<unused\d+>|<0x[0-9A-Fa-f]{2}>|\[multimodal\]", piece
        ):
            continue
        key = piece.replace("▁", " ").encode()
        by_bytes[key] = idx if key not in by_bytes else None

    alphabet = _byte_alphabet()
    hula_ids: list[int] = []
    gemma_ids: list[int] = []
    for i in source_ids.tolist():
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
        hula_ids.append(i)
        gemma_ids.append(j)

    hula_t = torch.tensor(hula_ids, dtype=torch.long)
    gemma_t = torch.tensor(gemma_ids, dtype=torch.long)
    if (
        len(hula_t) != GEMMA48_MATCHED_VOCAB_ROWS
        or tensor_hash(hula_t) != PINNED_SHA256["matched_hula_ids"]
        or tensor_hash(gemma_t) != PINNED_SHA256["matched_gemma_ids"]
        or gemma_t.unique().numel() != len(gemma_t)
        or hula_t.unique().numel() != len(hula_t)
    ):
        raise ValueError(f"Matched Hula/Gemma vocabulary mapping changed ({len(hula_t)} rows)")
    return hula_t, gemma_t


def load_donor_tensors(
    cache_dir: Path | str = DEFAULT_DONOR_CACHE,
    *,
    hula_tokenizer_path: Path | str = DEFAULT_HULA_TOKENIZER,
    qwen_ids_path: Path | str = DEFAULT_QWEN_IDS,
) -> dict[str, Any]:
    """Load and SHA-256 verify exact BF16 Gemma 4 E2B matched embeddings and layer-0 tensors."""
    cache = Path(cache_dir)
    _verify_file(cache / "config.json", PINNED_SHA256["config.json"])
    cfg_json = json.loads((cache / "config.json").read_text())["text_config"]
    if (
        cfg_json["hidden_size"] != 1536
        or cfg_json["intermediate_size"] != 6144
        or cfg_json["num_attention_heads"] != 8
        or cfg_json["num_key_value_heads"] != 1
        or cfg_json["head_dim"] != 256
        or cfg_json["sliding_window"] != 512
        or cfg_json["hidden_activation"] != "gelu_pytorch_tanh"
        or cfg_json["layer_types"][0] != "sliding_attention"
    ):
        raise ValueError("Unexpected Gemma 4 E2B text_config")

    header, data_offset = _load_verified_header(cache)
    hula_ids, gemma_ids = match_hula_gemma_rows(
        cache / "tokenizer.json",
        Path(hula_tokenizer_path),
        Path(qwen_ids_path),
    )

    emb_path = cache / "embed.bf16"
    _verify_file(emb_path, PINNED_SHA256["embed.bf16"])
    emb_spec = header["model.language_model.embed_tokens.weight"]
    if emb_spec["dtype"] != "BF16" or emb_spec["shape"] != [262144, 1536]:
        raise ValueError("Unexpected donor embedding specification")
    emb_storage = torch.from_file(
        str(emb_path), shared=False, size=262144 * 1536, dtype=torch.bfloat16
    ).reshape(262144, 1536)
    matched_embed_bf16 = emb_storage[gemma_ids].clone()
    if not matched_embed_bf16.isfinite().all():
        raise ValueError("Nonfinite donor embedding rows")

    layer0_bf16: dict[str, torch.Tensor] = {}
    for fname, range_start, range_end_incl, keys in LAYER0_PART_SPECS:
        part_path = cache / fname
        _verify_file(part_path, PINNED_SHA256[fname])
        raw_bytes = part_path.read_bytes()
        expected_len = range_end_incl - range_start + 1
        if len(raw_bytes) != expected_len:
            raise ValueError(f"Wrong byte length for {fname}: {len(raw_bytes)} != {expected_len}")
        for key in keys:
            full_key = GEMMA48_DONOR_PREFIX + key
            spec = header[full_key]
            expected_shape = list(DONOR_LAYER0_SHAPES[key])
            if spec["dtype"] != "BF16" or spec["shape"] != expected_shape:
                raise ValueError(f"Unexpected donor tensor spec for {full_key}: {spec}")
            s, e = spec["data_offsets"]
            abs_s = data_offset + s
            abs_e = data_offset + e - 1
            if abs_s < range_start or abs_e > range_end_incl:
                raise ValueError(f"Tensor {full_key} outside verified range of {fname}")
            rel_s = abs_s - range_start
            rel_e = abs_e - range_start + 1
            t = (
                torch.frombuffer(bytearray(raw_bytes[rel_s:rel_e]), dtype=torch.bfloat16)
                .reshape(expected_shape)
                .clone()
            )
            if not t.isfinite().all():
                raise ValueError(f"Nonfinite donor tensor {full_key}")
            layer0_bf16[key] = t

    scalar_val = float(layer0_bf16["layer_scalar"].float().item())
    if scalar_val != GEMMA48_DONOR_LAYER_SCALAR:
        raise ValueError(f"Unexpected layer_scalar {scalar_val} != {GEMMA48_DONOR_LAYER_SCALAR}")

    return {
        "donor": GEMMA48_DONOR_ID,
        "revision": GEMMA48_DONOR_REVISION,
        "source_prefix": GEMMA48_DONOR_PREFIX,
        "hula_ids": hula_ids,
        "gemma_ids": gemma_ids,
        "matched_embed_bf16": matched_embed_bf16,
        "layer0_bf16": layer0_bf16,
        "layer_scalar": scalar_val,
        "source_hashes": {
            "embed_matched_bf16": _bf16_hash(matched_embed_bf16),
            **{k: _bf16_hash(v) for k, v in sorted(layer0_bf16.items())},
        },
    }


@torch.no_grad()
def build_gemma48_arm(
    arm: Gemma48Arm,
    *,
    cfg: Gemma48ModelConfig | None = None,
    cache_dir: Path | str = DEFAULT_DONOR_CACHE,
    hula_tokenizer_path: Path | str = DEFAULT_HULA_TOKENIZER,
    qwen_ids_path: Path | str = DEFAULT_QWEN_IDS,
    donor: dict[str, Any] | None = None,
) -> tuple[Gemma48Transformer, dict[str, Any]]:
    """Build step-zero Gemma-48M arm (`S`, `E`, or `F`) and verify exact BF16 equality & untouched tensors."""
    if arm not in ("S", "E", "F"):
        raise ValueError(f"Unknown Gemma-48M arm {arm!r}; expected 'S', 'E', or 'F'")
    model_cfg = Gemma48ModelConfig() if cfg is None else copy.deepcopy(cfg)
    if (
        model_cfg.vocab_size != 8192
        or model_cfg.d_model != 1536
        or model_cfg.d_ff != 6144
        or model_cfg.n_q_heads != 8
        or model_cfg.n_kv_heads != 1
        or model_cfg.head_dim != 256
    ):
        raise ValueError("Gemma-48M donor arms require the canonical 47,980,548-parameter architecture")

    base = Gemma48Transformer(model_cfg)
    if base.count_parameters() != GEMMA48_EXACT_PARAMS:
        raise ValueError(f"Unexpected param count {base.count_parameters()} != {GEMMA48_EXACT_PARAMS}")
    base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    base_hash = fingerprint(inventory(base))

    model = copy.deepcopy(base)
    changed_tensors: list[str] = []
    copied_params = 0
    row_mask = torch.zeros(model_cfg.vocab_size, dtype=torch.bool)
    donor_meta: dict[str, Any] = {}

    if arm in ("E", "F"):
        bundle = (
            donor
            if donor is not None
            else load_donor_tensors(
                cache_dir,
                hula_tokenizer_path=hula_tokenizer_path,
                qwen_ids_path=qwen_ids_path,
            )
        )
        hula_ids: torch.Tensor = bundle["hula_ids"]
        matched_bf16: torch.Tensor = bundle["matched_embed_bf16"]
        row_mask[hula_ids] = True
        model.tok_emb.weight[hula_ids] = matched_bf16.to(model.tok_emb.weight.dtype)
        # Verify exact BF16 equality on matched rows and untouched values on unmatched rows.
        if not torch.equal(model.tok_emb.weight[hula_ids].to(torch.bfloat16), matched_bf16):
            raise ValueError("Copied embedding rows failed exact BF16 equality check")
        if not torch.equal(model.tok_emb.weight[~row_mask], base_state["tok_emb.weight"][~row_mask]):
            raise ValueError("Unmatched embedding rows were modified")
        changed_tensors.append("tok_emb.weight")
        copied_params += int(matched_bf16.numel())
        donor_meta = {
            "donor": bundle["donor"],
            "revision": bundle["revision"],
            "hula_ids_sha256": tensor_hash(hula_ids),
            "gemma_ids_sha256": tensor_hash(bundle["gemma_ids"]),
            "source_hashes": bundle["source_hashes"],
        }

        if arm == "F":
            layer0_bf16: dict[str, torch.Tensor] = bundle["layer0_bf16"]
            params = dict(model.named_parameters())
            for key in DONOR_TRAINABLE_KEYS:
                param_name = f"block.{key}"
                src_bf16 = layer0_bf16[key]
                target = params[param_name]
                if tuple(target.shape) != tuple(src_bf16.shape):
                    raise ValueError(f"Shape mismatch for {param_name}: {target.shape} vs {src_bf16.shape}")
                target.copy_(src_bf16.to(target.dtype))
                if not torch.equal(target.to(torch.bfloat16), src_bf16):
                    raise ValueError(f"Copied tensor {param_name} failed exact BF16 equality check")
                changed_tensors.append(param_name)
                copied_params += int(src_bf16.numel())

            scalar_bf16 = layer0_bf16["layer_scalar"]
            model.block.layer_scalar.fill_(float(scalar_bf16.float().item()))
            if not torch.equal(
                model.block.layer_scalar.reshape(1).to(torch.bfloat16), scalar_bf16
            ):
                raise ValueError("Copied layer_scalar failed exact BF16 equality check")
            changed_tensors.append("block.layer_scalar")

    # Verify every tensor NOT in changed_tensors is bit-for-bit identical to S.
    changed_set = set(changed_tensors)
    for k, v in model.state_dict().items():
        if k not in changed_set and not torch.equal(v, base_state[k]):
            raise ValueError(f"Unexpected modification to untouched tensor {k}")

    expected_copied = {
        "S": 0,
        "E": GEMMA48_COPIED_EMBED_PARAMS,
        "F": GEMMA48_COPIED_TOTAL_PARAMS,
    }[arm]
    if copied_params != expected_copied:
        raise ValueError(f"Copied param mismatch for {arm}: {copied_params} != {expected_copied}")

    meta = {
        "arm": arm,
        "trainable_params": model.count_parameters(),
        "copied_params": copied_params,
        "copied_fraction": copied_params / float(GEMMA48_EXACT_PARAMS),
        "matched_rows": int(row_mask.sum().item()),
        "unmatched_rows": int((~row_mask).sum().item()),
        "row_mask_sha256": tensor_hash(row_mask),
        "changed_tensors": sorted(changed_tensors),
        "layer_scalar": float(model.block.layer_scalar.item()),
        "base_weights_sha256": base_hash,
        "initial_weights_sha256": fingerprint(inventory(model)),
        **donor_meta,
    }
    return model, meta


__all__ = [
    "DEFAULT_DONOR_CACHE",
    "DEFAULT_HULA_TOKENIZER",
    "DEFAULT_OVERLAP_AUDIT",
    "DEFAULT_PROBE_AUDIT",
    "DEFAULT_QWEN_IDS",
    "DONOR_LAYER0_SHAPES",
    "DONOR_TRAINABLE_KEYS",
    "Gemma48Arm",
    "LAYER0_PART_SPECS",
    "PINNED_SHA256",
    "build_gemma48_arm",
    "load_donor_tensors",
    "match_hula_gemma_rows",
]
