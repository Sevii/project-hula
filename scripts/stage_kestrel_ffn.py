"""Construct the two projected Gemma FFNs without loading the language model."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import stage_kestrel_gemma as gemma
from scripts.stage_kestrel_width import stage as stage_width
from shared.evaluation.manifest import digest
from shared.spectral_graft.pilot import FFN_WEIGHTS, tensor_hash

HISTORY = Path("docs/audits/kestrel25_gemma_base_width_v1.json")
WORKER = "scripts/kestrel_ffn.py"
CONFIG_SHA = "e5faef0dd1a8f2437f6010721146b85433eaa90e679ef011e803c7ffefae73b8"
LAYER_SHA = (
    "f073ddcb1bb51a473edd0f352b79cbdcec3c3b7477aa7a79a8e694812ee1f6aa",
    "19cd217ba20edc6d4494d02f1e817340e3e39cc2c0923025d66120ff0dcfe152",
)
RIDGE = 0.1


def layer(cache, i):
    # Header hash and donor revision are checked by gemma.project.
    raw = (cache / "header.part").read_bytes()
    offset = int.from_bytes(raw[:8], "little") + 8
    header = json.loads(raw[8:offset])
    path = cache / f"layer{i}.mlp.bf16"
    gemma.verify(path, LAYER_SHA[i])
    elements = 1536 * 6144
    tensors = torch.from_file(str(path), size=elements * 3, dtype=torch.bfloat16)
    weights = {}
    for j, key in enumerate(("down", "gate", "up")):
        spec = header[f"model.language_model.layers.{i}.mlp.{key}_proj.weight"]
        dims = [1536, 6144] if key == "down" else [6144, 1536]
        if not j:
            start = spec["data_offsets"][0]
        lo = start + 2 * elements * j
        if spec != {
            "shape": dims,
            "dtype": "BF16",
            "data_offsets": [lo, lo + 2 * elements],
        }:
            raise ValueError("Wrong FFN range or layout")
        value = tensors[j * elements : (j + 1) * elements].reshape(dims).float()
        if not value.isfinite().all():
            raise ValueError("Nonfinite donor FFN")
        weights[key] = value
    return weights, [offset + start, offset + start + 6 * elements - 1]


def unit(x):
    return F.normalize(x, dim=-1) * x.size(-1) ** 0.5


def scaled(x, target):
    power = x.double().square().mean()
    if not power.isfinite() or power < 1e-20:
        raise ValueError("Degenerate projection")
    return x * (target / power.sqrt()).float()


def permutation(n):
    gen = torch.Generator().manual_seed(1729 + 301)
    ids = torch.arange(n)
    while True:
        p = torch.randperm(n, generator=gen)
        if not torch.any(p == ids):
            return p


@torch.no_grad()
def compress(weights, basis, rows, wide, fit, perm, width=1024):
    """Fit on isolated matched embeddings. No sequence or evaluation data enters the fit."""
    gate, up, down = (weights[k] for k in ("gate", "up", "down"))
    z = unit(rows)
    hidden = F.gelu(z @ gate.T, approximate="tanh") * (z @ up.T)
    out = basis.T @ down
    energy = hidden[:fit].square().mean(0) * out.square().sum(0)
    selected = energy.topk(width).indices.sort().values
    target = hidden @ out.T
    # Carry the same channels through all three matrices. Fit the output
    # projection around that prior to compensate for pruning and SiLU.
    wg, wu = [scaled(w[selected] @ basis, 0.02) for w in (gate, up)]
    prior = out[:, selected].T.contiguous()
    x = unit(wide)

    def features(a):
        return F.silu(a @ wg.T) * (a @ wu.T)

    h = features(x)
    initial = h @ prior
    y = scaled(target[:fit], initial[:fit].square().mean().sqrt())
    train = h[:fit].double()
    gram = train.T @ train
    gram.diagonal().add_(RIDGE * gram.diagonal().mean())
    delta = torch.linalg.solve(gram, train.T @ (y - initial[:fit]).double())
    wd = (prior + delta.float()).T.contiguous()

    def alignment(pred):
        return F.cosine_similarity(pred[fit:], target[fit:]).mean().item()

    metrics = {
        "selected_sha256": tensor_hash(selected),
        "selected": selected.tolist(),
        "energy_fraction": (energy[selected].sum() / energy.sum()).item(),
        "before_fit_cosine": alignment(initial),
        "fit_cosine_on_check_rows": alignment(h @ wd.T),
        "shuffle_cosine_on_check_rows": alignment(
            features(x[:, perm.argsort()]) @ wd.T[:, perm]
        ),
    }
    return (wg, wu, wd), metrics


@torch.no_grad()
def project(cache):
    gemma.verify(cache / "config.json", CONFIG_SHA)
    cfg = json.loads((cache / "config.json").read_text())["text_config"]
    if cfg["hidden_activation"] != "gelu_pytorch_tanh":
        raise ValueError("Unexpected Gemma nonlinearity")
    data, pin, basis, rows = gemma.project(cache, with_basis=True)
    history = json.loads(HISTORY.read_text())
    if history["manifest"]["stage"]["gemma"] != pin:
        raise ValueError("Did not reproduce historical G512")
    perm = permutation(512)
    tensors = {}
    metadata = {
        "layers": [],
        "ridge": RIDGE,
        "config_sha256": CONFIG_SHA,
        "basis_sha256": tensor_hash(basis),
        "permutation_sha256": tensor_hash(perm),
        "history_sha256": digest(HISTORY),
    }
    for i in range(2):
        weights, interval = layer(cache, i)
        matrices, info = compress(weights, basis, rows, data["wide"], data["fit"], perm)
        for name, w in zip(FFN_WEIGHTS[3 * i : 3 * i + 3], matrices, strict=True):
            tensors[name] = w.contiguous()
        metadata["layers"].append(
            dict(info, index=i, byte_range=interval, sha256=LAYER_SHA[i])
        )
    metadata["matrices"] = {k: tensor_hash(v) for k, v in tensors.items()}
    return data, pin, {"matrices": tensors, "perm": perm}, metadata


def stage(cache, controls):
    data, pin, ffns, metadata = project(cache)
    folder = stage_width(cache, gemma_project=lambda _: (data, pin))
    history = json.loads(HISTORY.read_text())
    sources = history["modal"]["sha256"]
    lua = {}
    for key, name in (("S", "reference_lua.json"), ("G512", "100M/G512/lua.json")):
        path = controls / name
        gemma.verify(path, sources[name])
        lua[key] = json.loads(path.read_text())
    (folder / "ffn_lua.json").write_text(json.dumps(lua))
    torch.save(ffns, folder / "gemma_ffn.pt")
    for name in (WORKER, str(HISTORY)):
        shutil.copyfile(name, folder / name)
    stage_file = folder / "stage.json"
    pins = json.loads(stage_file.read_text())
    pins["ffn"] = metadata
    pins["files"].update(
        {
            f: digest(folder / f)
            for f in (WORKER, str(HISTORY), "ffn_lua.json", "gemma_ffn.pt")
        }
    )
    stage_file.write_text(json.dumps(pins, indent=2, allow_nan=False) + "\n")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "controls", type=Path, help="Saved Gemma base results directory"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(stage(args.cache, args.controls).resolve())
