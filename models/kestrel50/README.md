# Kestrel-50M (`kestrel50`)

> **The short version:** Kestrel-50M is a **50,461,840-parameter** (`96.25 MiB` BF16) successor to [Kestrel-25M](../kestrel25/README.md) that pairs the untied 4-Sync [Mantis-50M](../mantis50/) front end with **two post-fetch once-per-token FiLM specialist banks** (Gear A + Gear B), keeping the entire recurrent loop 100% dense and L2-resident (**`4.17 MiB`** loop weights vs. Mantis-Raptor's `51.54 MiB`) with **`12.0 MiB`** fixed KV cache at `T = 2,048`.

Full architecture & motivation: **[docs/model_concepts/kestrel50_concept.md](../../docs/model_concepts/kestrel50_concept.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `50,461,840` (`96.25 MiB` BF16) |
| **Recurrent loop weights (touched every cycle)** | `2,184,652` (`4.17 MiB` BF16 — `<9%` of RTX 5070 Ti L2) |
| **Specialist banks** | Gear A: `32 × 256` (`top-4` after Cycle-1 fetch) · Gear B: `32 × 256` (`top-4` dual-input after Cycle-1 `CompareLanes`) |
| **FiLM modulation** | Gear A: decoupled `p_g` additive shift + `p_u` mult scale · Gear B: decoupled zero-preserving mult `gate` & `up` (`d=0 ⇒ update_B=0`) |
| **KV cache (`B=1, T=2,048`, BF16)** | **`12.0 MiB`** fixed (`+8.0 KiB` transient specialist state per active token) |
| **Training FLOPs (`C=9, T=2,048`)** | **`370.83 MFLOP/tok`** (`−11.5%` vs. Raptor `418.80`, `−1.5%` vs. Prime `376.33`; `390.10` w/ `--mid-refresh`) |
| **Sparse MoE dispatches (`C=9`)** | **`2`** (`4` w/ `--mid-refresh`) vs. Raptor's `18` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, zero-diff invariant, causality, cache parity, BPTT)
uv run python -m scripts.check_kestrel50

# 2. Unit & training recovery test suite (CPU-safe)
uv run pytest -v models/kestrel50/tests/

# 3. GPU preflight gate (extended FiLM-SwiGLU CUDA parity across all 7 modes, VRAM, isolation & decode)
uv run hula-q submit queues/kestrel50_preflight.yaml

# 4. 100M Kestrel-50M pretraining smoke test / pilot (mantis50_v1, BF16 Muon, pretrain_v2 defaults)
uv run hula-q submit queues/kestrel50_pilot_100m.yaml

# 5. Or train on Modal H100s (see models/kestrel50/MODAL.md)
.venv/bin/modal run scripts/modal_kestrel50.py --check-image-only
.venv/bin/modal run --detach scripts/modal_kestrel50.py
```
