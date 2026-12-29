# Kestrel-50M (`kestrel50`)

Kestrel-50M combines [Kestrel-25M](../kestrel25/README.md)’s dense recurrent loop with the four independent Sync blocks of [Mantis-50M](../mantis50/). It asks how much reasoning a model can retain when it selects specialists just once per token.

On the first cycle, one bank of specialists processes retrieved context and a second processes differences between the four lanes. Later cycles reuse their outputs to modulate the dense layers. This keeps the recurrent weights small enough to fit in the RTX 5070 Ti’s L2 cache, at **4.17 MiB** in BF16 compared with **51.54 MiB** for [Mantis-Raptor](../mantis_raptor/README.md).

[Architecture and motivation](../../docs/model_concepts/kestrel50_concept.md) · [1B results and checkpoint guide](RESULTS.md) · [Modal training guide](MODAL.md)

## 1B results

**Hold the 2B extension.** At nine cycles, Kestrel Path A decoded at **154 tokens/s** on the RTX 5070 Ti, about 24% faster than Raptor. It solved **14/200** long rule pairs against Raptor’s **81/200**. Prime top-4 led Kestrel on paired Lua execution, **287/600** to **245/600**.

| Nine-cycle evaluation | 1B base | Loop Fuel Path A | M5 SFT | M5 + Lua RLOO |
| --- | ---: | ---: | ---: | ---: |
| PrOntoQA 1–3 hops /200 | 0 | 114 | 165 | 167 |
| PrOntoQA 4–5 hops /200 | 0 | 14 | 24 | 21 |
| Lua execution pairs /600 | 209 | 245 | 223 | 222 |
| Math/Lua pilot | 1.78% | 8.56% | 17.00% | 17.22% |

For fast inference, **M5 at six cycles** reached 194 tokens/s and solved just one fewer pair on each rule split than at nine cycles. For Lua execution, keep **Path A**. A separate guided maze run solved **23/36** fresh games by selecting settings in a supplied Lua program. Direct navigation solved **0/36**.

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
