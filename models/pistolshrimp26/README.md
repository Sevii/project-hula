# PistolShrimp-26M (`pistolshrimp26`)

**"Inverted Trapdoor" 32-Piston World-Model Prefill Loop (`26,355,776` exact parameters).**

PistolShrimp-26M inverts Trapdoor-24M: instead of running `0` loops on the prompt and `12` serial loops on every generated token, it compresses the prompt into **`M = 32` World Pistons**, runs **`R_piston ∈ {8, 12, 16}`** heavy MoE + all-to-all reasoning loops **once at prefill**, evicts the raw Stage-1 KV cache completely, and streams arbitrarily long outputs via a **`1`-layer non-looped fast decoder (`0` loops/token, `0.16 MiB ≤ 0.53 MiB` live KV state)**.

## Architecture & Parameter Ledger (`26,355,776` params)

- **Stage 1: Token Encoder (`13,898,816` params):** Tied `Emb (8,192 x 512)` + `4` untied dense causal blocks (`Blk_1024`) + raw verification `Latch (262,720)` (evicted right after prefill).
- **Piston Compressor (`541,248` params):** `P_seed [32, 512]` + `PistonInitCrossAttn` over `(K_raw, V_raw)`.
- **Stage 2: Shared `PistonLoopCore` (`8,374,464` params, `R_piston = (8, 12, 16)`):** Bidirectional `32x32` Piston Self-Attn (`8Q/8KV`) + Raw-Latch Verification Cross-Attn + `Exp_256(E=16, S=1, top_k=2)` Micro-MoE + `SyncAnchor` anchored to `P^{(0)}`.
- **Stage 3: `1`-Layer Fast Answer Decoder (`3,541,248` params, `0` loops/token):** `128`-tok Local Sliding Causal Self-Attn + `32`-Piston World Cross-Attn + SwiGLU (`1,280`) + `final_norm`.

## Causality & Pretraining Bindings

- **Segment-Boundary Piston Folding:** Cuts strictly at `<|eos|>` document boundaries, `.role.bin` prompt-end triggers (`role == 2` starts) on structured/twin domains, and causal `256`-token chunks on plain streams (detaching `P_prev` across chunk folds for `O(1)` BPTT memory while preserving full gradients from Chunk `c+1`'s Stage-3 decoder into Chunk `c`'s Stage 1+2).
- **Stage-1 Auxiliary LM Loss (`stage1_aux_loss_coeff = 0.10`):** Zero extra parameters via tied `tok_emb.weight`, training Stage 1 directly on every token position.

## Zero-Training Kill-Switches

- `piston_mode="zero_loops"` (or `cycles=0`) — skips `PistonLoopCore` (`R_piston = 0`), testing whether looped prefill world-synthesis beats static prompt compression.
- `piston_mode="mask_pistons"` — zeroes Stage 3's `32`-Piston World Cross-Attention, forcing reliance on the `128`-token local sliding window alone.

## Quick Commands

```bash
# CPU invariant & parity gate
.venv/bin/python -m scripts.check_pistolshrimp26

# Unit & training recovery tests
.venv/bin/pytest -v models/pistolshrimp26/tests/

# GPU preflight & 100M pilot via hula-q
hula-q submit queues/pistolshrimp26_preflight.yaml
hula-q submit queues/pistolshrimp26_pilot_100m.yaml
```
