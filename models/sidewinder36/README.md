# Sidewinder-36M (`sidewinder36`)

**Diagonal Space-Time Wavefront Pipeline + Retro-Splice Rollback (`36,281,216` exact parameters).**

Sidewinder-36M decouples sequential `R = 8` MoE reasoning depth from `B = 1` HBM weight-load latency by executing an **`S = 4`-stage diagonal space-time wavefront** over a shared `2`-block Micro-MoE core `(C0, C1)`:

- **Front End (`6,655,616` params):** Tied `Emb (8,192 x 512)`, `1 x Prelude (Blk_1024)`, learned stage embeddings `E_stage [4, 512]`, and a 64-dim convex `SyncAnchor` anchoring every stage to `h_prelude`.
- **Shared `2`-Block MoE Core `(C0, C1)` (`27,592,960` params):** Two distinct causal GQA (`8Q/4KV`, 50% Partial RoPE, per-head QK-RMSNorm) + `Exp_256(E=32, S=1, top_k=2)` blocks shared across Stages `1..4` (`8` executed MoE core blocks total).
- **Stage-1 Fast Draft Adapter (`65,536` params):** Residual bottleneck `W_d1 [64, 512]`, `W_d2 [512, 64]` aligning shallow Stage-1 states to the shared Exit Coda (`z_1`).
- **Shared Exit Coda (`1,967,104` params):** `coda_norm + SwiGLU(1,280) + final_norm`.
- **Persistent KV Cache (`18.00 MiB` @ `B=1, T=2,048` BF16):** `9` banks (`1` Prelude + `4 stages x 2 core blocks`) with `O(1)` integer cursor rewind on retro-splice rollbacks.

## Self-Aligning Dual-Loss Objective

During training, parallel pass-by-pass FlashAttention executes all `S = 4` stages cleanly and optimizes:

$$\mathcal{L} = 0.75\,\operatorname{CE}(z_4, y) + 0.15\,\operatorname{CE}(z_1, y) + 0.10\,T^2\,\operatorname{KL}\!\big(\operatorname{softmax}(z_4.\text{detach}()/T)\,\|\,\operatorname{softmax}(z_1/T)\big),\quad T = 2.0.$$

## Inference & Zero-Training Kill-Switches

- `decode_mode="wavefront_lossless"` — Packs `M <= 4` staggered diagonal tokens `[tau@S0, tau-1@S1, tau-2@S2, tau-3@S3]` through `(C0, C1)` simultaneously, drafts at Stage-1 (`R = 2`), verifies at Stage-4 (`R = 8`) three ticks later, and performs `O(1)` KV pointer rewind + lossless splice on rare mismatches.
- `decode_mode="serial_stage4"` — Exact token-by-token Stage-4 cached decode (bit-identical greedy sequence control).
- `decode_mode="stage1_only"` — Shallow Stage-1 draft decode with zero verification rollbacks.

## Quick Commands

```bash
# CPU invariant & parity gate
.venv/bin/python -m scripts.check_sidewinder36

# Unit & training recovery tests
.venv/bin/pytest -v models/sidewinder36/tests/

# GPU preflight & 100M pilot via hula-q
hula-q submit queues/sidewinder36_preflight.yaml
hula-q submit queues/sidewinder36_pilot_100m.yaml
```
