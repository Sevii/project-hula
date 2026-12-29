# Portia-28M (`portia28`)

> **The short version:** Portia-28M is a **28,247,401-parameter** (`53.88 MiB` BF16) **Bidirectional `W = 8` Future-Canvas Block Looper**. Behind Trapdoor-24M's fixed `12.0 MiB` causal Latch, it opens **`W = 8` Future-Canvas draft slots `[F₀..F₇]`** simultaneously and loops all 8 slots jointly with **bidirectional `8×8` canvas attention + acausal centered finite-difference gates (`p'_{w+1} - p'_{w-1}`)** so backward messages from future draft tokens `t+2..t+8` refine token `t+1`. Training uses **`1.0×`-memory strided block partitioning** (random phase `u ∈ {0..7}` on plain streams, anchors pinned to exact `role == 2` answer starts on reasoning/twin domains, strict `<|eos|>` document boundary cuts), while inference supports both exact greedy decode and **lossless self-speculative multi-token block decoding** via the calibrated Block Acceptance Gate.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `28,247,401` (`53.88 MiB` BF16 — `Trapdoor-24M` donor + `3,413,697` Future-Canvas Gear) |
| **Future-Canvas width** | `W = 8` slots × `4` lanes (`1.0×` memory strided block training; `B_rel [8, 8]` + `1,024` neighbor-diff SwiGLU) |
| **Native depth triple** | `(4, 6, 8)` (`C = 6` primary eval, deep-only grad checkpointing at `C = 8` via `--pretrain-v2`) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`C = 0` exact prompt prefill) |
| **Decoding modes** | Exact greedy `generate_asymmetric()` + lossless self-speculative `generate_block_speculative()` |
| **Zero-training kill-switches** | `canvas_mode="causal"`, `canvas_mode="diagonal_isolated"` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, strict block-causal zero-leakage training mask,
#    role==2 anchor pinning, doc-boundary canvas masking, lossless speculative block decode parity,
#    BF16 autocast, MuonAdamW hygiene, BPTT & kill-switches)
.venv/bin/python -m scripts.check_portia28

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/portia28/tests/

# 3. GPU preflight gate (exact pilot flags, BF16 & custom kernel parity, 20x 65K C8 <= 12 GiB VRAM, decode)
uv run hula-q submit queues/portia28_preflight.yaml

# 4. 100M Portia-28M pretraining pilot (BF16 Muon, pretrain_v2 progressive C4->4/6->4/6/8, mb=4, custom kernels)
uv run hula-q submit queues/portia28_pilot_100m.yaml
```
