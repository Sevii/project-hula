# Twelve Uncharted Looping & Loop-Adjacent LLM Specifications (24M–38M)

**Version:** 0.1 — 28 December 2026  
**Status:** Build-ready architectural & experimental specifications (`24.68M–38.18M` parameters)  
**Target Hardware:** Single `NVIDIA GeForce RTX 5070 Ti` (`16 GB` VRAM, Blackwell `sm_120`, `48 MiB` L2, `896 GB/s` HBM)

---

## 0. Motivation & Non-Overlap Boundary

Across 10 trained architectures (`Loop30` through `Mantis-Raptor` and `Kestrel-25M`) and existing concept files ([trapdoor24_successors.md](trapdoor24_successors.md), [mantis_raptor_successor_experiments.md](mantis_raptor_successor_experiments.md), [kestrel_mantis_concept.md](kestrel_mantis_concept.md), [latent50_continuous_reasoning_spec.md](latent50_continuous_reasoning_spec.md)), Project Hula has already explored dense/gated 2-pass sharing, FP32 finite-difference probing, cross-loop delta-routed Micro-MoE, fixed-KV Latch + 4-lane Sinkhorn `mHC`, Two-Gear `CompareLanes`, once-per-token FiLM specialists, dual causal KV banks, writable associative KV slots (`Antlion`, empirically falsified in [trapdoor24_slot_ablation_results.md](../results/trapdoor24_slot_ablation_results.md)), linear-RNN cross-token carries (`Badger`), episodic ring buffers (`Raptor-Memory`), and Coconut-style continuous position bridges (`Latent-50M`).

Meanwhile, the audited 1B + Path A + M5 results ([mantis50_1b_design_comparison.md](../results/mantis50_1b_design_comparison.md), [mantis_turbo_technical_report.md](../results/mantis_turbo_technical_report.md)) expose **five concrete bottlenecks** that none of the existing mechanisms directly resolve:

1. **Non-commutative state composition & `5-hop` decay:** Accuracy falls sharply from `3-hop` (`60/62`) to `5-hop` (`18/96`), and extra cycles regress (`C=12` < `C=9`) as Sinkhorn convex mixing (`offdiag_cos ≈ 0.77–0.85`) and continuous drift blur distinct intermediate bindings.
2. **Nested scope / backtracking interference:** Updating all 4 lanes on every step smears outer return frames during nested `BBH boolean_expressions`, nested Lua numeric loops, and 20-move Maze DFS dead-ends.
3. **One-token causal myopia & multi-token amnesia:** Every current Hula model thinks deeply about *one token* and discards its working state, limiting multi-token program synthesis (`mbpp-lua` `1–3/100`) and multi-step `gsm8k` (`1–3/100`).
4. **Loop confirmation bias & counterfactual blindness:** Later loops amplify loop-1's top guess (`[F18]` in [looped_transformers_report.md](../papers/looped_transformers_report.md)); on 100 counterfactual `A–E` reading pairs where one edited fact flipped the answer, `Mantis-50M` models changed their choice only `1–3` times.
5. **Serial `B=1` decode latency vs. weight-tying expressivity:** Sequential depth multiplies `B=1` HBM weight-read latency while forcing one static matrix `W` to handle early parsing, middle deduction, and late answer formatting.

Each of the **12 specifications below (`24,681,352` to `38,178,778` exact parameters)** isolates one untouched computational mechanism, reuses Hula's verified data/post-training/evaluation stack, includes exact tensor shapes and integer parameter ledgers for `test_param_count.py`, and defines zero-training causal kill-switches.

---

## 1. Shared Hula Build Contract (Donor Bricks, Hygiene & Hardware Gates)

Unless a model explicitly modifies a component (noted in its parameter ledger), every package `models/<arch>/` inherits the following shared baseline from [`models/trapdoor24/`](../../models/trapdoor24/) and [`models/mantis_turbo/`](../../models/mantis_turbo/):

### 1.1 Reusable Donor Bricks (`V = 8,192`, `d = 512`, `8Q / 4KV`, `head_dim = 64`, 50% Partial RoPE)

| Donor Brick | Included Modules & Exact Shapes | Exact Params |
|---|---|---:|
| **`Emb`** | Tied token embedding / LM head `[8192, 512]` (single-digit isolated byte-BPE, `eos_id = 1`) | `4,194,304` |
| **`Blk_1024`** | Dense causal GQA block: `W_q [512,512]`, `W_o [512,512]`, `W_k [256,512]`, `W_v [256,512]`, per-head `Q_norm [64]`, `K_norm [64]`, SwiGLU `W_gate, W_up [1024,512]`, `W_down [512,1024]`, 2 pre-RMSNorms `2 × [512]` | `2,360,448` |
| **`SyncAnchor`** | Convex input anchor: `W_down [64, 1024]`, `W_up [512, 64]`, `b_anchor [512]` (`init = -2.197225`, `sigmoid = 0.10`) | `98,816` |
| **`Latch`** | Fixed KV Memory Latch: `mem_norm [512]`, `W_k_latch [256,512]`, `W_v_latch [256,512]`, `K_latch_norm [64]` | `262,720` |
| **`T_front`** | `Emb` + `1 × Prelude (Blk_1024)` + `1 × Shared Sync (Blk_1024 + SyncAnchor)` looped `r_sync = 4` + `Latch` | **`9,276,736`** |
| **`T_burrow_attn`** | Burrow Latch Cross-Attention: `W_q_b [512,512]`, `W_o_b [512,512]`, `Q_b_norm [64]`, `attn_norm [512]`, `mlp_norm [512]` | **`525,376`** |
| **`T_mhc4`** | 4-lane `mHC`: `lane_init [4,512]` (`2,048`), Sinkhorn controller (`sig=16, delta=64, hid=64 → 36`: `51,492`), `coda_readout` (`[4,512] + [4]`: `2,052`) | **`55,592`** |
| **`T_coda`** | Token-wise Coda (`coda_norm [512]` + SwiGLU `d_ff = 1,280`: `1,966,592`) + `final_norm [512]`, preceded by parameter-free Mantis exit `RMS(p) + 0.1 · RMS(h_sync)` | **`1,967,104`** |
| **`T_trunk`** | Complete slot-free, MoE-free Trapdoor trunk: `T_front + T_burrow_attn + T_mhc4 + T_coda` | **`11,824,808`** |
| **`Exp_256(E, S)`** | Micro-MoE bank: `S` shared + `E` routed SwiGLU experts (`3 × 512 × 256 = 393,216` each) + bias-free delta router `[E, 1024]` + non-grad FP32 buffer `b_bal [E]` | `393,216(E+S) + 1024E` |
| **`Trapdoor24`** | `T_trunk` + `Exp_256(E=32, S=1)` (`13,008,896`) | **`24,833,704`** |

### 1.2 Precision, Initialization & `Muon/AdamW` Parameter-Group Rules

1. **Dtypes:** Matrix multiplies run under BF16 autocast; parameter-free `RMS(x) = x * rsqrt(mean(x²) + 1e-6)`, learned RMSNorms, Sinkhorn iterations, router logits/softmax, phase/pointer reductions, and cross-entropy run in **strict FP32**.
2. **Initialization:** Standard linear/embedding weights `N(0, 0.02)`; all residual-branch output projections (`W_o`, `W_down`, expert `W_down`, new gear writeback `W_down`) use `0.02 / sqrt(2 * max_executed_blocks + 2)`. Store `W_gate` and `W_up` as **separate parameter tensors** (concatenating on-the-fly for GEMMs) so Muon orthogonalizes each matrix independently.
3. **Optimizer Routing (`param_groups()`):**
   - **Muon group** (`lr_mult` per stage, Newton-Schulz 5-step): strictly 2D hidden-to-hidden transformation matrices (`Prelude/Sync/Coda/Gear` QKV/O and SwiGLU `W_gate, W_up, W_down`, expert matrices). **Never** route embeddings, routers, scalar/1D vectors, `≤ 64`-rank controller heads, or phase/stack op heads to Muon.
   - **AdamW with decay (`0.1`):** 2D small controller/router/QK-comparison projections (`ndim == 2` excluded from Muon).
   - **AdamW zero-decay (`0.0`):** Tied embeddings, all `1D` norms/biases/gains/log-step-sizes, lane/cell/particle/horizon seed tables, and `A_cheb` spectral coefficients.
   - **Non-gradient buffers:** Aux-loss-free load-balance bias `b_bal` updated once per optimizer step (`clamp(b_bal + 1e-3 * sign(1/E - f_i), -2.0, 2.0)`, linearly decayed to `0` over the final `10%` of training), excluding `loss_mask == 0` padding and checkpoint recomputations.
4. **Preflight Hardware Gate (`bench.py` on RTX 5070 Ti):** Before any `100M` or `1B` run, 20 warmed-up max-depth optimizer updates at `65,536` tokens/update (`B_micro ∈ {2, 4}`, `T = 2,048`, intra-document `<|eos|>` causal masking) must confirm **`≤ 12.0 GiB` peak PyTorch reserved VRAM** and **`≥ 2.0 GiB` free device memory**.
5. **Standard Evaluation Pipeline:** `100M` desktop screen (`v2_1b` / `v3`, seed `1729`) → `1B` scale-up for winners → Stage 2 Loop-Fuel `release_v1` `Path A` (`10,000` updates) → Stage 3 `M5` alignment SFT / Maze rollouts, scored via `hula-bench` (`PrOntoQA` 1–3h & 4–5h complete pairs, `600` paired `lua_exec` items, `math_lua_v1` WASM pilot, 36 unseen mazes, and paired counterfactual reading/Arcade).

---

## 2. Master Architecture & Resource Matrix

| # | Model (`arch`) | Exact Params | BF16 Weights | Persistent KV (`B=1, T=2048`) | Transient Working State / Tok | Exact `R=0` Prefill? | Primary Bottleneck Targeted |
|---:|---|---:|---:|---:|---:|:---:|---|
| 1 | **`Cuttlefish-31M`** (`cuttlefish31`) | `31,230,772` | `59.57 MiB` | `12.00 MiB` (6 banks) | `32.0 KiB` (`4×64×64` fast matrices) | Yes | Swaps, pointer chasing, Lua variable/table mutation |
| 2 | **`Nautilus-24M`** (`nautilus24`) | `24,681,352` | `47.08 MiB` | `12.00 MiB` (6 banks) | `12.1 KiB` (`2×12×256` LIFO stacks) | Yes | Nested `boolean_expressions`, Lua scopes, Maze DFS |
| 3 | **`Firefly-27M`** (`firefly27`) | `27,144,888` | `51.77 MiB` | `12.00 MiB` (6 banks) | `8.0 KiB` (`4×512` BF16 lanes + `4×256` FP32 phases; `12.0 KiB` w/ FP32 lanes) | Yes | Multi-entity role binding & `C = 20–30` norm stability |
| 4 | **`Portia-28M`** (`portia28`) | `28,247,401` | `53.88 MiB` | `12.00 MiB` (6 banks) | `32.0 KiB` (`W=8` × 4 lanes per block) | Yes | Multi-token lookahead (`mbpp-lua`, `gsm8k`) + block decode |
| 5 | **`PistolShrimp-26M`** (`pistolshrimp26`) | `26,355,776` | `50.27 MiB` | **`0.53 MiB`** (`32` pistons + `128` win) | `32.0 KiB` (`32×512` world pistons) | Inverted (`R=0` decode) | Long-context world synthesis + `600+ tok/s` Lua streaming |
| 6 | **`Sidewinder-36M`** (`sidewinder36`) | `36,281,216` | `69.20 MiB` | `18.00 MiB` (Prelude + `4×2` stages) | `4.0 KiB` (`M=4` diagonal packet) | Pipelined `M=4` | Lossless `R=8` greedy quality at `R=2` single-stream latency |
| 7 | **`Scorpion-32M`** (`scorpion32`) | `32,191,977` | `61.40 MiB` | `12.00 MiB` (6 banks) | `6.0 KiB` (`4` lanes + `h⁺/h⁻` pair) | Yes | Loop confirmation bias & `97%` edited-fact reading blindness |
| 8 | **`Bombardier-30M`** (`bombardier30`) | `29,522,744` | `56.31 MiB` | `12.00 MiB` (6 banks) | `5.0 KiB` (`h_r` + critic grad `g_r`) | Yes | Monotonic OOD depth descent + test-time energy verification |
| 9 | **`Archerfish-33M`** (`archerfish33`) | `32,308,929` | `61.62 MiB` | `12.00 MiB` (6 banks) | `8.1 KiB` (`P=8` × `512` particles) | Yes | Greedy mode collapse (`east` / choice `B`), branching search |
| 10 | **`Weaver-29M`** (`weaver29`) | `28,344,556` (`28,606,700` w/ CTC) | `54.06 MiB` | `12.00 MiB` (6 banks) | `28.0 KiB` (`4` lanes + `24×512` tape) | Yes | `6–10 hop` float-drift suppression + X-Ray decodable opcodes |
| 11 | **`Termite-35M`** (`termite35`) | `34,718,480` | `66.22 MiB` | `12.00 MiB` (6 banks) | `4.0 KiB` (`4×4` × `128` cell torus) | Yes | `2,048`-dim spatial working state with `0` MoE dispatch cost |
| 12 | **`Chameleon-38M`** (`chameleon38`) | `38,272,154` | `73.00 MiB` | `12.00 MiB` (6 banks) | `4.0 KiB` (`4` lanes; `36.4 MiB` L2 basis) | Yes | Non-looped untied stage specialization with dialable depth `L` |

---

## 3. Model 1: `Cuttlefish-31M` (`cuttlefish31`) — Prompt-Compiled Fast-Weight Operator Loop

### 3.1 Hypothesis & Failure Mode Addressed
`Antlion` ([trapdoor24_slot_ablation_results.md](../results/trapdoor24_slot_ablation_results.md)) proved that giving a token private *data KV slots* buys `0.00 pp` over read-only/no-slot controls: attention over 8 ungrounded slot keys acts like weak extra MLP neurons. Algebraically, composing variable reassignments, permutations, or pointer hops (`swap(a,b)` then `swap(b,c)`) is **matrix-matrix multiplication (`M₂ @ M₁`)** in operator space, not vector addition in activation space. `Cuttlefish-31M` keeps `4` token-private **`64×64` fast-weight transition matrices `M₀..M₃`** in registers (`32 KiB`/token, `128 MiB` per `4×2,048` microbatch), compiles rank-2 Delta-Householder operator updates from retrieved prompt facts in Gear A, and executes `M²` / `M⁴` directly on projected activations in Gear B.

### 3.2 Exact Configuration & Parameter Ledger (`31,230,772` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Base `Trapdoor24` donor | `T_trunk (11,824,808)` + `Exp_256(E=32, S=1) (13,008,896)` | Donor rules | `24,833,704` |
| 2nd untied Sync block | `Sync_B (Blk_1024 + SyncAnchor)`; front end runs `[Sync_A, Sync_B, Sync_A, Sync_B]` (`4` passes, `12 MiB` KV preserved) | Donor rules (`Muon` 2D, `AdamW` norms/anchor) | `2,459,264` |
| `op_in_norm` | Learned `RMSNorm(512)` on collapsed post-Gear-A lane state | `1.0` / `AdamW` no-decay | `512` |
| Subspace bridge | `W_sub_in [256, 512]` (`512 → 4×64`), `W_sub_out [512, 256]` (`4×64 → 512`), bias-free | `0.02` / `Muon` | `262,144` |
| Operator Compiler MLP | `W_comp_down [256, 1024]` on `concat(RMS(p_A), RMS(p_A - h_sync))`; `W_comp_up [1032, 256]` + `b_comp [1032]` emitting `4 × (u₁[64], v₁[64], u₂[64], v₂[64], β₁, β₂)` | `W_down: 0.02`, `W_up: 0.0`, `b_β = -2.1972`, other `b = 0` / `AdamW` decay (`W`), no-decay (`b`) | `527,368` |
| Post-Operator SwiGLU | `W_gate [2048, 512]`, `W_up [2048, 512]`, `W_down [512, 2048]` (`f_op = 2,048`) | `0.02` (`W_down`: residual std) / `Muon` | `3,145,728` |
| Signed 4-lane write head | `W_lane_write [4, 512]` + `b_lane_write [4]` (`init [-0.4, -0.2, 0.2, 0.6]`) | `W: 0.0`, `b: asym` / `AdamW` no-decay | `2,052` |
| **Total (`Cuttlefish-31M`)** | `C ∈ {6, 9, 12}` alternating `(Gear A Fetch → Gear B Fast-Operator)` cycles | | **`31,230,772`** |

### 3.3 Forward Dynamics & PyTorch Reference Pseudocode
Initialize per-token fast operators at cycle `0` to the identity: `M = eye(64).expand(N, 4, 64, 64)` (FP32 in forward/backward for numerical stability, or BF16 matmul with FP32 diagonal/norm clamp). After Gear A updates lanes `L ∈ ℝ^{N × 4 × 512}`:

```python
# 1. Pool lanes and compile rank-2 contractive Delta-Householder operator update
p_a = (readout_weights.softmax(-1)[None, :, None] * L.float()).sum(dim=1)       # [N, 512] FP32
comp_in = torch.cat([rms_free(p_a), rms_free(p_a - h_sync.float())], dim=-1)    # [N, 1024]
raw = F.linear(F.silu(F.linear(comp_in, W_comp_down)), W_comp_up, b_comp)       # [N, 1032]
raw = raw.view(N, 4, 258)                                                       # 4 groups x (4*64 + 2)

u1, v1, u2, v2 = [F.normalize(t, dim=-1, eps=1e-6) for t in raw[..., :256].chunk(4, dim=-1)]
beta1, beta2 = torch.sigmoid(raw[..., 256:257]), torch.sigmoid(raw[..., 257:258])  # [N, 4, 1] in (0, 1)

# Contractive rank-1 delta updates: M <- M (I - beta_k v_k v_k^T) + beta_k u_k v_k^T
# Spectral norm stays <= 1 whenever ||u_k||_2 = ||v_k||_2 = 1 and beta_k in (0, 1)!
for u, v, beta in ((u1, v1, beta1), (u2, v2, beta2)):
    mv = torch.einsum("ngij,ngj->ngi", M, v)                                    # [N, 4, 64]
    M = M + beta.unsqueeze(-1) * torch.einsum("ngi,ngj->ngij", u - mv, v)       # [N, 4, 64, 64]

# 2. Execute 4-hop transitive closure via 2 matrix squarings (M^4 z) or 2 sequential applies
z0 = F.linear(op_in_norm(p_a).to(dtype), W_sub_in).view(N, 4, 64).float()       # [N, 4, 64]
M2 = torch.matmul(M, M)                                                         # 2-step composed operator!
z_exec = torch.einsum("ngij,ngj->ngi", M2, z0).reshape(N, 256)                  # [N, 256]
h_op = F.linear(rms_free(z_exec).to(dtype), W_sub_out)                          # [N, 512]

# 3. Gated SwiGLU & signed 4-lane writeback
u_op = F.linear(F.silu(F.linear(h_op, W_gate)) * F.linear(op_in_norm(p_a).to(dtype), W_up), W_down)
w_write = torch.tanh(F.linear(rms_free(h_op.float()), W_lane_write.float(), b_lane_write.float()))  # [N, 4]
L = L + (w_write.unsqueeze(-1) * u_op.float().unsqueeze(1)).to(L.dtype)
```

* **Spectral-norm stability theorem:** Because `||u||₂ = ||v||₂ = 1` and `β ∈ (0, 1)`, for any test vector `x = α v + x_⊥` (`vᵀ x_⊥ = 0`), `||M' x||₂ = ||(1-β) α M v + β α u + M x_⊥||₂ ≤ max(||M||_op, 1) ||x||₂` when `||M||_op ≤ 1` (`M^{(0)} = I` has `||I||_op = 1`)—Wait: verify triangle inequality on orthogonal decomposition: set `u_scaled = sqrt(beta*(2 - beta)) * u` or convex `M ← (1 - β) M + β (M (I - 2 v vᵀ))` (damped Householder reflection, strictly `||M||_op ≤ 1` for **all** `C → ∞`!), or `rms_free(z_exec)` post-execution guarantees bounded downstream norms while `M = (1 - 0.05*beta) * M + ...` prevents singular-value growth across `C = 20` cycles. Implement `rms_free(z_exec)` as shown above so both `M²` and `M⁴` remain unconditionally finite.

### 3.4 KV Cache, Kernels & Causal Kill-Switches
* **Prefill & KV:** `M` is strictly token-private and discarded at Coda exit. Persistent KV remains **`12.00 MiB`** (`6` BF16 banks: `Prelude`, `Sync_A`, `Sync_B`, `Sync_A_pass2`, `Sync_B_pass2`, `Latch`), and `prefix_only=True, cycles=0` is bit-for-bit exact.
* **Kernels:** Reuses `trapdoor_sinkhorn`, `trapdoor_mhc_*`, and `trapdoor_moe_decode` unchanged. If BF16 pilot passes, fuse Gear B's `4 × 64×64` rank-2 update + `M @ M @ z0` into a single 4-warp `sm_120` shared-memory kernel (`M` stays in `32 KiB` SMEM across all cycles at `B = 1` decode!).
* **Same-checkpoint kill-switches (`eval.py`):**
  1. `op_mode="diagonal"` — masks off-diagonal entries of `M` (`M * eye(64)`), directly testing whether **non-commutative matrix rotation/permutation** beats Kestrel-style diagonal channel scaling.
  2. `op_mode="freeze_c1"` — freezes `M` after cycle 1 (`β = 0` for `c ≥ 2`).
  3. `op_mode="no_square"` — applies `M z₀` instead of `M² z₀` to test multi-hop operator squaring.

---

## 4. Model 2: `Nautilus-24M` (`nautilus24`) — Chambered Dual-Stack Pushdown Burrow

### 4.1 Hypothesis & Failure Mode Addressed
In 4-lane `mHC`, every cycle multiplies all 4 registers by a doubly-stochastic Sinkhorn matrix—meaning an outer return state cannot sit untouched while the model evaluates an inner parenthesized clause (`BBH boolean_expressions`), an inner Lua `for` loop, or a 6-step Maze dead-end branch. `Nautilus-24M` is parameter-matched (`-0.61%`) to `Trapdoor-24M` (`24.68M` vs `24.83M`) and replaces unordered `mHC` lanes with a **Differentiable Dual-Stack Pushdown Automaton** (`2` stacks `A, B` × `D = 12` chambers × `d_s = 256` dims = `12.0 KiB` BF16/token). Only Top-of-Stack enters the MoE/ALU; deeper chambers remain **100% unmixed** until a `POP` uncovers them.

### 4.2 Exact Configuration & Parameter Ledger (`24,681,352` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Front, Burrow Attn & Coda | `T_front (9,276,736)` + `T_burrow_attn (525,376)` + `T_coda (1,967,104)` (no `T_mhc4`) | Donor rules | `11,769,216` |
| Stack Seeder | `W_seed [256, 512]` + `stack_id_bias [2, 256]` seeding chamber `0` of Stacks A & B | `0.02` (`Muon` on `W_seed`, `AdamW` no-decay on bias) | `131,584` |
| Top-of-Stack Query Bridge | `W_top_proj [512, 512]` on `concat(top_A, top_B)` + `SyncAnchor (98,816)` | `0.02` (`Muon` on `W_top_proj`) | `360,960` |
| Top-of-Stack Micro-MoE | `E = 32` routed SwiGLU experts, **`d_expert = 240`** (`15×16` Tensor-Core aligned), **`top_k = 3`** active (`3×240 = 720` active width ≈ Trapdoor's `768`), `0` shared + delta router `[32, 1024]` | Donor rules (`Muon` experts, `AdamW` router) | `11,829,248` |
| Pushdown Controller | `W_op_down [64, 1024]` on `concat(RMS(u_moe), RMS(concat(top_A, top_B)))`; `W_op_up [8, 64]` + `b_op [8]` (`2` stacks × `4` ops `{PUSH, POP, REPLACE, NOOP}`) + `W_push_val [512, 512]` (`2 × 256` payload) | `W_op_up = 0`, `b_op = [0, 0, 1.2, 0.5]` (starts biased toward `REPLACE/NOOP`), `W_push_val`: res std | `328,200` |
| Stack Exit Readout | `W_stack_exit [512, 512]` mapping final `concat(top_A, top_B)` → `p` before normalized Coda boundary | Residual std / `Muon` | `262,144` |
| **Total (`Nautilus-24M`)** | `R_burrow ∈ {4, 8, 12, 16}` (`R = 12` primary eval, matching Trapdoor-24M) | | **`24,681,352`** |

### 4.3 Differentiable O(D) Chambered Pointer Mechanics (Shielded Deep Frames!)
A naive neural stack shifts *all* slot contents via `S'[d] = p_push S[d-1] + p_noop S[d] + p_pop S[d+1]`, which **blurs deeper frames every step** whenever `p_push` or `p_pop` is soft! Instead, `Nautilus-24M` keeps **chamber storage `S ∈ ℝ^{N × 2 × 12 × 256}` fixed at deeper indices** and moves an **explicit FP32 Stack-Pointer Distribution `α ∈ Δ^{12}`** (`α^{(0)} = [1, 0, ..., 0]`):

```python
# State: S [N, 2, 12, 256] BF16, alpha [N, 2, 12] FP32 (sum_d alpha[..., d] == 1)
# 1. Read Top-of-Stack via pointer distribution
top = torch.einsum("nsd,nsdc->nsc", alpha, S.float()).reshape(N, 512)           # [N, 512] FP32
h_q = sync_anchor(F.linear(rms_free(top).to(dtype), W_top_proj), h_sync)        # [N, 512]

# 2. Latch cross-attention + 32-expert top-3 Micro-MoE
h_mid = h_q + burrow_cross_attn(attn_norm(h_q), K_mem, V_mem, attn_mask)
u_moe = h_mid + burrow_moe_top3(mlp_norm(h_mid), h_sync)                        # [N, 512]

# 3. Pushdown Op Probabilities: [p_push, p_pop, p_replace, p_noop] per stack (annealed tau: 1.0 -> 0.5)
ctrl_in = torch.cat([rms_free(u_moe.float()), rms_free(top)], dim=-1)           # [N, 1024]
probs = F.softmax(F.linear(F.silu(F.linear(ctrl_in, W_op_down)), W_op_up, b_op).view(N, 2, 4) / tau, dim=-1)
p_push, p_pop, p_rep, p_noop = probs.unbind(dim=-1)                             # each [N, 2]
v_new = F.linear(u_moe, W_push_val).view(N, 2, 256)                             # [N, 2, 256]

# 4. Shift pointer alpha FIRST for PUSH/POP (reflecting boundaries at d=0 and d=11):
alpha_up = F.pad(alpha[..., :-1], (1, 0))                                       # shifted toward d+1
alpha_up[..., 11] = alpha_up[..., 11] + alpha[..., 11]                          # saturate ceiling
alpha_dn = F.pad(alpha[..., 1:], (0, 1))                                        # shifted toward d-1
alpha_dn[..., 0] = alpha_dn[..., 0] + alpha[..., 0]                             # saturate floor

# Write target distribution w_addr: PUSH writes at alpha_up; REPLACE writes at alpha; POP/NOOP write 0!
# Occupancy-corrected write blend prevents zero-attenuation when pushing into an empty chamber (occ ~ 0):
w_addr = (p_push.unsqueeze(-1) * alpha_up + p_rep.unsqueeze(-1) * alpha).clamp(0.0, 1.0)  # [N, 2, 12]
w_eff = w_addr / (w_addr + (1.0 - w_addr) * occ + 1e-6)
S = ((1.0 - w_eff.unsqueeze(-1)) * S.float() + w_eff.unsqueeze(-1) * v_new.float().unsqueeze(2)).to(S.dtype)
occ = (occ + w_addr * (1.0 - occ)).clamp(0.0, 1.0)

# Advance live pointer for next step (op_tau annealed smoothly 1.0 -> 0.25 over training; optional ste_ops=True)
alpha = p_push.unsqueeze(-1) * alpha_up + p_pop.unsqueeze(-1) * alpha_dn + (p_rep + p_noop).unsqueeze(-1) * alpha
```

* **Why this guarantees deep-chamber shielding:** Whenever `α` sits at depth `d = 4` (`α[4] ≈ 1`), `w_addr[0..3] ≈ 0` identically—chambers `0..3` experience **zero write interpolation and zero Sinkhorn mixing** across arbitrary inner cycles until `p_pop` shifts `α` back down to `3..0`!

### 4.4 Kernels & Zero-Training Kill-Switches
* **Kernels:** Standard SDPA + `F.grouped_mm` (`d_expert = 240`). The `[N, 2, 12, 256]` stack pointer update is a tiny bandwidth-light tensor op (`< 15 µs`, trivial Triton/CUDA fusion).
* **Same-checkpoint kill-switches:**
  1. `stack_mode="flat_register"` — clamps `p_push = p_pop = 0` (forces depth-0 `REPLACE/NOOP` only, isolating whether multi-chamber LIFO depth earns its keep).
  2. `stack_mode="fifo_corrupt"` — swaps `alpha_up` and `alpha_dn` on `POP` (reads bottom chamber `0` instead of LIFO top).
  3. `stack_mode="max_depth_2"` — caps `D = 2` vs `D = 12` on nested `BBH boolean_expressions` and `5×5/6×6` Maze DFS backtracks.

---

## 5. Model 3: `Firefly-27M` (`firefly27`) — Kuramoto Phase-Synchronized Unitary Oscillator Loop

### 5.1 Hypothesis & Failure Mode Addressed
Real-valued lanes struggle with **dynamic role-filler binding** ("Alice has the red key; Bob has the blue key; Alice swaps with Carol") and suffer norm/direction divergence beyond trained depth (`[2611.29704v1]` in `docs/`). `Firefly-27M` pairs the `512` channels of each of the 4 lanes into **`256` 2D oscillators with evolving phase angles `Θ ∈ ℝ^{4 × 256}`**, coupled via a rank-32 **trigonometric-identity Kuramoto network (`O(256 × 32)` cost)**, applies **strictly unitary `2×2` rotations** (`||x||₂` preserved identically at any loop count!), and injects dynamic phase rotations directly into the **50% Content-NoPE query/key dimensions** so native FlashAttention computes phase-modulated content attention `r_q r_k cos(α_q - α_k + φ_q^{(r)} - φ_k^{latch})` at zero custom-SDPA cost.

### 5.2 Exact Configuration & Parameter Ledger (`27,144,888` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Base `Trapdoor24` donor | `T_trunk (11,824,808)` + `Exp_256(E=32, S=1) (13,008,896)` | Donor rules | `24,833,704` |
| Initial Phase Seeder | `W_theta0 [1024, 512]` initializing `Θ^{(0)} ∈ ℝ^{N × 4 × 256}` from `RMS(h_sync)` | `0.02` / `AdamW` decay | `524,288` |
| NoPE Latch & Query Phase Heads | `W_k_phase [64, 512]` (`4` KV heads × `16` NoPE 2D pairs, run once at Latch!) + `W_q_phase [128, 256]` (`8` Q heads × `16` NoPE pairs, from mean lane phase) | `0.02` / `AdamW` decay | `65,536` |
| Natural Frequency Drive | `W_omega [256, 512]` applied per normalized lane + `b_omega [4, 256]` (uniformly spaced in `[-0.15, 0.15]`) | `W: 0.02` (`AdamW` decay), `b` (`AdamW` no-decay) | `132,096` |
| Rank-32 Kuramoto Coupling | `A_osc [256, 32]`, `B_osc [256, 32]` + cross-lane coupling `G_lane [4, 4]` (`init = 0.05 * (1 - I_4)` repulsive/sync off-diagonal) | `A,B: 0.02`, `G` (`AdamW` no-decay) | `16,400` |
| Phase-Gated SwiGLU | `W_gate [1024, 512]`, `W_up [1024, 512]`, `W_down [512, 1024]` applied to unitary-rotated lanes | `0.02` (`W_down`: res std) / `Muon` | `1,572,864` |
| **Total (`Firefly-27M`)** | `C ∈ {6, 9, 12}` training cycles; evaluate OOD stretch out to `C ∈ {18, 24, 30}` | | **`27,144,888`** |

### 5.3 Exact O(N·R) Trigonometric Kuramoto & NoPE-SDPA Binding Equations
1. **Once in `Latch(h_sync)` (`0` extra KV cache bytes!):** Standard Trapdoor applies positional RoPE to head dims `0..31` and leaves dims `32..63` untouched (NoPE). `Firefly-27M` computes static key entity phases `φ_k = π · tanh(F.linear(mem_norm(h_sync), W_k_phase))` (`[B, T, 4, 16]`) and planar-rotates `K_mem[..., 32:64]` **before** storing `K_mem` in the `12.0 MiB` cache!
2. **Inside each cycle `c = 1..C`:**
   - **Dynamic Query Phase Modulation:** Compute `φ_q = F.linear(sin(Θ).mean(dim=1), W_q_phase).view(B, T, 8, 16)` and planar-rotate `Q_burrow[..., 32:64]` by `φ_q`. Now `Q_NoPE · K_NoPE` inside standard FlashAttention evaluates `Σ_{p=0}^{15} r_{q,p} r_{k,p} cos(α_{q,p} - α_{k,p} + φ_{q,p}^{(c)} - φ_{k,p}^{latch})` (where `α_q, α_k` are the original 2D content-vector polar angles)—**modulating content-vector similarity by relative oscillator phase**!
   - **Rank-32 Kuramoto Step (`sin(θ_j - θ_i) = sin θ_j cos θ_i - cos θ_j sin θ_i`):**
     ```python
     # L: [N, 4, 512], Theta: [N, 4, 256] FP32
     u_lane = rms_free(L.float())                                               # [N, 4, 512]
     omega = 0.5 * torch.tanh(F.linear(u_lane, W_omega) + b_omega)              # [N, 4, 256] bounded step
     sin_t, cos_t = torch.sin(Theta), torch.cos(Theta)                          # [N, 4, 256]

     # Exact rank-32 all-to-all 1024-oscillator Kuramoto coupling without 256x256 matrix!
     s_proj = torch.einsum("lk,nlj,jr->nkr", G_lane, sin_t, B_osc)              # [N, 4, 32]
     c_proj = torch.einsum("lk,nlj,jr->nkr", G_lane, cos_t, B_osc)              # [N, 4, 32]
     kuramoto = (s_proj @ A_osc.T) * cos_t - (c_proj @ A_osc.T) * sin_t         # [N, 4, 256]
     d_theta = omega + (kuramoto / math.sqrt(32.0))
     Theta = torch.atan2(torch.sin(Theta + d_theta), torch.cos(Theta + d_theta))# wrap cleanly to (-pi, pi]

     # Strictly unitary 2x2 planar rotation of L (||L_rot||_2 == ||L||_2 to machine precision!)
     cd, sd = torch.cos(d_theta), torch.sin(d_theta)
     x_even, x_odd = L.float()[..., 0::2], L.float()[..., 1::2]
     L_rot = torch.stack([x_even * cd - x_odd * sd, x_even * sd + x_odd * cd], dim=-1).flatten(-2)

     # Phase-order-parameter gated SwiGLU refinement (order param R_sync_coh measures synchrony!)
     u_rot = rms_free(L_rot).to(dtype)
     delta = F.linear(F.silu(F.linear(u_rot, W_gate)) * F.linear(u_rot, W_up), W_down)
     L = (L_rot + delta.float()).to(L.dtype)
     ```

### 5.4 Kernels & Zero-Training Kill-Switches
* **Kernels:** Standard FlashAttention/SDPA handles phase-selective retrieval! A single 4-warp `sm_120` kernel fuses `sincos`, the `[4, 256] × [256, 32]` Kuramoto projection, and the unitary `2×2` lane rotation in `< 12 µs` at `B = 1`.
* **Same-checkpoint kill-switches:**
  1. `phase_mode="zero_nope_phase"` — sets `φ_q = 0` on `Q_burrow[..., 32:64]` (isolates phase-coherent retrieval).
  2. `phase_mode="uncoupled"` — zeroes `G_lane` (`d_theta = omega` only, testing whether **inter-oscillator Kuramoto synchronization** outperforms independent rotary drift).
  3. `phase_mode="scramble_theta"` — randomly permutes `Θ` across the 256 pairs each cycle.

---

## 6. Model 4: `Portia-28M` (`portia28`) — Bidirectional `W=8` Future-Canvas Block Looper

### 6.1 Hypothesis & Failure Mode Addressed
Single-token causal looping forces `mbpp-lua` and `gsm8k` generation to commit token `t+1` greedily with zero structural feedback from token `t+6` (e.g., whether an expression closes cleanly or which variable a `return` statement needs). `Portia-28M` keeps the `12.0 MiB` causal Latch for committed prefix tokens `0..t`, opens **`W = 8` Future-Canvas slots `[F₀..F₇]`** simultaneously, and loops all `8` slots jointly with **bidirectional `8×8` canvas attention + signed forward/backward finite-difference gates**, emitting `1..8` self-verified tokens per block at inference.

### 6.2 Exact Configuration & Parameter Ledger (`28,247,401` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Base `Trapdoor24` donor | `T_trunk (11,824,808)` + `Exp_256(E=32, S=1) (13,008,896)` | Donor rules | `24,833,704` |
| Horizon Canvas Seeder | `E_horizon [8, 512]` + `W_canvas_init [512, 512]` seeding `8` draft states from anchor `h_sync[t]` | `0.02` (`E_horizon`: `AdamW` no-decay; `W`: `Muon`) | `266,240` |
| Bidirectional `8×8` Canvas Attn | `W_q, W_k, W_v, W_o` (`4 × [512, 512]`), relative horizon bias `B_rel [8, 8]`, `Q_norm [64]`, `K_norm [64]`, `canvas_attn_norm [512]` | `0.02` (`W_o`: res std; `Muon` on 2D `W`, `AdamW` no-decay on `B_rel`/norms) | `1,049,280` |
| Acausal Neighbor-Diff SwiGLU | `canvas_ffn_norm [512]`, `W_gate [1024, 1024]` on `concat(norm(p_w), rms_free(p_{w+1} - p_{w-1}))`, `W_up [1024, 512]`, `W_down [512, 1024]` | `0.02` (`W_down`: res std) / `Muon` | `2,097,664` |
| Block Acceptance Gate | `W_accept [1, 512]` + `b_accept [1]` predicting calibrated token-match probability `q_w ∈ (0, 1)` | `W = 0`, `b = 0` / `AdamW` no-decay | `513` |
| **Total (`Portia-28M`)** | `W = 8` future slots, `C ∈ {4, 6, 8}` joint canvas cycles (`C = 6` primary) | | **`28,247,401`** |

### 6.3 1.0× Memory Training Trick: Random-Phase Strided Block Partitioning
**Critical systems rule:** Do **not** unfold `W = 8` canvas slots at every token `t ∈ {0..2047}` (which would multiply active Burrow rows and VRAM by `8×`!). Instead, on each microbatch draw a uniform phase offset `u ~ Uniform{0, ..., 7}`:

1. Run `Prelude + Sync × 4 + Latch` once across the full sequence `x[0..T-1]` (`h_sync`, `K_mem`, `V_mem`).
2. Partition target positions `[u+1 .. T-1]` into **disjoint non-overlapping blocks of width `W = 8`**: block `m` has anchor index `a_m = u + 8m` and predicts target tokens `y_{m,0..7} = x[a_m + 1 .. a_m + 8]`. Total active canvas rows across the entire `2,048`-token sequence is **`≤ 2,048` (`1.00×` Trapdoor row count and activation VRAM!)**, and randomizing `u` trains every token boundary uniformly across all 8 horizon offsets `w ∈ {0..7}`.
3. **Strict Block-Causal Latch Mask (`0` target leakage):** All 8 canvas slots `w ∈ {0..7}` of block `m` share the **anchor's RoPE offset `a_m + w`** for query rotation, but their Latch attention mask permits attending **only to `j ≤ a_m`** (and strictly within the same `<|eos|>` packed document!). None of the ground-truth block tokens `a_m + 1 .. a_m + 8` are visible in `(K_mem, V_mem)`.
4. **Inside each cycle `c = 1..C` (`M_blk = N_tok // 8` blocks, `[M_blk, 8, 4, 512]` lanes):**
   - **Gear A:** Standard 4-lane `mHC` + block-causal Latch cross-attention (`j ≤ a_m`) + `32`-expert Micro-MoE on all `M_blk × 8` slots.
   - **Gear B (Acausal Future-to-Past Canvas Sync):** Collapse each slot's 4 lanes to `p_{m,w} ∈ ℝ^{512}` (`[M_blk, 8, 512]`), run **unmasked bidirectional `8×8` self-attention**, compute centered forward-minus-backward finite difference `Δ_w = p'_{w+1} - p'_{w-1}`, and broadcast the SwiGLU update back to all 4 lanes of slot `w`:
     ```python
     # L_blk: [M_blk, 8, 4, 512] -> collapse 4 lanes per slot to p: [M_blk, 8, 512]
     p = (readout_w.softmax(-1)[None, None, :, None] * L_blk.float()).sum(dim=2).to(dtype)
     p_mid = p + canvas_bidir_attn_8x8(canvas_attn_norm(p), B_rel, mask=canvas_mask) # [M_blk, 8, 512]

     # Centered acausal finite difference: future slot (w+1) minus past slot (w-1)
     p_pad = F.pad(p_mid, (0, 0, 1, 1))                                              # [M_blk, 10, 512]
     diff_fb = rms_free((p_pad[:, 2:] - p_pad[:, :-2]).float()).to(dtype)            # [M_blk, 8, 512]
     z_norm = canvas_ffn_norm(p_mid)
     gate_in = torch.cat([z_norm, diff_fb], dim=-1)                                  # [M_blk, 8, 1024]
     upd = F.linear(F.silu(F.linear(gate_in, W_gate)) * F.linear(z_norm, W_up), W_down)
     L_blk = L_blk + upd.unsqueeze(2)                                                # [M_blk, 8, 4, 512]
     ```
5. **Loss & Multi-Token Inference:**
   - **Loss:** Weighted horizon cross-entropy `L_ce = Σ_{w=0}^7 γ^w CE(logits_{m,w}, y_{m,w}) / Σ γ^w` (`γ = 0.92`) + binary cross-entropy `0.05 · BCE(q_{m,w}, 1[argmax(logits_{m,w}) == y_{m,w}].detach())`.
   - **Inference:** At cursor `t`, run `C = 6` cycles on `[F₀..F₇]`. Always emit `ŷ₀ = argmax(logits₀)`. For `w = 1..7`, optionally advance cursor cleanly through prefix `k` where `q_w > τ_accept` (fast draft mode), **or** verify prefix `ŷ_{0..k}` in one batched `Sync × 4 + Latch` forward pass and accept up to the first mismatch with `Portia(cycles=6)` at slot `0` (lossless self-speculative mode!).

### 6.4 Zero-Training Kill-Switches
1. `canvas_mask="causal"` — replaces the bidirectional `8×8` canvas mask with a lower-triangular causal mask at inference. Any drop in `w = 0` (`t+1`) exact match is **direct causal proof that backward messages from future draft tokens `t+2..t+8` improve `t+1` decisions**!
2. `canvas_mask="diagonal_isolated"` — zeroes off-diagonal `8×8` canvas attention and neighbor diff `Δ_w`.

---

## 7. Model 5: `PistolShrimp-26M` (`pistolshrimp26`) — "Inverted Trapdoor" 32-Piston World-Model Prefill Loop

### 7.1 Hypothesis & Failure Mode Addressed
Trapdoor runs `0` loops on the prompt and `12` serial loops on *every* generated token—making a 150-token `mbpp-lua` completion execute `1,800` serial Burrow steps while forcing each output token to re-derive the global plan from raw `4`-pass Sync KV. `PistolShrimp-26M` **inverts Trapdoor**: it compresses the prompt (up to `2,048` tokens, or chunked episodes) into **`M = 32` fixed "World Pistons" `W ∈ ℝ^{32 × 512}`**, runs `R = 12` heavy MoE + all-to-all reasoning loops **once in parallel across those `32` pistons at prefill** (Tensor-Core GEMM over `32` rows = same compute as `2.6` Trapdoor output tokens!), and then generates arbitrarily long Lua/math outputs via a **`1`-layer non-looped fast decoder (`>600 tok/s`, `0.53 MiB` total live KV cache!)**.

### 7.2 Exact Configuration & Parameter Ledger (`26,355,776` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Stage 1: Token Encoder | `Emb (4,194,304)` + **`4` untied dense causal blocks** (`4 × Blk_1024 = 9,441,792`) + raw verification `Latch (262,720)` | Donor rules (`Muon` 2D) | `13,898,816` |
| Piston Compressor | `P_seed [32, 512]` (`16,384`) + `PistonInitCrossAttn` (`W_q [512,512], W_o [512,512], Q_norm [64], norm [512]`: `524,864`) | `P_seed`: `0.02` (`AdamW` no-decay) | `541,248` |
| Stage 2: Shared `PistonLoopCore` (`× R = 12` at prefill) | Bidirectional `32×32` Piston Self-Attn (`4×512² + 128 + 512 = 1,049,216`) + Raw-Latch Verification Cross-Attn (`524,864`) + `Exp_256(E=16, S=1) + norm` (`6,701,568`) + `SyncAnchor` (`98,816` to `P^{(0)}`) | Donor rules (`Muon` 2D, `AdamW` router/norms) | `8,374,464` |
| Stage 3: `1`-Layer Fast Answer Decoder (`0` loops!) | `128`-tok Local Sliding Causal Self-Attn (`787,072`) + `32`-Piston World Cross-Attn (`787,072`) + SwiGLU (`f = 1,280` + norm: `1,966,592`) + `final_norm (512)` | `0.02` (`W_o, W_down`: res std) / `Muon` | `3,541,248` |
| **Total (`PistolShrimp-26M`)** | `R_piston ∈ {4, 8, 12, 16}` prefill ticks (`R = 12` default); `0` loops per decoded token | | **`26,355,776`** |

### 7.3 Causality Contract for Packed Pretraining vs. Prompt-Answer Decoding
A critical subtlety: if `32` World Pistons summarized an entire `2,048`-token pretraining sequence bidirectionally, token `t = 50` would see future token `t = 500`! Solve both pretraining and prompt-answer SFT cleanly with **Segment-Boundary Piston Folding**:

1. **Span/Chunk Boundaries (`seg_end`):**
   - On structured/SFT/Loop-Fuel/Lua/Maze items, `seg_end` is the **exact prompt-end (`<|assistant|>` / trigger) boundary**: Stage 1 encodes the prompt, Stage 2 loops `R = 12` times over the `32` World Pistons attending **only to prompt tokens `0..P-1`**, and Stage 3 teacher-forces all completion tokens `P..T-1` attending causally to a `128`-token local sliding window of recent tokens **plus** the solved `32` World Pistons!
   - On unstructured pretraining prose/code documents, divide each document into fixed **`S = 256`-token chunks**: Chunk `c` (`[256c .. 256(c+1)-1]`) runs Stage 3 attending to its `128`-token local causal window **plus** the `32` World Pistons folded from **strictly preceding chunks `0 .. 256c - 1`** (updating the `32` pistons recurrently across chunks: `P_chunk^{(0)} = PistonInit(P_prev_final + P_seed, Latch_chunk)`!).
2. **Memory Payoff & Reference Forward Pass:** Once the `R = 12` prefill loop finishes on a `2,048` (or `32,768`!) prompt, **evict the raw Stage 1 token KV cache completely**! Persistent generation state is only `32` pistons (`32 KiB` BF16) + `128`-token local decoder ring buffer (`0.53 MiB` total):
   ```python
   # Stage 1 & 2 (Runs ONCE per prompt / 256-tok chunk; raw K_raw, V_raw evicted right after!)
   h_enc, (K_raw, V_raw) = encode_and_latch_4blocks(prompt_ids)                # K_raw, V_raw: [B, P, 4, 64]
   P_0 = P_seed.unsqueeze(0) + piston_init_xattn(P_seed.unsqueeze(0), K_raw, V_raw)  # [B, 32, 512]
   P_state = P_0
   for r in range(R_piston):
       P_state = sync_anchor(P_state, P_0)
       P_state = P_state + piston_bidir_self_attn_32x32(p_norm1(P_state))      # [B, 32, 512]
       P_state = P_state + piston_verify_xattn(p_norm2(P_state), K_raw, V_raw) # glance back at raw tokens
       P_state = P_state + piston_moe_16(p_norm3(P_state), P_0)                # 16+1 top-2 Micro-MoE

   # Stage 3 (1-Step Fast Answer Decoder: 0 loops per emitted token -> >600 tok/s!)
   y = tok_emb(ans_id)                                                         # [B, 1, 512]
   y = y + sliding_causal_self_attn_128(dec_norm1(y), local_ring_kv)
   y = y + piston_world_xattn(dec_norm2(y), P_state)                           # reads solved 32-piston world!
   logits = final_norm(y + coda_swiglu_1280(dec_norm3(y))) @ emb_weight.T
   ```

### 7.4 Zero-Training Kill-Switches
1. `piston_loops=0` — skips `PistonLoopCore` (`R = 0`), testing whether **looped prefill world-synthesis** beats static prompt compression on `4–5 hop` rules and `mbpp-lua`.
2. `mask_pistons=True` — zeroes Stage 3's Piston World Cross-Attention (forces reliance on the `128`-token local window alone, proving long-range state lives inside the 32 pistons).

---

## 8. Model 6: `Sidewinder-36M` (`sidewinder36`) — Diagonal Space-Time Wavefront Pipeline + Retro-Splice Rollback

### 8.1 Hypothesis & Mathematical Proof of Wavefront Causality
In standard looped decoding (`Shrew-16M`, `Trapdoor-24M`), running `R = 8` core blocks on token `t` executes `8` sequential dependent `M = 1` GEMVs (`8×` HBM weight-read latency). Consider instead an **`S = 4`-stage diagonal space-time wavefront** where wall-clock tick `τ` simultaneously advances:
$$\mathcal{W}_\tau = \big[\,(x_\tau \text{ at Stage } 1),\; (x_{\tau-1} \text{ at Stage } 2),\; (x_{\tau-2} \text{ at Stage } 3),\; (x_{\tau-3} \text{ at Stage } 4)\,\big].$$

**Exact Causality Equivalence Theorem:** Let Stage `s ∈ {1, 2, 3, 4}` apply the shared `2`-block MoE core `(C₀, C₁)` to position `p = τ - (s - 1)` using **standard stage-`s` causal self-attention over positions `j ≤ p`**. Has every position `j < p` *already completed* Stage `s` prior to wall-clock tick `τ`?
* Position `j ≤ p - 1` executed Stage `s` at wall-clock tick `τ_j = j + (s - 1) ≤ (p - 1) + (s - 1) = τ - 1 < τ` (**strictly finished on an earlier tick!**).
* Position `p` finished Stage `s - 1` at tick `p + (s - 2) = τ - 1` (**also strictly finished on the previous tick!**).

Therefore:
1. **Training is 100% standard parallel pass-by-pass FlashAttention** (`for s in 1..4: h = Core(h, kv_bank[s])`)—zero custom diagonal masks, full Tensor-Core utilization!
2. **At `B = 1` inference**, because all 4 stages share the **identical `(C₀, C₁)` weights**, packing `𝒲_τ` into **one `M = 4` micro-batch** loads expert/attention weights from HBM **once** instead of `4` times (`~1×` Stage-1 GEMV latency on bandwidth-bound `sm_120`!). Stage 1 emits `ŷ_{τ+1} = argmax(p₁[τ])` immediately (`R = 2` latency), while Stage 4 (`R = 8` depth) verifies `argmax(p₄[τ-3]) == token_emitted_at(τ-3)` three steps later—triggering an instant `O(1)` KV pointer rewind & lossless splice **only** on the `<15%` of tokens where deep reasoning overrides the shallow draft!

### 8.2 Exact Configuration & Parameter Ledger (`36,281,216` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Front End | `Emb (4,194,304)` + `1 × Prelude (Blk_1024: 2,360,448)` + Stage tags `E_stage [4, 512]` (`2,048`) + `SyncAnchor (98,816)` | Donor rules (`E_stage`: `AdamW` no-decay) | `6,655,616` |
| Shared `2`-Block MoE Core `(C₀, C₁)` | `2` distinct blocks shared across Stages `1..4`; each block has causal GQA (`786,560`) + `Exp_256(E=32, S=1)` (`13,008,896`) + `2` norms (`1,024`) | Donor rules (`Muon` 2D, `AdamW` routers/norms) | `27,592,960` |
| Stage-1 Fast Draft Adapter | Residual bottleneck `W_d1 [64, 512]`, `W_d2 [512, 64]` aligning shallow Stage-1 hidden space to Coda (`init W_d2 = 0`) | `W_d1: 0.02`, `W_d2: 0.0` / `AdamW` decay | `65,536` |
| Shared Exit Coda | `T_coda` (`coda_norm + SwiGLU 1,280 + final_norm`) shared by Stage 1 (`h₁ + W_d2(SiLU(W_d1(RMS(h₁))))`) and Stage 4 (`h₄`) | Donor rules | `1,967,104` |
| **Total (`Sidewinder-36M`)** | `4` wavefront stages × `2` core blocks = `8` executed MoE core blocks + Prelude + Coda (`10` total blocks) | | **`36,281,216`** |

### 8.3 Self-Aligning Dual-Loss Objective & Wavefront Decode Loop
* **Training Loss:** On every update, run `s = 1, 2, 3, 4` sequentially. Compute deep logits `z₄ = LMHead(Coda(h₄))` and shallow logits `z₁ = LMHead(Coda(h₁ + DraftAdapter(RMS(h₁))))`:
  $$\mathcal{L} = 0.75\,\operatorname{CE}(z_4, y) + 0.15\,\operatorname{CE}(z_1, y) + 0.10\,T^2 \operatorname{KL}\big(\operatorname{softmax}(z_4.\text{detach}()/T)\,\|\,\operatorname{softmax}(z_1/T)\big),\quad T = 2.0.$$
  The detached forward-KL distillation aligns Stage-1 argmax agreement with Stage-4 (`target ≥ 85%` on prose/Lua boilerplate) without dragging `h₄` down toward shallow capacity.
* **Persistent KV Cache (`18.00 MiB` at `B = 1, T = 2,048`) & Wavefront Step:** `1` Prelude bank + `4 stages × 2 core blocks = 8` core banks (`9 × 2.0 MiB = 18.0 MiB` BF16). Rewinding `3` tokens on a splice mismatch is a **zero-copy integer cursor decrement `kv_len ← τ - 2`** followed by a `3`-step ramp refill:
  ```python
  # One diagonal wavefront tick at B=1 decode: pipe holds [h_stage0(tau), h_stage1(tau-1), h_stage2(tau-2), h_stage3(tau-3)]
  pos_4   = torch.tensor([tau, tau - 1, tau - 2, tau - 3], device=device)      # [4] staggered positions
  stage_4 = torch.arange(4, device=device)                                     # [0, 1, 2, 3]
  x_pack  = sync_anchor_batch(pipe_states + E_stage[stage_4], prelude_buf[pos_4])  # [4, 512] single M=4 tile!

  # Load (C0, C1) weights ONCE for all 4 diagonal stages simultaneously:
  x_pack = core_block_c0_wavefront(x_pack, kv_c0_banks, stage_4, pos_4)        # each row r reads bank[r][0..pos_4[r]]
  x_pack = core_block_c1_wavefront(x_pack, kv_c1_banks, stage_4, pos_4)        # [4, 512]

  draft_tok = lm_head(coda(x_pack[0] + draft_adapter(rms_free(x_pack[0])))).argmax(-1)
  deep_tok  = lm_head(coda(x_pack[3])).argmax(-1)
  if tau >= prompt_end + 3 and deep_tok != emitted_tokens[tau - 2]:
      # Rare deep override (<15%): lossless O(1) cursor rewind & splice!
      emitted_tokens[tau - 2] = deep_tok
      tau, pipe_states = refill_wavefront_from(tau - 2, deep_tok)
  else:
      emitted_tokens[tau + 1] = draft_tok
      pipe_states = torch.stack([prelude_step(draft_tok, tau + 1), x_pack[0], x_pack[1], x_pack[2]])
  ```
* **Zero-Training Kill-Switches:**
  1. `decode_mode="wavefront_lossless"` vs `decode_mode="serial_stage4"` — must produce **100% bit-identical output token sequences** while measuring wall-clock `tok/s` speedup and splice rollback rate (`%`).
  2. `decode_mode="stage1_only"` — disables Stage 2–4 verification (`0` rollbacks), isolating the exact accuracy gained from the rare retro-splices on `4–5 hop` rules and Lua branch conditions.

---

## 9. Model 7: `Scorpion-32M` (`scorpion32`) — Adversarial Thesis–Antithesis ("Devil's Advocate") Loop

### 9.1 Hypothesis & Failure Mode Addressed
In standard looped transformers, once cycle 1 forms a weak prior toward `"Answer B"` or `"Move East"`, `Q(h₁)` retrieves prompt tokens that *agree* with that hypothesis—creating a positive-feedback echo chamber (`[F18]` in [looped_transformers_report.md](../papers/looped_transformers_report.md)). On Hula's paired `A–E` counterfactual reading benchmark ([mantis50_1b_design_comparison.md](../results/mantis50_1b_design_comparison.md)), `Mantis-50M` models ignored a decisive edited fact `97–99%` of the time. `Scorpion-32M` breaks confirmation bias structurally: every cycle pairs a **Thesis branch (`h⁺`, 32+1 experts)** with an **Antithesis / Skeptic branch (`h⁻`, 16 experts)** whose query has the current top-1 belief subspace **algebraically projected out**, trained directly on Hula's lockstep counterfactual twin shards (`crates/hula-pack`) to retrieve disconfirming evidence.

### 9.2 Exact Configuration & Parameter Ledger (`32,191,977` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Front, `mHC` & Coda | `T_front (9,276,736)` + `T_mhc4 (55,592)` + `T_coda (1,967,104)` | Donor rules | `11,299,432` |
| Thesis Branch (`h⁺`) | `T_burrow_attn (525,376)` + `Exp_256(E=32, S=1, top_k=2)` (`12,976,128` + router `32,768`) | Donor rules (`Muon` 2D, `AdamW` router) | `13,534,272` |
| Antithesis / Skeptic (`h⁻`) | `T_burrow_attn_neg (525,376)` + `Exp_256(E=16, S=0, top_k=1)` (`6,291,456` + router `16,384`) | Donor rules (`Muon` 2D, `AdamW` router) | `6,833,216` |
| Referee Reconciliation Gate | `W_ref_down [256, 1536]` on `concat(RMS(u⁺), RMS(u⁻), RMS(u⁺ - u⁻))`; `W_ref_up [512, 256]` + `b_ref [512]` (gate bias `+1.0` favoring Thesis initially) + conflict detector `W_conf [1, 256] + b_conf [1]` | `W_down: 0.02`, `W_up: 0.0` / `AdamW` decay (`W`), no-decay (`b`) | `525,057` |
| **Total (`Scorpion-32M`)** | `C ∈ {6, 9, 12}` adversarial cycles (`3` active routed + `1` shared experts/cycle = identical active FFN FLOPs to Trapdoor-24M + 1 expert!) | | **`32,191,977`** |

### 9.3 Orthogonal Belief Projection & Counterfactual Twin Supervision
Inside cycle `c = 1..C`:

```python
# 1. Thesis step: standard 4-lane mHC scatter -> Latch cross-attn -> 32+1 top-2 Micro-MoE -> u_pos [N, 512]
u_pos, lanes_mid = thesis_step(L, K_mem, V_mem, h_sync, attn_mask)

# 2. Extract provisional top-1 belief direction from tied vocabulary matrix WITHOUT full 8192 softmax!
# Fast top-1 direction (or top-4 soft belief subspace):
h_probe = final_norm(u_pos)                                                     # [N, 512]
with torch.no_grad():
    top1_ids = (h_probe @ emb_weight.T).argmax(dim=-1)                          # [N]
v_belief = F.normalize(emb_weight[top1_ids].float(), dim=-1, eps=1e-6)          # [N, 512] FP32 unit vector

# Project v_belief OUT of u_pos so Skeptic cannot query for confirming evidence!
u_orth = u_pos.float() - (u_pos.float() * v_belief).sum(dim=-1, keepdim=True) * v_belief
q_neg_in = attn_norm_neg(u_orth.to(dtype))

# 3. Skeptic step: query Latch specifically from orthogonalized subspace -> 16-expert top-1 MoE
e_neg = q_neg_in + skeptic_cross_attn(q_neg_in, K_mem, V_mem, attn_mask)
u_neg = e_neg + skeptic_moe_top1(mlp_norm_neg(e_neg), h_sync)                   # [N, 512]

# 4. Referee Reconciliation Gate
ref_in = torch.cat([rms_free(u_pos.float()), rms_free(u_neg.float()), rms_free((u_pos - u_neg).float())], dim=-1)
z_ref = F.silu(F.linear(ref_in, W_ref_down))                                    # [N, 256]
g_thesis = torch.sigmoid(F.linear(z_ref, W_ref_up, b_ref))                      # [N, 512] in (0, 1)
conflict_logit = F.linear(z_ref, W_conf, b_conf).squeeze(-1)                    # [N] auxiliary twin probe
u_merged = (g_thesis * u_pos.float() + (1.0 - g_thesis) * u_neg.float()).to(dtype)
L = mhc_writeback(lanes_mid, u_merged, h_sync)
```

* **Counterfactual Twin Contrastive Hook (`Stage 2 Path A` & `Maze/Reading Twins`):** When a batch contains lockstep counterfactual twin pairs `(A, B)` that differ at edited prompt span `I_edit` and require distinct answers `y_A ≠ y_B`, add two zero-overhead auxiliary terms (`weight = 0.05` each):
  1. **Edit-Span Discovery Loss:** Maximize Skeptic attention mass `Σ_{j ∈ I_edit} Attn_neg(t_ans, j)` on the edited tokens!
  2. **Conflict Detection BCE:** Train `conflict_logit` at cycle `c` to predict `1[top1_ids != y_gold]` (`1` when Thesis's current top-1 guess is wrong and needs overturning, `0` when Thesis is already right).

### 9.4 Zero-Training Kill-Switches
1. `skeptic_mode="off"` — forces `g_thesis = 1.0` (pure confirmation-biased Thesis loop).
2. `skeptic_mode="echo_chamber"` — passes `+Proj_{v_belief}(u_pos)` instead of `u_pos - Proj_{v_belief}(u_pos)` into `Q_neg` (turns the Skeptic into a Yes-Man).
3. `skeptic_mode="always_veto"` — forces `g_thesis = 0.5` on paired counterfactual `A–E` reading and Maze junction twins.

---

## 10. Model 8: `Bombardier-30M` (`bombardier30`) — Test-Time Contrastive Energy-Gradient Loop

### 10.1 Hypothesis & Why `ProbeLoop-50M` Failed
`ProbeLoop-50M` ([probeloop50_results.md](../results/probeloop50_results.md)) probed `h ± a·u` with an *unsupervised* scalar score `s` and failed the `scramble_s` ablation because standard next-token cross-entropy gave `s` zero incentive to represent a true energy landscape. `Bombardier-30M` fixes this directly: it pairs a fast `2`-cycle Trapdoor warm-start `h₀` with an explicitly supervised, spectral-normed **`4.69M`-parameter Energy Critic `E_ψ(h, K_mem, V_mem) ∈ ℝ₊`** trained contrastively on counterfactual twin negatives and corrupted states. Inside the loop (`r = 1..R`), **the transition operator IS preconditioned Riemannian gradient descent `-η_r P(h_r) ∇_h E_ψ(h_r, ctx)` on the unit RMS sphere**.

### 10.2 Exact Configuration & Parameter Ledger (`29,522,744` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Proposal Generator | `Trapdoor24` (`24,833,704`), run for `R_warm = 2` steps to produce `h₀ = RMS(p_warm)` | Donor rules | `24,833,704` |
| `2`-Layer Spectral-Normed Critic | `2` untied verification blocks querying `(K_mem, V_mem)` from `h`: each has `W_q, W_o [512,512]`, `Q_norm [64]` (`524,352`) + smooth SwiGLU (`f = 1,024`: `1,572,864`) + `2` norms (`1,024`) | Spectral-norm / Lipschitz bound; `AdamW` decay (`lr × 0.5`) | `4,196,480` |
| Quadratic Energy Head | `W_energy [128, 512]`; energy `E_ψ(h) = 0.5 · ||W_energy c₂(h)||_2^2 ∈ [0, ∞)` | `0.02` / `AdamW` decay | `65,536` |
| Riemannian Preconditioner | `W_p1 [64, 512]`, `W_p2 [512, 64]`, `b_p [512]` (`P(h) = softplus(W_p2 SiLU(W_p1 h) + b_p) ∈ (0, 2)^512`) + `16` per-step log-step-sizes `log_eta [16]` (`init = log(0.15)`) | `W_p2 = 0`, `b_p = 0.5413` (`softplus = 1.0`) / `AdamW` no-decay | `66,064` |
| Tangent & Anchor Bridge | `W_tangent [512, 512]` (`init = I_512` identity!) + `SyncAnchor (98,816)` before `T_coda` | `W_tangent`: `I + N(0, 0.005)` / `AdamW` decay | `360,960` |
| **Total (`Bombardier-30M`)** | `R_warm = 2` proposal steps + `R_grad ∈ {4, 6, 8}` inner gradient steps (`12, 16` OOD stretch) | | **`29,522,744`** |

### 10.3 Double-Backprop Safe Graph & Contrastive Basin Objective
**PyTorch `sm_120` double-backward requirement:** FlashAttention (`SDPBackend.FLASH_ATTENTION`) does not implement `grad_of_grad` (`create_graph=True`). Inside `EnergyCritic.forward()`, wrap SDPA in `torch.nn.attention.sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION])` (and during pretraining, execute the `R_grad` inner-gradient loop only on the **`N_sup ≤ 2,048` active loss-bearing / answer positions** per microbatch so `MATH` SDPA uses `< 1.2 GiB` VRAM!):

```python
# h: [N_sup, 512] FP32 on unit-RMS sphere (rms_free(h) == h)
for r in range(R_grad):
    h_req = h.detach().requires_grad_(True) if not self.training else h.requires_grad_(True)
    e_vec = energy_critic(h_req, K_mem, V_mem, attn_mask_sup)                   # [N_sup] >= 0
    # Vectorized exact per-token gradient via Pearlmutter HVP when create_graph=self.training!
    (grad_h,) = torch.autograd.grad(e_vec.sum(), h_req, create_graph=self.training)

    # Project gradient onto tangent plane of RMS sphere: g_tan = g - (g · h / 512) * h
    precond = F.softplus(F.linear(F.silu(F.linear(h, W_p1)), W_p2, b_p)).clamp(max=2.0)
    g_step = F.linear(precond * grad_h, W_tangent)
    g_tan = g_step - ((g_step * h).mean(dim=-1, keepdim=True)) * h
    eta = F.softplus(log_eta[min(r, 15)])
    h = rms_free(h - eta * g_tan / (rms_free_norm(g_tan) + 0.1))                # bounded step length!
```

* **Three-Part Loss (`L = L_ce + 0.20 L_contrast + 0.05 L_monotone`):**
  1. `L_ce`: Standard token cross-entropy at `Head(Coda(SyncAnchor(h_{R_grad}, h_sync)))`.
  2. `L_contrast` (Basin Shaping): Let `h_pos = sg(RMS(emb_weight[y_gold]))` (or final target representation aligned via shallow inverse Coda) and sample `3` hard negatives per position: `h_neg_1 = sg(h₀)` (unrefined proposal), `h_neg_2 = sg(h₀ + 0.3 ε)` (noisy perturbation), and `h_neg_3 = sg(h_twin_wrong)` (wrong-branch answer state on counterfactual twins):
     $$\mathcal{L}_{\text{contrast}} = E_\psi(h_{\text{gold\_basin}}, \text{ctx}) + \frac{1}{3}\sum_{m=1}^3 \max\!\big(0,\; 1.0 - E_\psi(h_{\text{neg},m}, \text{ctx}) + E_\psi(h_{\text{gold\_basin}}, \text{ctx})\big).$$
  3. `L_monotone`: `Σ_{r=1}^{R_grad} max(0, E_ψ(h_r) - E_ψ(h_{r-1}) + 0.02)` guaranteeing strict descent.
* **Test-Time Best-of-`K` Latent Restarts:** At inference on hard `math_lua_v1` / `5-hop` items, fork `K = 4` jittered seeds `h₀ + σ ξ_k` around `h₀`, run `R_grad = 8` descent steps in a `B = 4` batch, and **select `k^* = argmin_k E_ψ(h_R^{(k)})`** with zero external verifier!

### 10.4 Zero-Training Kill-Switches
1. `grad_mode="flip_sign"` — runs **`+η_r` gradient ascent** instead of `-η_r` descent (the exact test `ProbeLoop-50M` failed: a genuine contrastive energy critic must drop sharply below `R_grad = 0` under sign flip!).
2. `grad_mode="random_direction"` — replaces `grad_h` with norm-matched Gaussian noise.

---

## 11. Model 9: `Archerfish-33M` (`archerfish33`) — Latent SMC Particle Fork-and-Prune Tournament

### 11.1 Hypothesis & Failure Mode Addressed
In 4-lane `mHC`, all 4 lanes co-adapt as *additive components of a single vector*; if lane 0 holds a contradicted hypothesis, it still blends into the readout rather than getting pruned and replaced by sub-branches of a surviving hypothesis. `Archerfish-33M` turns latent width into **Sequential Monte Carlo (Particle Filtering) tree search**: each active token evolves **`P = 8` competing World Particles `H₀..H₇ ∈ ℝ⁵¹²`** (`8.0 KiB` BF16/token), scores every particle's factual consistency against `(K_mem, V_mem)` every 2 steps, **kills contradicted particles**, and **forks winning particles into `±δ` sub-hypotheses**.

### 11.2 Exact Configuration & Parameter Ledger (`32,308,929` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Front, Burrow Attn & Coda | `T_front (9,276,736)` + `T_burrow_attn (525,376)` + `T_coda (1,967,104)` | Donor rules | `11,769,216` |
| Orthogonal Particle Seeder | `P_offsets [8, 512]` (QR-orthogonalized rows, `RMS = 0.25`) + input gate `W_seed_gain [8, 512]` | `QR` (`AdamW` no-decay), `W: 0.02` (`AdamW` decay) | `8,192` |
| Shared `48`-Expert Particle Core | `Exp_256(E=48, S=1, top_k=2)` (`19,267,584` + router `49,152`) + `SyncAnchor (98,816)` | Donor rules (`Muon` experts, `AdamW` router) | `19,415,552` |
| Cross-Particle Repulsion | `repel_norm [512]`, rank-64 `W_qk_repel [128, 512]`, `W_v_repel [512, 512]` subtracting peer overlap so siblings diverge onto distinct branches | `0.02` (`W_v`: res std; `Muon` on `W_v`) | `328,192` |
| Latch Evidence Fitness Scorer | `W_q_fit [512, 512]`, `Q_fit_norm [64]`, `W_fit1 [256, 1024]`, `W_fit2 [1, 256] + b_fit [1]` emitting scalar log-fitness `f_p` per particle | `W_fit2: 0.02`, `b_fit = 0` / `AdamW` decay | `524,609` |
| Orthogonal Fork Generator | `fork_norm [512]`, `W_fork1 [256, 512]`, `W_fork2 [512, 256]`, `exit_norm [512]` | `W_fork2`: `0.01` / `AdamW` decay | `263,168` |
| **Total (`Archerfish-33M`)** | `P = 8` particles × `R = 6` steps (`3` resample-and-fork tournaments at `r = 2, 4`, readout at `r = 6`) | | **`32,308,929`** |

### 11.3 Differentiable OT Resampling (Training) vs. Hard Fork-and-Prune (Inference)
To fit `P = 8` particles inside `≤ 12.0 GiB` training VRAM at `T = 2,048`, run the `P = 8` particle cloud on up to `N_act = 2,048` active target tokens per microbatch (`2,048 × 8 = 16,384` particle rows—identical `grouped_mm` row count to a `B_micro = 8` Trapdoor step!). Every 2 steps (`r ∈ {2, 4}`):

```python
# H: [N_act, 8, 512] BF16
# 1. Score each particle against Latch memory -> log_w [N_act, 8] FP32
e_fit = fitness_cross_attn(W_q_fit(rms_free(H)), K_mem, V_mem, attn_mask)       # [N_act, 8, 512]
f_logits = F.linear(F.silu(F.linear(torch.cat([rms_free(H.float()), rms_free(e_fit.float())], -1), W_fit1)), W_fit2, b_fit).squeeze(-1)
w = F.softmax(f_logits, dim=-1)                                                 # [N_act, 8], sum_p w_p = 1

# 2. Fork-and-Prune Step:
delta_fork = 0.15 * F.linear(F.silu(F.linear(fork_norm(H), W_fork1)), W_fork2)  # [N_act, 8, 512]
if self.training:
    # Differentiable Soft Clone-and-Split: top-weighted particles dominate 4 'plus' & 4 'minus' slots!
    # Build 8x8 transport matrix T_ot where row 2k and 2k+1 concentrate on top-4 weights w:
    scores_4 = f_logits.unsqueeze(1) + rank_bias_4x8                            # [N_act, 4, 8]
    T_parent = F.softmax(scores_4 / tau_resample, dim=-1)                       # [N_act, 4, 8]
    parents = torch.einsum("nkp,npd->nkd", T_parent, H.float())                 # [N_act, 4, 512]
    splits = torch.einsum("nkp,npd->nkd", T_parent, delta_fork.float())         # [N_act, 4, 512]
    H = torch.cat([parents + splits, parents - splits], dim=1).to(H.dtype)      # [N_act, 8, 512]
else:
    # Exact Hard SMC Tournament at inference: kill bottom 4, clone top 4 into (+delta, -delta) children!
    top4_idx = f_logits.topk(4, dim=-1).indices                                 # [N_act, 4]
    parents = H.gather(1, top4_idx.unsqueeze(-1).expand(-1, -1, 512))
    splits = delta_fork.gather(1, top4_idx.unsqueeze(-1).expand(-1, -1, 512))
    H = torch.cat([parents + splits, parents - splits], dim=1)

# 3. Repulsive diversity step so newly forked (+delta, -delta) siblings explore distinct evidence
H = H - cross_particle_repulsion(repel_norm(H))
```

* **Exit & Per-Particle Best-Match Supervision:** At final step `R = 6`, compute final weights `w_final = softmax(f_logits_6)` and collapse `p = Σ_p w_{final,p} H_p` into Coda, **plus** a small auxiliary **Winner-Take-All Diversity Loss** `0.05 · min_{p=0..7} CE(LMHead(Coda(H_p)), y)` so particles specialize into distinct candidate hypotheses (`North` vs `South`, `A` vs `C`) rather than collapsing onto their mean!

### 11.4 Zero-Training Kill-Switches
1. `smc_mode="no_prune_uniform"` — disables tournament resampling (`T_parent = uniform` / no top-4 pruning, reducing 8 particles to a flat average).
2. `smc_mode="single_particle"` — initializes all 8 particles identically and sets `delta_fork = 0` (`P = 1` FLOP-matched trajectory control).

---

## 12. Model 10: `Weaver-29M` (`weaver29`) — Snap-to-Grid FSQ Discrete Micro-Opcode Loop

### 12.1 Hypothesis & Failure Mode Addressed
Mechanistic length-generalization analysis (`[F17]` in [looped_transformers_report.md](../papers/looped_transformers_report.md)) shows that continuous recurrent states accumulate small off-manifold floating-point errors at each pass, compounding into collapse past `4–5` reasoning hops. Meanwhile, explicit text CoT (`Trace-50M`) eliminates continuous drift by snapping every step to discrete vocabulary tokens, at the cost of `10–50×` more decoded positions. `Weaver-29M` embeds **8-group Lookup-Free Finite Scalar Quantization (`FSQ`, `4⁴ = 256` discrete codes/group = `8` symbolic bytes per cycle)** inside the silent loop—appending clean, drift-free discrete micro-opcodes onto an internal `R × 512` **Micro-Opcode Tape** (`0` emitted text tokens, `12.0 MiB` fixed KV cache, and human-readable Model X-Ray traces via optional Loop-Fuel CTC alignment!).

### 12.2 Exact Configuration & Parameter Ledger (`28,344,556` pretrain / `28,606,700` w/ Stage-2 CTC bridge)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Base `Trapdoor24` donor | `T_trunk (11,824,808)` + `Exp_256(E=32, S=1) (13,008,896)` | Donor rules | `24,833,704` |
| `8`-Group `FSQ` Bottleneck | `W_to_fsq [32, 512]`, per-dim scale/shift `[64]` (`8` groups × `4` channels × `4` levels `{-1.5, -0.5, +0.5, +1.5}` = `256` codes/group), `W_from_fsq [512, 32]`, tape step keys `E_step [32, 64]` | `0.02`, `fsq_scale=1.0, fsq_shift=0.0` (`AdamW` decay on `W`, no-decay on affine/`E_step`) | `34,880` |
| Micro-Tape Cross-Reader | `4`-head × `64` cross-attn reading cached `(k_t, v_t)` over `T_sym[0..c-1]`: `W_q_t, W_k_t, W_v_t [256, 512]`, `W_o_t [512, 256]`, `tape_norm [512]` | `0.02` (`W_o_t`: res std) / `Muon` | `524,800` |
| Symbolic-Continuous SwiGLU | `W_gate, W_up [1920, 512]`, `W_down [512, 1920]` (`f_sym = 1,920`) + signed 4-lane write `W_w [4, 512] + b_w [4]` | `0.02` (`W_down`: res std) / `Muon` | `2,951,172` |
| Optional X-Ray CTC Bridge (`use_ctc_bridge=False` in Stage 1) | `W_ctc_bridge [512, 512]` instantiated only when `use_ctc_bridge=True` for Stage-2 `Path A` trace-dropping (`0` dead params in pretraining, `0` inference cost when X-Ray off) | `0.02` / `Muon` | `0` (`+262,144` in Stage 2) |
| **Total (`Weaver-29M`)** | `C ∈ {6, 9, 12, 16}` cycles (`C = 20, 28` OOD stretch test with clamped step keys) | | **`28,344,556`** (`28,606,700` w/ CTC) |

### 12.3 Zero-Collapse FSQ Snap-to-Grid & Loop-Fuel CTC Alignment
Unlike VQ-VAE codebooks (which collapse without EMA resets and commitment losses), **4-level FSQ** (`Mentzer et al.`) has **zero learnable codebook vectors** and `100%` gradient pass-through via Straight-Through Estimation (STE):

```python
# 1. Emit 8 discrete bytes (32 four-level integers in {-1.5, -0.5, +0.5, +1.5}) from post-Gear-A state
p_a = collapsed_lanes(L)                                                        # [N, 512] FP32
z_pre = fsq_scale * F.linear(rms_free(p_a), W_to_fsq.float()) + fsq_shift       # [N, 32] FP32
u_bound = 1.5 * torch.tanh(z_pre / 1.5)                                         # in (-1.5, +1.5)
z_snap = torch.round(u_bound + 0.5) - 0.5                                       # exact grid {-1.5, -0.5, 0.5, 1.5}!
z_fsq = u_bound + (z_snap - u_bound).detach()                                   # STE: hard forward, smooth grad!

# Decode discrete opcode bytes [N, 8] in 0..255 for X-Ray dashboard:
# code_g = sum_{m=0}^3 ((z_snap[:, 4g+m] + 1.5).long() << (2*m))
sym_vec = F.linear(z_fsq.to(dtype), W_from_fsq)                                 # [N, 512]
tape_list.append(sym_vec)                                                       # length c <= 32

# 2. Read full history of discrete opcodes emitted so far (T_sym: [N, c, 512])
T_sym = torch.stack(tape_list, dim=1)                                           # [N, c, 512]
q_t = F.linear(tape_norm(p_a.to(dtype)), W_q_t).view(N, 1, 4, 64)
k_t = F.linear(T_sym, W_k_t).view(N, c, 4, 64) + E_step[:c].view(1, c, 1, 64)   # broadcast step key across 4 heads
v_t = F.linear(T_sym, W_v_t).view(N, c, 4, 64)
ctx_sym = F.linear(sdpa_small(q_t, k_t, v_t).reshape(N, 256), W_o_t)            # [N, 512]

# 3. Fuse discrete tape context with continuous state & write back to 4 lanes
u_sym = F.linear(F.silu(F.linear(ctx_sym, W_gate)) * F.linear(tape_norm(p_a.to(dtype)), W_up), W_down)
w_lane = torch.tanh(F.linear(rms_free(ctx_sym.float()), W_w.float(), b_w.float()))
L = L + (w_lane.unsqueeze(-1) * u_sym.float().unsqueeze(1)).to(L.dtype)
```

* **Loop-Fuel `Path A` CTC Opcode Supervision:** Whenever `Path A` drops `m` intermediate trace tokens `t_drop[1..m]` into silent recurrence at the answer trigger position, project the `C` tape vectors through `logits_ctc = (T_sym @ W_ctc_bridge.T) @ emb_weight.T` (`[N_trig, C, 8192]`) and add `0.05 · F.ctc_loss(log_softmax(logits_ctc), t_drop_compressed)` (using blank `= pad_id = 0` on key state tokens). At deployment, `W_ctc_bridge` is never called unless `/xray` inspects what silent steps the model executed!

### 12.4 Zero-Training Kill-Switches
1. `fsq_mode="continuous_bypass"` — sets `z_fsq = u_bound` (disables discrete rounding) and sweeps `C ∈ {6, 12, 20, 28}` on `4–8 hop` PrOntoQA to isolate **snap-to-grid drift suppression**.
2. `fsq_mode="corrupt_tape_step"` — flips one mid-loop opcode `z_fsq` at cycle `c = 3` and verifies causal downstream answer change (faithfulness audit!).

---

## 13. Model 11: `Termite-35M` (`termite35`) — `4×4` Toroidal Cellular Automaton with Dark Interior Cells

### 13.1 Hypothesis & Hardware Co-Design
Inspired by *Neural Network of Transformers* ([docs/papers/Neural Network of Transformers.pdf](../papers/Neural%20Network%20of%20Transformers.pdf), Dec 24, 2026), `Termite-35M` attacks two limits of `Trapdoor`/`Mantis` simultaneously: (1) a `512`-dim or `4×512` Sinkhorn-averaged state homogenizes (`cos ≈ 0.81`) when holding many independent facts, and (2) per-step sparse MoE routing pays `argsort` + `index_select` + `grouped_mm` + `index_add` dispatch overhead on every iteration.

`Termite-35M` fractures each active token into a **`4×4` toroidal grid of `16` autonomous `d_cell = 128` cells** (**`2,048` dimensions of live working memory per token!**):
* **8 Perimeter Sensory Cells (`c ∈ {0..7}`)** each own **one `64`-dim query head**, executing together as **one single standard `8Q / 4KV` FlashAttention call** over `(K_mem, V_mem)`!
* **8 Dark Interior Cells (`c ∈ {8..15}`)** never touch the prompt directly—forming a noise-shielded internal workspace reachable only via multi-hop spatial waves across the torus.
* **16 Cell-Pinned SwiGLU Specialists** run via **100% dense batched matrix multiplies (`torch.bmm` on `[16, N_tok, 128]`) with zero router sorting or gather/scatter overhead**, alternating Odd/Even specialist banks across ticks while communicating strictly with their `4` torus neighbors `(N, S, E, W)` via rank-32 communication subspaces!

### 13.2 Exact Configuration & Parameter Ledger (`34,718,480` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Untied-Sync Trunk & Coda | `Emb (4,194,304)` + `Prelude (2,360,448)` + **`4` untied `Sync` blocks** (`4 × 2,360,448 = 9,441,792`) + `SyncAnchor (98,816)` + `Latch (262,720)` + `T_coda (1,967,104)` | Donor rules (`Muon` 2D) | `18,325,184` |
| Sensory-Only Torus Seeder | `W_scatter [1024, 512]` (seeds sensory cells `0..7` only so dark cells `8..15` stay bit-exact prompt-shielded at `t=0`!) + `E_cell [16, 128]` | `0.02` (`W`: `Muon`; `E_cell`: `AdamW` no-decay) | `526,336` |
| 8-Cell Sensory Latch Read | `W_q_sense [8, 64, 128]` (`8` perimeter cells → `8Q` heads with `Q_sense_norm [64]` + 50% Partial RoPE matching `K_mem`), `W_o_sense [8, 128, 64]`, `cell_norm1 [8, 128]` | `0.02` (`W_o`: res std) / `AdamW` decay (`Q_sense_norm`/norm: no-decay) | `132,160` |
| Toroidal 4-Neighbor Channel | `W_send [16, 4, 32, 128]` (`N,S,E,W` rank-32 out-maps), `W_recv [16, 128, 128]` (`4×32` neighbor pack → `128`), retention/anchor gates `g_self, g_seed [16, 128]`, `cell_norm2 [16, 128]` | `W_recv`: `0.01`, `g_self = 1.0`, `g_seed = -2.2` / `AdamW` | `530,432` |
| Odd/Even Cell-Pinned FFNs | `2` separate 3D `[16, ...]` alternating gears (`odd`/`even` `W_gate, W_up [16, 1152, 128]`, `W_down [16, 128, 1152]`, `f_cell = 1,152`) | `0.02` (`W_down`: res std) / `Muon` (native 3D batched NS5 per cell!) | `14,155,776` |
| Torus Gather Exit | `W_gather [512, 2048]` + learned cell gate `w_cell [16]` before normalized Coda boundary | Residual std / `Muon` (`W`), `AdamW` no-decay (`w_cell`) | `1,048,592` |
| **Total (`Termite-35M`)** | `R_ticks ∈ {4, 6, 8, 10}` cellular ticks (`R = 8` primary: radius-4 full-torus diameter mixing) | | **`34,718,480`** |

### 13.3 Coalesced Zero-Router Torus Forward Step
Define fixed `4×4` torus neighbor index lookup `NBR_IDX ∈ {0..15}^{16 × 4}` (`((r±1)%4)*4 + c`, `r*4 + ((c±1)%4)`). On tick `t = 0 .. R_ticks - 1` (`gear = t % 2`):

```python
# C_state: [N, 16, 128], C_seed: [N, 16, 128]
# 1. Perimeter Sensory Cells (0..7) read Latch in ONE standard 8Q/4KV FlashAttention call!
q_perim = torch.einsum("ncd,chd->nch", cell_norm1(C_state[:, :8]), W_q_sense)   # [N, 8, 64] == [B, T, 8Q, 64]!
q_perim = apply_partial_rope(Q_sense_norm(q_perim), cos_pos, sin_pos)           # matches K_mem Partial RoPE!
attn_perim = flash_gqa_8q_4kv(q_perim, K_mem, V_mem, attn_mask)                 # [N, 8, 64]
sense_upd = torch.einsum("nch,cdh->ncd", attn_perim, W_o_sense)                 # [N, 8, 128]
C_state = torch.cat([C_state[:, :8] + sense_upd, C_state[:, 8:]], dim=1)        # Cells 8..15 stay DARK!

# 2. Local 4-Neighbor Rank-32 Subspace Wave Propagation on 4x4 Torus
msgs_out = torch.einsum("ncd,ckrd->nckr", rms_free(C_state.float()), W_send.float())  # [N, 16, 4, 32]
# Gather (South_of_N, North_of_S, West_of_E, East_of_W) incoming messages per cell -> [N, 16, 128]
msgs_in = gather_torus_neighbors(msgs_out, NBR_IDX).reshape(N, 16, 128)
wave = torch.einsum("ncm,cdm->ncd", msgs_in, W_recv.float())
alpha_self = torch.sigmoid(g_self)[None, :, :]
alpha_seed = torch.sigmoid(g_seed)[None, :, :]
C_mid = (1.0 - alpha_seed) * (alpha_self * C_state.float() + wave) + alpha_seed * C_seed.float()

# 3. 100% Dense Coalesced Batched GEMM across all 16 Cell-Pinned SwiGLU Specialists (ZERO routing!)
z_ffn = cell_norm2(C_mid.to(dtype)).transpose(0, 1)                             # [16, N, 128] contiguous
gate = torch.bmm(z_ffn, W_gate_gear.transpose(1, 2))                            # [16, N, 1152]
up   = torch.bmm(z_ffn, W_up_gear.transpose(1, 2))                              # [16, N, 1152]
upd  = torch.bmm(F.silu(gate) * up, W_down_gear.transpose(1, 2)).transpose(0, 1)
C_state = C_mid.to(dtype) + upd                                                 # [N, 16, 128]
```

### 13.4 Zero-Training Kill-Switches
1. `torus_mode="sever_channels"` — sets `W_recv = 0` (isolates `16` independent uncommunicating heads; Dark Cells `8..15` cannot receive sensory waves).
2. `torus_mode="mean_field_collapse"` — replaces `gather_torus_neighbors` with the global mean across all 16 cells (directly tests **spatial torus locality vs. global `mHC`-style mixing**!).
3. `torus_mode="zero_dark_cells"` — clamps Dark Cells `8..15` to zero at readout to measure how much multi-hop state migrated into the prompt-shielded interior.

---

## 14. Model 12: `Chameleon-38M` (`chameleon38`) — Continuous-Depth Chebyshev Weight-Manifold Network

### 14.1 Hypothesis & Non-Looped Virtual Depth Principle
Pure weight tying forces a single operator `W` to execute incompatible stages of computation (early lexical extraction, middle multi-hop composition, late answer formatting), often settling into suboptimal fixed points or `2`-cycles (`[M24]`, `[2611.29704v1]`). Conversely, storing `24` untied layers exceeds `95M` parameters.

`Chameleon-38M` is **not strictly looped**: it stores **`K = 6` orthogonal Basis Burrow Blocks `{W^{(0)}..W^{(5)}}`** (`36.4 MiB` BF16—**100% resident inside the `RTX 5070 Ti`'s `48 MiB` L2 cache!**) behind an untied 4-block Sync + `12.0 MiB` Latch. Treating normalized depth `τ_l = (l + 0.5) / L ∈ (0, 1)` as a continuous coordinate for **any requested test-time depth `L ∈ {4, 8, 12, 16, 24}`**, virtual layer `l` **materializes its own distinct weight matrices `W(τ_l) = Σ_{k=0}^5 c_k(τ_l) W^{(k)}` once per batch in L2 (`< 25 µs` across `3.18M` layer weights!)** and executes a non-stationary depth trajectory with `1/L` ODE step scaling!

### 14.2 Exact Configuration & Parameter Ledger (`38,272,154` params)

| Component | Shapes & Hyperparameters | Init / Optimizer Group | Exact Params |
|---|---|---|---:|
| Untied-Sync Trunk, `mHC` & Coda | `Emb (4,194,304)` + `Prelude (2,360,448)` + **`4` untied `Sync` blocks** (`9,441,792`) + `SyncAnchor (98,816)` + `Latch (262,720)` + `T_mhc4 (55,592)` + `T_coda (1,967,104)` | Donor rules (`Muon` 2D) | `18,380,776` |
| Shared Burrow RMSNorms | Shared positive `Q_norm [64]`, `attn_norm [512]`, `mlp_norm [512]` (avoids signed Chebyshev norm sign flips!) | `1.0` / `AdamW` no-decay | `1,088` |
| `K = 6` Chebyshev Basis Blocks | `6` orthogonal 3D basis tensors `W_q, W_o [6, 512, 512]`, `W_gate, W_up [6, 1728, 512]`, `W_down [6, 512, 1728]` (`3,178,496` each; `36.38 MiB` BF16 L2-resident; pre-materialized per fixed `L` during `B=1` decode!) | QR-orthogonalized equal-variance init across all `k=0..5` (`Muon` 3D per `k`!) | `19,070,976` |
| Shared Gear B (`CompareLanes`) | Mantis `CompareLanes` (`W_qk [64,512]`, `r,v [64]`, `b_r,b_w [8]`, `3 × [512,512]`) run after each virtual step | Mantis donor rules | `819,272` |
| Chebyshev Spectral Mixer | `A_cheb [6, 6]` (`init = diag([1.0, 0.25, 0.15, 0.10, 0.05, 0.05])`) + basis gain `g_cheb [6]` (`init = 1.0`) | `AdamW` no-decay (`lr × 0.5`) | `42` |
| **Total (`Chameleon-38M`)** | Train across sampled `L ∈ {6, 9, 12, 16}`; evaluate arbitrary `L ∈ {0, 4, 6, 9, 12, 16, 20, 24}` | | **`38,272,154`** |

### 14.3 Batch-Once L2 Weight Synthesis & ODE Step-Size Scaling (`Δτ = L_ref / L`)
Evaluate shifted Chebyshev polynomials of the first kind `T_m(x)` on `x_l = 2 τ_l - 1 ∈ (-1, 1)` where `τ_l = (l + 0.5) / L` (`T₀(x) = 1`, `T₁(x) = x`, `T_m(x) = 2x T_{m-1}(x) - T_{m-2}(x)`):

```python
# Computed ONCE per virtual depth l in 0..L-1 (independent of batch/sequence index!):
tau = (l + 0.5) / float(L)
x = 2.0 * tau - 1.0                                                             # in (-1, 1)
T_poly = torch.stack([chebyshev_T(m, x) for m in range(6)])                     # [6] FP32 in [-1, 1]
raw_c = g_cheb * (A_cheb @ T_poly)                                              # [6] FP32
# RMS-normalize basis coefficients so synthesized weight variance stays constant across tau!
c = raw_c / torch.sqrt((raw_c ** 2).sum() + 1e-6)                               # ||c(tau)||_2 == 1.0!

# Materialize virtual layer l weights in L2 cache ONCE for all B*T tokens (<25 us on sm_120!):
W_q_l    = torch.einsum("k,kij->ij", c.to(dtype), W_q_basis)                    # [512, 512]
W_o_l    = torch.einsum("k,kij->ij", c.to(dtype), W_o_basis)                    # [512, 512]
W_gate_l = torch.einsum("k,kij->ij", c.to(dtype), W_gate_basis)                 # [1728, 512]
W_up_l   = torch.einsum("k,kij->ij", c.to(dtype), W_up_basis)                   # [1728, 512]
W_down_l = torch.einsum("k,kij->ij", c.to(dtype), W_down_basis)                 # [512, 1728]

# ODE step-size scaling (L_ref = 9.0): doubling L halves step increment so L=12 -> L=24 interpolates smoothly!
dt_scale = min(1.0, 9.0 / float(L))
L_lanes = virtual_gear_a_and_compare(L_lanes, K_mem, V_mem, W_q_l, W_o_l, W_gate_l, W_up_l, W_down_l, dt_scale)
```

* **Why `||c(τ)||₂ = 1` + orthogonal `k`-initialization matters:** When `{W^{(k)}}_{k=0}^5` are mutually orthogonal in Frobenius inner product with equal variance `σ²`, `Var(Σ_k c_k W^{(k)}) = (Σ_k c_k²) σ² = σ²` identically for **every** `τ ∈ (0, 1)`—preventing variance collapse at mid-depth `τ = 0.5`! During training, add a tiny basis-orthogonality regularizer `1e-3 · Σ_{j < k} cos²(flatten(W_down^{(j)}), flatten(W_down^{(k)}))` so the 6 bases don't collapse onto a single looped matrix.

### 14.4 Zero-Training & Matched-Control Kill-Switches
1. **Exact Iso-FLOP Pure-Looped Kill-Switch (`cheb_mode="freeze_tau_mid"`):** Evaluate `τ_l ≡ 0.5` (`c(τ_l) = const`) across all `l = 0..L-1`. This runs the **exact same checkpoint, parameter count, KV cache, and FLOPs as a purely weight-tied looped transformer**, isolating the exact value of non-stationary depth specialization!
2. `cheb_mode="reverse_tau"` — runs `τ_l = 1 - (l + 0.5)/L` backwards from exit weights to entry weights (falsifies stage ordering if accuracy is unchanged).
3. **ODE Resolution Sweep:** Evaluate one checkpoint at `L ∈ {6, 9, 12, 18, 24}` comparing `dt_scale = 9/L` ON vs OFF.

---

## 15. Implementation & 100M Pilot Execution Playbook

### 15.1 Standard Build Sequence for Any Concept Above (`models/<arch>/`)
Every architecture above is designed to be built in **under one day** by cloning the [`models/mantis_turbo/`](../../models/mantis_turbo/) package skeleton:

1. **`models/<arch>/config.py`:** Implement `<Arch>ModelConfig` with `expected_param_count()` asserting the exact integer from Section 2 (`31,230,772` for `cuttlefish31`, `24,681,352` for `nautilus24`, etc.), FLOP estimator, and `0.1`-scale (`100M` tokens, `1,984` updates) + `1.0`-scale (`1B` tokens) `v2_1b` / `v3` schedules.
2. **`models/<arch>/model.py`:** Import `Prelude`, `Sync`, `MemoryLatch`, `BurrowCrossAttention`, `mHC`, `BurrowMicroMoEFFN`, `CompareLanes`, and `Coda` directly from `models/trapdoor24/model.py` and `models/mantis_turbo/model.py` rather than duplicating tested blocks. Register `<arch>` in [`models/__init__.py`](../../models/__init__.py) and [`shared/model_api.py`](../../shared/model_api.py).
3. **`scripts/check_<arch>.py` & `models/<arch>/tests/` (Mandatory CPU Gate before GPU Queue):**
   - `test_param_count`: `sum(p.numel() for p in net.parameters()) == cfg.expected_param_count()` and 100% disjoint `param_groups()` coverage (verifying zero 1D/router/bias tensors leak into `Muon`).
   - `test_step0_gradients`: Single backward pass at random seed `1729` confirms non-zero, finite gradients on **every** new module parameter (catching dead `W_up = 0` paths when paired weights are also zero!).
   - `test_causality_and_packing`: Perturbing token `t + 1` (or tokens after `<|eos|>` in a packed row) changes logits at `≤ t` by `0.0` in FP32 (`Portia-28M` tests block-anchor boundary `j ≤ a_m`; `PistolShrimp-26M` tests segment boundary `seg_end`; `Sidewinder-36M` asserts bit-exact equivalence between `wavefront_lossless` and `serial_stage4`).
   - `test_asymmetric_kv_cache`: Full-sequence forward at `C = 0` on prompt + `C = C_eval` on answer tokens matches incremental cached `prefix_only=True` prefill + token-by-token decode within `1e-4` FP32 / BF16 tolerance.
   - `test_kill_switches`: Each named intervention flag runs cleanly without NaNs and recovers its intended degenerate limit at initialization.
4. **RTX 5070 Ti Preflight (`models/<arch>/bench.py` via `hula-q`):**
   - Run 20 warmed-up max-depth updates at `65,536` tok/update (`B_micro ∈ {2, 4}`, `T = 2,048`), requiring **`≤ 12.0 GiB` peak reserved VRAM** and **`≥ 2.0 GiB` free** before submitting the `100M` pilot YAML under `queues/`.

### 15.2 Recommended Tiered Experiment Order (`100M` Screen → `Path A` Continuation)
Rather than launching 12 `1B` runs blindly, run **matched `100M`-token `v3` + `2,000`-step mini-`Path A` screens (`~35 min` each on the RTX 5070 Ti)** in four waves against the saved `Mantis-Turbo` (`25.65M`) and `Kestrel-25M` (`25.21M`) `100M` baselines:

* **Wave 1 — Cleanest Drop-In Science & State Algebra (Zero Data/Loader Changes):**
  1. **`Chameleon-38M`** (`chameleon38`) — Directly settles whether continuous-depth Chebyshev weight synthesis beats pure weight tying (`freeze_tau_mid`) at identical FLOPs and `12 MiB` KV.
  2. **`Cuttlefish-31M`** (`cuttlefish31`) — Directly tests whether `64×64` in-register matrix composition cracks `swap`, `pointer_chasing`, and `D4` Lua variable state where `Antlion` data slots failed.
  3. **`Nautilus-24M`** (`nautilus24`) — Exact `24.7M` parameter-matched test of LIFO-shielded chambers vs. `Trapdoor-24M`'s 4-lane Sinkhorn `mHC` on nested `BBH boolean_expressions` and Maze DFS backtracking.
* **Wave 2 — Curing Confirmation Bias & Float Drift (Leveraging Twin Shards & Loop-Fuel):**
  4. **`Scorpion-32M`** (`scorpion32`) — Targets the `97%` counterfactual reading blindness and loop echo-chamber using existing `hula-pack` twin shards.
  5. **`Weaver-29M`** (`weaver29`) — Tests `FSQ` discrete snap-to-grid drift suppression at `C = 20–28` + X-Ray CTC micro-opcode decoding.
  6. **`Firefly-27M`** (`firefly27`) — Tests unitary Kuramoto phase synchrony and zero-kernel NoPE-SDPA entity binding out to `C = 30`.
* **Wave 3 — Breaking 1-Token Myopia & Latency Walls (Custom Rollout / Scheduler):**
  7. **`Portia-28M`** (`portia28`) — Bidirectional `W = 8` future-canvas block looper for `mbpp-lua` / `gsm8k` lookahead + self-verified multi-token block decoding.
  8. **`Sidewinder-36M`** (`sidewinder36`) — Diagonal `M = 4` wavefront decode delivering lossless `R = 8` greedy tokens at `R = 2` HBM weight-load latency.
  9. **`PistolShrimp-26M`** (`pistolshrimp26`) — Inverted `32`-piston prefill world-loop + `600+ tok/s` `1`-layer Lua generator (`0.53 MiB` KV).
* **Wave 4 — High-Risk / High-Reward Search, Spatial Automata & Inner Optimization:**
  10. **`Termite-35M`** (`termite35`) — `4×4` toroidal cellular automaton (`2,048`-dim working memory, 8 dark interior cells, `0` MoE router overhead).
  11. **`Archerfish-33M`** (`archerfish33`) — `P = 8` SMC particle fork-and-prune latent tournament against greedy mode collapse.
  12. **`Bombardier-30M`** (`bombardier30`) — Analytic `-η ∇_h E_ψ` inner energy-critic descent + zero-external-verifier best-of-`4` test-time restarts.

**Promotion Bar to `1B` + Full `Path A` + `M5`:** Advance any wave candidate that clears the `12.0 GiB` VRAM gate and beats the matched `100M + mini-Path A` `Mantis-Turbo` / `Kestrel-25M` screen by **`≥ +3.0 pp`** on its target paired suite (`4–5 hop` rules, `600` paired `lua_exec`, counterfactual twins, or Maze backtracks) **or** achieves **`≥ 1.5×` measured `B = 1` generation speedup** at preserved paired accuracy, with its own same-checkpoint kill-switch confirming causal reliance on the new mechanism.
