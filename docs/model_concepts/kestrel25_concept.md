# Kestrel-25M

**Run four micro-specialists once per token. Let each reasoning step remix them in the gate basis via FiLM modulation.**

Kestrel-25M is a **25,210,552-parameter** (`48.09 MiB` BF16) revision of [Kestrel-38M](kestrel38_concept.md) and a parameter-matched (`+1.52%`) successor to [Trapdoor-24M](trapdoor24_concept.md) (`24,833,704` params, `47.37 MiB`) for Hula's 16 GB RTX 5070 Ti. It targets faster training and lower decode latency at 8–24 Burrow steps—turning that speed into higher iso-wall-clock and iso-latency reasoning quality rather than trading quality away for `+52%` extra parameters.

The [CPU reference](../../scripts/check_kestrel25.py) verifies the parameter count, invariance properties, optimizer-group hygiene, gradient flow, and simulated NVFP4 arithmetic. Training quality and RTX 5070 Ti wall-clock speed remain open until the Step 0 profile and Step 1 pilot run.

## Summary of changes from Kestrel-38M

| Area | Kestrel-38M (v1) | Kestrel-25M (v2) | Why |
|---|---|---|---|
| Specialist pool | `32 × 512`, `top-2` (`25.17M`, `48 MiB`) | **`32 × 256`, `top-4`** (`12.58M`, `24 MiB`) | Same `1.59M` setup cost, **4-vector simplex** (`35,960` combos vs `496`), **2× larger** `grouped_mm` buckets (`1,024` rows/expert), L2-resident (`48.1 MiB` total), and parameter-matched to Trapdoor-24M. `E=64` (`37.81M`) remains a one-flag scale-up. |
| Mixing basis | `dot(z[g], Δc[g]) / 8` (residual basis) | **`dot(RMS_group(gate[g]), c_k[g]) / 8`** (gate basis) | Eliminates coordinate-basis conflict between pre-projection `z` and post-$W_{\text{gate}}$ hidden neurons; fused kernel no longer reads `z`. |
| Modulation | Double-`tanh` additive gate shift (`≤ ±1`) | **Unbounded FiLM** (1D `gain_shift` + multiplicative `1 + gain_scale · mix`) | Lets specialists suppress, amplify, or invert hidden channels as a continuous sub-network mask instead of a tiny bounded bias. |
| Router prior | Raw `s[i] - s[j]` | **`2 · tanh((s_sel − mean(s_sel)) / 2)`** | Shift-invariant and bounded in `(-2, 2)`, preventing growing router logits from saturating softmax and collapsing dynamic mixing. |
| Optimizer hygiene | Fused `gu`/`expert_gu`, 2D `gain (8, 1)` | Separate `w_gate`/`w_up`, **1D gains `(8,)`** | Matches Trapdoor's Muon orthogonalization and prevents `gain` from receiving weight decay or Newton-Schulz orthogonalization. |
| Precision scope | Inline FP8 + CUTLASS 79a NVFP4 plan | Split into [blackwell_fp8_nvfp4_plan.md](../../plans/blackwell_fp8_nvfp4_plan.md) | Gates low-precision kernel work behind a Step 0 GPU profile and a passing BF16 architecture pilot. |

## Moving sparse dispatch before the loop

Trapdoor re-routes every token after every memory read. On a packed training microbatch, [BurrowMicroMoEFFN](../../models/trapdoor24/model.py) repeats `argsort`, `bincount`, `index_select`, two `F.grouped_mm` launches, and `index_add` on every Burrow iteration, and saves all intermediate permutation/activation buffers across full BPTT. At batch-one decode it re-runs the router and gathers different expert weights on every step.

Kestrel moves all sparse routing outside the loop. Once per active position (`R > 0`), four of 32 width-256 specialists read `RMS(h_sync)` and emit four 512-dim basis vectors `c_0..c_3`. Inside the loop, the Burrow FFN is a single L2-resident dense SwiGLU (`1.50 MiB` BF16). After each prompt read and `W_gu z` projection, each 64-channel group of `gate` computes a 4-way softmax over `c_0..c_3` and applies FiLM (shift + multiplicative mask) before `W_down`.

```text
Every token      Prelude → Sync × 4 → h_sync → causal K,V latch

Once if R > 0    h_sync → top-4 of 32 micro-specialists (width 256) → 4 basis vectors c[4, 8, 64] + s_prior[4]
                 h_sync → initialize four mHC lanes

Repeat R times   1. Read the latched K,V with the current lanes (unchanged Trapdoor attention + mHC scatter)
                 2. Dense W_gu z → gate, up (512 → 1,024)
                 3. Single-warp fused post-GEMM: gate-basis 4-way softmax → FiLM shift & scale → SiLU ⊙ up
                 4. Dense W_down → original 4-lane mHC writeback

For predictions  Final lanes → token-wise Coda → logits
```

| Component | Specification |
|---|---|
| Front end | Tied 8,192 × 512 embedding, 2,048 context, Prelude and shared Sync SwiGLU width 1,024, Sync anchor width 64 |
| Attention | 8 query / 4 KV heads × 64, 50% Partial RoPE, QK-RMSNorm, intra-document causal mask |
| Private conditioning | 32 bias-free SwiGLU specialists (`512 → 256 → 512`), `top-4` selected once when `R > 0`, no separate shared expert (`E = 64` preset = `37.81M` params) |
| Recurrent FFN | Original 4-lane mHC + prompt cross-attention every step, one shared dense SwiGLU (`512 → 512 → 512`, note: narrower than Trapdoor's `3 × 256 = 768` active width), 1D `gain_shift (8,)` and `gain_scale (8,)` |
| Exit | Original per-lane readout, token-wise Coda width 1,280, tied output head |
| Depth | `R_sync = 4`. Burrow disabled on cached prompt prefix (`R = 0`, also skipping Coda and logits during prefill); `R_burrow = 12` default on trigger and generated tokens (`16–24` stretch) |

**State and memory accounting.** The basis vectors are strictly token-private and read-only; all evolving state stays in the four mHC lanes, preserving bit-for-bit asymmetric prefill (`R = 0`) and packed-document isolation.
- **Persistent KV cache** (`B = 1`, `T = 2,048`, BF16, 6 banks): **`12.0 MiB`**, independent of `R_burrow`.
- **Transient specialist basis** (`c[4, 512]` BF16 + `s_prior[4]` FP32): **`4.0 KiB` per active position** (`32 MiB` at `4 × 2,048` training tokens; `4 KiB` at `B = 1` decode). Discarded when the position finishes.
- **Static weights & optimizer VRAM:** `+0.38M` params vs Trapdoor-24M (`+~6 MiB` AdamW state, vs `+207 MiB` in Kestrel-38M). Total weights (`48.09 MiB` BF16; `25.5 MiB` for specialists + dense Burrow FFN) match Trapdoor's L2 footprint.
- **Training activation VRAM:** One-time `top-4 × 256` specialist backward activations add `~48–64 MiB` at `4 × 2,048`, while removing `R − 1` steps of MoE token-permutation (`index_select`) and `grouped_mm` saved buffers should reduce net full-BPTT activation VRAM below Trapdoor's `10.36 GiB` peak (to be verified in Step 4).

## The new block

**Once per position (`prepare`, outside any Burrow gradient checkpoint).** Use parameter-free FP32 RMS normalization. Apply `balance_bias` only to `top-4` selection, never to the carried scores. Center and softly bound the selected router logits so constant shifts have zero effect and growing router norms cannot saturate the per-step softmax.

```text
h          = RMS(h_sync)                                      # [N, 512]
s_raw      = W_router h                                       # 512 → 32, FP32
idx        = top4(s_raw + balance_bias)                       # [N, 4]
s_sel      = s_raw.gather(-1, idx)                            # [N, 4]
s_prior    = 2.0 * tanh((s_sel - mean(s_sel, -1)) / 2.0)      # ∈ (-2, +2), shift-invariant
raw_k      = E_{idx[k]}(h)                                    # 4 × bias-free SwiGLU (512 → 256 → 512)
c          = tanh(RMS(raw_k)).reshape(N, 4, 8, 64)            # [N, 4, 8, 64]
```

**On each Burrow iteration.** Keep Trapdoor's cross-attention and `mHC` scatter/writeback verbatim. Let `z` be `mlp_norm(u_m)`.

```text
gate, up   = split(F.linear(z, concat(W_gate, W_up)))         # 512 → 1,024 dense GEMM
g_hat      = RMS_group(gate.reshape(N, 8, 64))                # per-64-channel RMSNorm in gate basis
logits     = s_prior[:, :, None] + einsum("ngd,nkgd->nkg", g_hat, c) / 8.0   # [N, 4, 8], FP32
p          = softmax(logits, dim=1)                           # [N, 4, 8], FP32
mix        = einsum("nkg,nkgd->ngd", p, c)                    # [N, 8, 64]
gate_mod   = gate + (gain_shift[:, None] * mix).flatten(1)    # 1D gain_shift (8,), init 0.1
scale_mod  = 1.0  + (gain_scale[:, None] * mix).flatten(1)    # 1D gain_scale (8,), init 0.1
update     = W_down(SiLU(gate_mod) ⊙ (up ⊙ scale_mod))        # 512 → 512 dense GEMM
lanes      = original_mHC_writeback(lanes_mid, update, h_sync, controller)
```

**Implementation details:**
- **Initialization & `param_groups()`:** Initialize `W_router`, `expert_w_gate`, `expert_w_up`, `expert_w_down`, `W_gate`, and `W_up` with `std = 0.02`; initialize `W_down` with Trapdoor's `residual_init_std = 0.02 / sqrt(44)`. Initialize 1D `gain_shift` and `gain_scale` to `0.1` so all four specialists and `W_router` receive clean gradients at step 0 while starting near an identity FiLM transform. Keep `gain_shift`, `gain_scale` strictly 1D (`ndim == 1`) so they receive zero weight decay and are excluded from Muon; exclude `W_router` from Muon; store `w_gate`/`w_up` and `expert_w_gate`/`expert_w_up` as separate tensors so Muon orthogonalizes gate and up projections identically to Trapdoor (concatenating into `[2·d_ff, 512]` / `[32, 512, 512]` for the GEMM / `grouped_mm`).
- **Load-balance tracking & checkpointing:** Because `prepare()` executes once *before* the Burrow loop, `grad_checkpoint_burrow=True` does not recompute specialists or double-count load statistics. Update `balance_bias` once per active token (excluding `w == 0` / masked `<|eos|>` transitions in bin-packed batches). On `R_burrow = 0` warmup steps, skip `prepare()` and the loop entirely (no grad on specialist/Burrow params; `zero_grad(set_to_none=True)` keeps AdamW/Muon updates untouched).
- **Single-warp fused post-GEMM kernel:** Every `(token, group)` slice has 64 channels and is completely independent. One warp (32 threads, 2 elements/thread) can compute `RMS_group(gate)`, the four dot products via warp shuffles, the 4-way softmax, `mix`, FiLM shift/scale, and `SiLU(gate_mod) * up * scale_mod` entirely in registers between `W_gu` and `W_down`, with zero reads of `z`. The control signal still enters *after* `W_gu`, preserving compatibility with quantized `W_gu` projections.

**Main architectural risk: early commitment.** Even with a 4-vector simplex (`top-4`) and FiLM masking, a token chooses its four specialists from `h_sync` before the first prompt read. Local evidence from [runs/trapdoor24/trapdoor24_1B/metrics.jsonl](../../runs/trapdoor24/trapdoor24_1B/metrics.jsonl) shows both a ~26% median per-step switch rate at `R = 12` *and* a `val_frozen_b1_delta` kill-switch penalty that grew monotonically to **`+0.1756 nats`** at 1B tokens (`2.0619 → 2.2375`, 2.2× larger than Trapdoor's `0.0802 nat` gain from `R = 4 → 12`). Freezing a model trained with dynamic routing is harsher than training static selection from scratch, so Kestrel may adapt cleanly—especially with 4 basis vectors instead of 2—but if deep reasoning items (`PrOntoQA` 4–5h, `Lua` D4) still regress relative to Trapdoor, test two targeted mitigations: (a) a single mid-loop specialist refresh at `step = R // 2`, or (b) widening the recurrent SwiGLU to `640` (`26.46M` params, `BE = 7.5` steps) if active FFN width (`512` vs `768`) is the bottleneck.

## Compute budget

| Component | Unique parameters | Active per token |
|---|---:|---|
| Trapdoor with `BurrowMicroMoEFFN` removed | 11,824,808 | Unchanged attention, mHC, embeddings, Prelude, Sync × 4, Latch, Coda |
| Router (`512 → 32`) | 16,384 | Once when `R > 0` |
| 32 specialists (`512 → 256 → 512` each) | 12,582,912 | `1,572,864` once when `R > 0` (`top-4`) |
| Recurrent dense SwiGLU (`512`) + 16 FiLM gains | 786,448 | `786,448` each iteration |
| **Total (Kestrel-25M)** | **25,210,552** | **`1,589,248` setup + `1,363,316` per Burrow iteration** |
| *Optional scale-up (`E = 64` specialists)* | *37,809,848* | *`1,605,632` setup + `1,363,316` per Burrow iteration* |

Using [Trapdoor's FLOP estimator](../../models/trapdoor24/config.py) (`old_step = 1,789,284` active params/step; dense-equivalent convention at `T = 2,048`, omitting routing overhead, elementwise ops, and casts), Kestrel-25M breaks even at **4 iterations** and matches Kestrel-38M's FLOP reduction at two-thirds the model size:

| Burrow depth `R` | Burrow active reduction | Whole-model MFLOP reduction | Trapdoor MFLOP/tok | Kestrel-25M MFLOP/tok |
|---:|---:|---:|---:|---:|
| 1 | −65.01% | −4.36% | 160.223 | 167.203 |
| 4 | +1.60% | +0.33% | 211.305 | 210.617 |
| 8 | +12.70% | +3.90% | 279.414 | 268.503 |
| **12** | **+16.40%** | **+6.08%** | **347.522** | **326.388** |
| 16 | +18.26% | +7.54% | 415.631 | 384.273 |
| 24 | +20.11% | +9.39% | 551.848 | 500.044 |

Run the [CPU reference](../../scripts/check_kestrel25.py) from the repo root with `uv run --no-sync python -m scripts.check_kestrel25`. It verifies the retained Trapdoor parameter count, 4-expert permutation invariance, router shift invariance and boundedness under `10⁴×` logits, cross-token isolation, zero-gain kill-switch equivalence, 1D gain hygiene, multi-step BPTT gradients, and simulated per-depth 1D NVFP4 rounding.

## Precision backend (deferred to separate workstream)

Low-precision FP8 training and Blackwell SM120 NVFP4 inference are decoupled into [plans/blackwell_fp8_nvfp4_plan.md](../../plans/blackwell_fp8_nvfp4_plan.md) because they apply equally to all Hula architectures with dense FFNs (`Prelude`, `Sync`, `Coda`, and Kestrel's Burrow FFN). **Do not start FP8 or CUTLASS 79a NVFP4 integration until BF16 Kestrel-25M clears Steps 0–2 below.**

## Pilot and decision criteria

0. **Profile Trapdoor on the 5070 Ti first (30-minute go/no-go gate).** Before implementing training/kernels, profile compiled Trapdoor-24M (`torch.profiler`) at `B_micro = 4, T = 2,048, R = 12` to measure the exact wall-time share of MoE dispatch (`argsort` / `grouped_mm` / `index_add`) vs FlexAttention, mHC, and Sync. Also profile `B = 1` decode (`R = 12`, currently `7.79 ms/tok` eager in [trapdoor24_slot_ablation_results.md](../results/trapdoor24_slot_ablation_results.md)) **with CUDA Graphs** and prefix Coda/LM-head skipping enabled. If MoE dispatch is `<12%` of compiled training time *and* `<12%` of CUDA-graphed `B = 1` decode, Kestrel's BF16 speedup ceiling is too small—revisit before training.
1. **Isolate architecture (BF16, parameter-matched).** Train Trapdoor-24M (`24.83M`) and Kestrel-25M (`25.21M`) from scratch for `100M` tokens in BF16 using the identical `0.1`-scale WSD schedule, tokenizer, bin-packed data order, sampled depths, and optimizer (`AdamW` baseline first; verify `MuonAdamW` parity if Muon is used). Apply the same 5-family Loop-Fuel continuation to both.
2. **Test the mechanism (causal interventions).** On the trained Kestrel-25M checkpoint, evaluate four inference interventions on held-out text and Loop-Fuel by depth:
   - `gain_shift = gain_scale = 0` (**zero-conditioning kill-switch** — proves the 12.6M specialists earn their keep);
   - freeze `p` at step 1 (`freeze_p`);
   - force uniform `p = 0.25` (`uniform_p`);
   - log expert load entropy, `|gain_shift|`, `|gain_scale|`, `mean(|s_prior|)` vs `mean(|dot/8|)`, and mean per-step `p` drift.
   If zero-conditioning loses little, run an **active-FLOP-matched** dense control (`width = 768`, 0 specialists) to check whether Kestrel's gain is merely dense FFN optimization. If `R ≥ 12` items regress while `R ≤ 4` match, test a single mid-loop refresh at `R // 2`.
3. **Time complete workloads on the 5070 Ti (apples-to-apples).** Run [Trapdoor's memory gate](../../models/trapdoor24/bench.py) at `R = 16` (`65,536` tok/update, `B_micro ∈ {2, 4}`, `≤12.0 GiB` peak reserved, `≥2.0 GiB` free), report real `tok/s` at `R = 12` and `16`, and time `T = 512` and `2,048` prefill (both models skipping prefix Burrow, Coda, and logits) plus **CUDA-graphed** `p50`/`p95` decode latency at `B = 1` and `B = 32`.
4. **Choose by matched-quality AND iso-wall-clock gains.** Because Kestrel-25M is parameter-matched to Trapdoor-24M:
   - **Speed bar:** `≥15%` higher training `tok/s` **or** `≥15%` lower CUDA-graphed `B = 1` decode latency at `R = 12` vs optimized Trapdoor-24M.
   - **Quality bar (iso-tokens at `R = 12`):** Within `0.015 nats/tok` on held-out text and within `1.5 pp` on mean paired Loop-Fuel accuracy (inspecting `pointer_chasing`, `lua_exec` D4, and `PrOntoQA` 4–5h separately—no silent depth cliff!).
   - **Iso-compute / iso-latency upside:** Also compare Kestrel trained for the **same wall-clock time** and evaluated at **matched decode latency** (e.g., Kestrel `R = 16` vs Trapdoor `R = 12`), where Kestrel should match or beat Trapdoor outright. Repeat close calls across seeds with paired bootstrap intervals. Leave sealed splits untouched.
5. **Only if Steps 1–4 pass:** Execute [blackwell_fp8_nvfp4_plan.md](../../plans/blackwell_fp8_nvfp4_plan.md) (FP8 training with per-depth activation/grad scales; NVFP4 prefill and `M ≥ 128` batched decode) and evaluate the `E = 64` (`37.81M`) scale-up for multi-billion-token runs.
