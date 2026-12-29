# Trapdoor-24M Successor Concepts (Scaled Loop-Fuel Era)

**Context:** On `math_lua_v1` pilot (`596` items, `--lua wasm`), a 22-minute 5-family Loop-Fuel pilot (`trapdoor24_1B_loop_fuel_pilot5`) pushed **TrapdoorSpider-24M** (`24.83M`, `R_sync=4`, `R_burrow=12`, `32`-expert Burrow MoE, `4`-lane `mHC`) to **#1 in Project Hula** (`7.56%` overall, **`65%` strict / `69%` ranked** zero-shot BBH `boolean_expressions`, first strict `gsm8k` pass, `5/96` diagnostics), while `v9_ep1` hit `92.0%` unseen-syntax `PrOntoQA` / `55.0%` `lua_exec` and `rloo_lua_sft_40st` reached `54%` valid Lua (`64%` EOS).

**Why we need a successor once Loop-Fuel scales up:** With `5B` DCLM-Edu (`edu_int_score > 3`) and a scaled `hula_loop_fuel_v1` corpus (`100k–500k` pairs across all 6 families + `lua_plan_to_code`), four structural bottlenecks in `trapdoor24` now cap further progress:

1. **Read-only memory & cramped registers:** The Burrow reads static `(K_mem, V_mem)` into `4` moderately correlated lanes (`offdiag_cos ≈ 0.77`) — leaving no addressable mutable symbol table for swaps/pointers (`0%` `tracking_shuffled`/`swap1`/`swap3`, `15.4%` `pointer_chasing`, `16.7%` `D4` `lua_exec`).
2. **Per-token amnesia across multi-token outputs:** Token-wise Coda discards the entire 4-lane Burrow state after each token, forcing token `t+1` of a Lua function (`0/100` `mbpp-lua`, `43` assertion misses after RLOO) to rebuild its plan from scratch.
3. **Homogeneous looping & depth cliff:** Repeating one identical core 12–28× blurs *memory fetch* with *ALU reduction* (`PrOntoQA` `4h 39.4% → 5h 7.3%`) and burns identical compute on easy and hard tokens.
4. **Capacity ceiling at `24.8M`:** `1.79M` active params/burrow step and `8k` vocab are now under-sized for a `5B+` high-edu + scaled Loop-Fuel budget on an RTX 5070 Ti (`16 GB` VRAM).

Below are **three distinct Trapdoor-24M successor architectures** (`36M–48M` params, all BF16 + Blackwell `grouped_mm`, single-GPU trainable in 1–2 nights), each targeting a different bottleneck.

---

## Concept 1: `Antlion-42M` — *Trapdoor + Writable Associative Scratchpad ("Mutable Pit")*

**Thesis:** Multi-variable state tracking (`swap`, `pointer_chasing`, `lua_exec` `table_ptr`, multi-step math) fails because Trapdoor's Burrow can *read* prompt memory but has nowhere to *write* intermediate variable bindings (`x=7, red→box2`) without overwriting its own 4 lanes.

### Architectural Delta over Trapdoor-24M
- **Backbone:** `d = 640`, `10Q / 5KV` (`d_head = 64`, 50% Partial RoPE), `R_sync = 4`, `48` Burrow micro-experts (`f_e = 256`, `top-2` + `1` shared), `4`-lane `mHC`, **~42M total params** (`~2.9M` active/burrow step).
- **Private Writable Burrow Slots (`S = 8` KV slots per token):** After the Memory Latch closes, each token initializes `8` private scratchpad slots `(K_slot, V_slot) ∈ R^{8 × d_kv}` via learned projections of `h_sync`.
  - **Fetch:** Burrow cross-attends causally over `concat(K_mem[0..t], K_slot)` and `concat(V_mem[0..t], V_slot)` — attending to prompt facts and its own intermediate bindings in one SDPA call!
  - **Delta-Rule Writeback:** After the 48-expert MoE executes, a lightweight write head produces `(k_w, v_w, β_w)` and updates the private slots via gated soft-addressed delta write: `a = softmax(K_slot @ k_w)`, `V_slot ← V_slot + β_w · a · (v_w - a^T V_slot)`.
- **Preserved Superpowers:** Because `(K_slot, V_slot)` is strictly private to token `t`, **asymmetric inference (`R_burrow = 0` on prompt tokens) and $O(1)$ prompt KV cache stay bit-for-bit exact.**

```text
  h_sync ─► Latch (K_mem, V_mem) [read-only]  +  Init 8 Private Slots (K_slot, V_slot) [mutable]
                   │                                                ▲  │
                   └──────────► Burrow Fetch SDPA(Q_b, [Mem; Slot]) │  │ Delta-Rule Writeback
                                       │                            │  ▼
                                48-Expert MoE + 4-Lane mHC ─────────┘──► Token-wise Coda -> Answer
```

- **Target wins:** `pointer_chasing`, `tracking_shuffled`, `swap1`/`swap3`, `lua_exec` `D4` / `table_ptr`, and `sum5` / `gsm8k`.
- **Main risk:** Delta-rule writeback needs clean gradient flow (solved via `β_w ∈ (0, 1)` sigmoid gate + slot RMSNorm + full BPTT).

> **Empirical Update (25 Dec 2026 — DO NOT SCALE):** A controlled 4-arm ablation from `trapdoor24_1B/ckpt_final_ema.pt` (`none`, `readonly`, `writable`, parameter-matched `mlp_ctrl`) on matched live-state counterfactual twins (`L ∈ {1,2,4,8}`, `U ∈ {2,4,6}`, unseen templates/names, 2 training regimes × 2 seeds; full report in [trapdoor24_slot_ablation_results.md](../results/trapdoor24_slot_ablation_results.md)) **falsified the writable-slot advantage**: `writable` failed to beat `none`/`readonly`/`mlp_ctrl` (`writable − none` both-ok `-0.62 pp [-1.88, +0.62]` on `seed=1729`, `0.00 pp [-1.25, +1.25]` on `seed=2026`), showed no growing gain with `L`, and **resetting `V_slot ← V_slot_0` before every read removed `0.00 pp [0.00, 0.00]`** across both seeds while costing `+18.6%` VRAM, `-16.1%` train tok/s, and `+48.3%` decode latency (`11.55` vs `7.79 ms/tok`). Do **not** scale `Antlion` slots or combine them with `Mantis`; revisit only if scaled trace-to-zero-CoT Loop-Fuel training later proves a state-capacity ceiling.

---

## Concept 2: `Badger-48M` — *Persistent Latent-Carry Burrow ("Connected Tunnel")*

**Thesis:** Zero-CoT single-token answers already work on Trapdoor-24M (`65%` BBH bool, `92%` PrOntoQA), but **multi-token synthesis (`mbpp-lua`, `lua_plan_to_code`, multi-step `gsm8k`) stalls at `0/100`** because each emitted token discards its Burrow state instead of passing the active plan forward.

### Architectural Delta over Trapdoor-24M
- **Backbone:** `d = 640`, `10Q / 5KV`, `R_sync = 4` (wider dense Sync `d_ff = 1,536` for code fluency), `48` Burrow micro-experts (`top-2`), `4`-lane `mHC`, **~48M total params**.
- **Gated Causal Latent-Carry ("Burrow Tunnel"):**
  - At the end of Burrow on token `t`, collapse the 4 lanes into a compact carry vector `c_t = W_c(h_burrow[t]) ∈ R^{128}` (`20%` of `d`) and update a **fast linear recurrent carry state** `S_t = diag(α_t) S_{t-1} + k_t c_t^T` (Gated DeltaNet / GLA style, parallelizable in chunks during training, $O(1)$ memory at decode!).
  - When token `t+1` opens its Burrow, its initial registers receive `L_0[t+1, k] = h_sync[t+1] + p_lane[k] + g_carry[k] · Read(S_t, q_{t+1})` — inheriting the previous token's **latent plan, loop invariant, and remaining steps** without emitting a single extra CoT token!
  - **Prompt-zero Tunnel Gate:** During prompt tokens (`R_burrow = 0`), `c_t = 0` so prefill stays 100% dense and fast; the tunnel activates automatically once answer generation (or an answer/trace span) begins.
- **Target wins:** `mbpp-lua` (`pass@1` > 0%!), `lua_plan_to_code` iCoT, `instructions_v1` Lua `implement`/`fix`, and multi-step `gsm8k`.
- **Main risk:** Training must randomly mask `c_t` on 50% of prompt positions (or apply answer-span-only carry) so asymmetric prompt prefill (`R_burrow = 0`) remains numerically matched at inference.

---

## Concept 3: `Mantis-36M` — *Two-Gear Heterogeneous Burrow + Depth-Supervised Halting*

**First pilot candidate.** [Mantis-Turbo](mantis_turbo_concept.md) isolates the two-gear design at 25.65M parameters. It keeps four lanes and dynamic routing, adds one local comparison after each fetch and trains exits at 6, 9 and 12 cycles before introducing learned halting. The linked CPU reference checks the design and estimates its compute.

**Thesis:** Repeating one monolithic block `12–28×` causes `4h → 5h` depth collapse, lane correlation (`0.77`), and slow inference (`237–553s` per 596-item pilot). Separating **memory retrieval** from **register computation** and supervising **adaptive halting** directly from Loop-Fuel's known step counts fixes both depth extrapolation and speed.

### Architectural Delta over Trapdoor-24M
- **Backbone:** `d = 512`, `8Q / 4KV`, `R_sync = 4`, **`6`-lane `mHC`** with lightweight **orthogonality regularizer** (`λ_ortho · ||offdiag(cos(L))||^2`, pushing lane cosine from `0.77 → < 0.35`), **~36M total params**.
- **Two-Gear Alternating Macro-Cycle (`Gear A → Gear B` × `C = 2..8` cycles, stretching to `14`):**
  - **Gear A (Fetch & Bind):** Cross-attends to latched `(K_mem, V_mem)` + `16` Fetch/Bind micro-experts (`top-2`).
  - **Gear B (Reduce & Verify):** **Zero prompt KV attention** — instead runs tiny **6-lane cross-register self-attention** (`6 × 6` attention matrix across the token's own 6 lanes!) + `24` ALU/Logic micro-experts (`top-2`). Cuts prompt-attention FLOPs in **half** while giving registers direct pairwise compare/swap/branch ops!
- **Loop-Fuel Depth-Supervised Halt Head:** A `513`-param halt logit `p_halt(c)` after each `A → B` cycle. On prose/code tokens, train with standard ponder-cost prior (exiting in `1–2` cycles = `2–4×` faster decode); on scaled Loop-Fuel items, supervise the target cycle distribution directly from the item's ground-truth reasoning depth (`d_steps`), eliminating halting collapse and sharpening `5h–8h` OOD stretch!
- **Target wins:** `PrOntoQA` `4–5h+` OOD extrapolation, `boolean_expressions`, `syllogism`, `swap1`/`swap3` (via `6 × 6` register cross-attention!), and `2–3×` faster inference.
- **Main risk:** Two gears double the weight footprint of the Burrow core (`~32 MiB` BF16 — still L2-friendly on RTX 5070 Ti).

---

## Side-by-Side Comparison & Recommended Experiment Order

| Dimension | `Trapdoor-24M` *(Baseline)* | **1. `Antlion-42M`** *(Writable Pit)* | **2. `Badger-48M`** *(Connected Tunnel)* | **3. `Mantis-36M`** *(Two-Gear Strike)* |
|---|---:|---:|---:|---:|
| **Params (Active/Burrow)** | `24.8M` (`1.8M`) | `~42M` (`~2.9M`) | `~48M` (`~3.1M`) | `~36M` (`~2.1M` / gear) |
| **Core Mechanism** | Read-only latch + 4-lane `mHC` | **+ `8` Private Writable KV Slots** | **+ Causal Latent-Carry Tunnel** | **`A/B` Two-Gear + `6×6` Reg-Attn + Halt** |
| **Asymmetric Prefill (`Rb=0`)** | Bit-for-bit exact | **Bit-for-bit exact** | Exact on prompt (tunnel on answer) | **Bit-for-bit exact** |
| **Primary Bottleneck Solved** | — | State tracking / pointer / swaps | Multi-token Lua & math planning | OOD depth cliff + lane collapse + speed |
| **Best `math_lua_v1` Upside** | `7.56%` pilot | `tracking`, `swap`, `sum5`, `lua_exec` | **`mbpp-lua` `pass@1`**, `gsm8k` | `BBH` all 3 tasks, `4–8h` OOD, speed |
| **Implementation Risk** | Proven | Low–Medium (slot delta-rule) | Medium (chunked carry / mask parity) | **Low** (cleanest drop-in to `trapdoor24`) |
| **Est. 2B-tok Train (5070 Ti)** | `~11h` (1B) | `~22h` | `~25h` | `~16h` (half prompt-attn FLOPs) |

### Recommended Roadmap (Updated Post-Slot-Ablation)
1. **Scale `hula_loop_fuel_v1` trace-to-zero-CoT curriculum first:** Cold-start zero-CoT fine-tuning saturated by `R_burrow=4` (`0–1.5%` held-out both-ok on `L4`/`L8`) across all 4 arms, confirming data/curriculum — not missing slot hardware — is the active bottleneck.
2. **Test `Mantis-36M` standalone (no `Antlion` slots):** Run a matched `100M`-token pilot + Loop-Fuel ablation against slot-free `Trapdoor-24M` to validate Two-Gear (`A → B`), `6 × 6` register attention, lane orthogonality, and depth-supervised halting.
3. **Graduate to `Badger-48M` for the `mbpp-lua` & `gsm8k` push:** Once `lua_plan_to_code` is scaled up and Lua WASM RLOO is ready to chain after Loop-Fuel iCoT, `Badger`'s cross-token latent carry directly targets coherent multi-token code synthesis.
4. **Shelve `Antlion-42M` writable slots** unless a future post-curriculum ablation with high `L4`/`L8` headroom passes both the `readonly`/`mlp_ctrl` controls and the Reset-V persistence intervention.
