# Kestrel-50M 2B Plan (Branching from the 800M Pre-Cooldown Checkpoint)

**Strategy:** Run a clean **fresh 1B** (`stage="1b"`, saving `ckpt_stable.pt` at 800M right before cooldown), finish its `800M → 1B` cooldown + Loop Fuel Path A + benchmarks, and **only if 1B earns promotion**, branch `ckpt_stable.pt` (`800M`) to **2.0B** (`stage="continue_2b"`, adding `+1.2B` tokens with zero LR re-warmup shock, zero double-cooldown distortion, and strictly zero repeated rows on the already-staged v3 Modal volume).

Launcher: [scripts/modal_kestrel50.py](../scripts/modal_kestrel50.py) · Continuation logic: [models/mantis50/continuation.py](../models/mantis50/continuation.py) · Runbook: [models/kestrel50/MODAL.md](../models/kestrel50/MODAL.md)

---

## Why Fresh 1B → `ckpt_stable.pt` (800M) → 2B?

1. **Zero cooldown shock:** `models/mantis50/training.py` saves `ckpt_stable.pt` at `seen >= 800M` while LR is still at peak (`adam=4e-4`, `muon=0.003`), domain weights are still in the base phase, and EMA has not started. Branching from `ckpt_stable.pt` continues seamlessly at peak LR from `800M → 1.6B` and runs a single clean `1-sqrt` WSD cooldown + horizon-scaled EMA across `1.6B → 2.0B`.
2. **Strictly zero repeated rows on `hula-kestrel-v3-2f623c4b`:** Because `stage="1b"` spends `0–200M` on `train_easy` (vs. only `0–20M` when continuing a 100M pilot), every one of the 16 v3 pools stays under **94% capacity** all the way to `2,000,027,648` tokens:
   - `prontoqa_2048/train`: `40,527 / 43,172` (**93.9%**)
   - `lua_exec_pairs_2048/train`: `23,926 / 25,774` (**92.8%**)
   - `loop_fuel_2048/train`: `42,967 / 48,645` (**88.3%**)
   - `lua_exec_2048/train`: `31,738 / 45,604` (**69.6%**)
   *(By contrast, extending a pilot-continued 1B run to 2B overflows `prontoqa` at 103.0% and `lua_exec_pairs` at 101.4%, so `continue_from_1b_stable()` explicitly requires a `stage="1b"` checkpoint.)*
3. **Pay-as-you-go gating:** You keep full 1B evaluation results (`ckpt_final.pt` + `ckpt_final_ema.pt` + Path A) before committing the `+1.2B` H100 spend.

---

## Schedule & Modal H100 Budget

Anchored to Dec 27 measured Modal H100 billing ([comparison.csv](../runs/modal_cost_comparison_2026-12-27/comparison.csv): `$4.51/hr` effective, `80.4k tok/s` / `$1.56 per 100M` for Hive; Kestrel-50M with `--no-ckpt-c12-only` has lower FLOPs and `2` vs. `9` MoE dispatches, so expect ~10–15% faster):

| Stage | Modal Command | Tokens | Est. H100 Time | Est. Cost |
|---|---|---:|---:|---:|
| 1. Image + H100 preflight | `--check-image-only` then `--run-preflight` | — | ~3 min | ~$0.25 |
| 2. 100M screen pilot | `modal run --detach scripts/modal_kestrel50.py --no-ckpt-c12-only` | 100M | ~20–25 min | ~$1.50–$2 |
| 3. Fresh 1B (saves 800M `ckpt_stable.pt` + 1B final) | `--fresh-1b --no-ckpt-c12-only` | 1.0B | ~3.0–3.5 hrs | ~$13–$16 |
| 4. **+1.2B extension (`800M → 2.0B`)** | `--extend-to-2b` | +1.2B | ~3.5–4.2 hrs | ~$15–$19 |

### Phase Breakdown of Stage 4 (`continue_2b`, `800M → 2.0B`)
- **Prefix inherited (`0 → 800M`, steps `0..16,784`):** Exact loader cursors, optimizer state, `easy_split_end_tokens=200M`, `batch_ramp_tokens=300M`, `warmup_tokens=30M`, and depth schedule up to `cooldown_step`.
- **Extended stable (`800M → 1.6B`):** Peak LR (`adam=4e-4`, `muon=0.003`), base `mantis50_v1` domain mix, `65,536` tok/step, `ckpt_every=2000` (~25 min per save for seamless `--resume`).
- **Cooldown (`1.6B → 2.0B`, 400M tokens):** `1-sqrt` WSD decay to `0.01×`, cooldown mix (`openfrontier=7%`, `loop_fuel=12%`, `finemath=20%`), shuffled `30/40/30 C6/C9/C12`, fresh horizon-scaled EMA.

---

## Go / No-Go Gates

1. **After 100M pilot:** All 7 FiLM modes pass on `sm_90`, zero dead experts in Gear A & B, 9-cycle val loss competitive with Prime top-4 (`2.343`) / Raptor (`2.344`); choose `1x` vs. `--mid-refresh`.
2. **After Fresh 1B + Path A (on `popos`):** Compare against Raptor 1B Path A (`194/200` short rules, `81/200` long rules, `258/600` Lua, `2.159` loss) and Prime top-4 1B Path A. Pull the trigger on `--extend-to-2b` if Kestrel-50M matches/beats the 1B leader while retaining its faster dense-loop decode.
3. **After 2B + Path A:** Verify monotonic improvement over 1B on raw val loss, 4- and 5-hop rules, paired Lua (`local_functions` / `local_state`), and `math_lua_v1` before advancing to `sft_v1` / `sandbox_v1`.
