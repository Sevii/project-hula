# Trapdoor-24M (`trapdoor24`) Verifiable RLOO Post-Training Results

First verifiable reinforcement learning (`REINFORCE Leave-One-Out` + Schulman `k3` reference KL) experiments on `TrapdoorSpider-24M` (`24,833,704` params, `R_sync=4`, `R_burrow=12`), implemented in [shared/posttrain/rloo.py](../../shared/posttrain/rloo.py) (`python -m shared.posttrain rloo`) with batched KV-cache rollouts (`--kernels custom`) and parallel isolated Lua 5.4 Wasmoon WASM verification (`16` workers).

## Decision Summary

- **Engineering & safety:** **PASS** — `4/4` local & `popos` RLOO unit tests passing (including exact leave-one-out advantages, anti-reward-hacking `assert`/`pcall`/`error` rebind guards, evaluation split guards, and batched KV-cache vs uncached log-prob parity); `load_balance_bias` unchanged across all 4 runs; peak VRAM `4.5–5.0 GiB`; 32-expert routing entropy and 4-lane diversity stayed rock-solid.
- **Experiment B (`lua_sft` WASM + Format RLOO from `trapdoor24_sft_v9_ep3_lr5e5`):** **CLEAR WIN ON FORMAT, STOPPING, & FIRST VERIFIED DEV PASS** across two independent seeds/budgets (`40` steps @ `1e-5` and `60` steps @ `2e-5`):
  - **Unlocked `trapdoor24`'s first strict verified `120-dev` Lua 5.4 WASM pass (`0/70 → 1/70`: `EV1-LUA-F-D01`, clean zero-fence `sum_evens`, `0` regressions)!**
  - Slashed `unexpected_fence` (`14 → 4` on v1, `-71%`), cut `lua:cap_hit` (`16 → 5` on v2, `-69%`), and lifted Lua EOS stopping **`77.1% → 92.9%`** (`+15.8 pp`) with negligible `Quick` drift (`+0.003` prose / `+0.004` code on v1) and improved `LAMBADA` (`5.303 → 5.291`).
  - Keep `data/eval/instructions_v1/test` (240 blind items) **sealed** (`1/120` pass rate does not yet warrant opening blind test).
- **Experiment A (`lua_exec` Zero-CoT Silent Burrow RLOO from `trapdoor24_sft_v9_ep1_lr1e5`):** **INFORMATIVE NULL RESULT ON GREEDY ACCURACY** — on-policy sampled reward (`T=1.0`, `32,000` fresh 6-family-stratified rollouts) rose cleanly **`+5.5 pp`** (`41.6% → 47.2%`) with near-zero `Quick` drift (`+0.002`) and intact unseen-syntax `PrOntoQA` (`91.3%`), **but greedy held-out `val_id` did not beat parent (`55.0% → 53.8%`, OOD `16.7% → 15.8%`)**. This isolates **entropy sharpening without new circuit discovery**: because greedy (`55%`) already sits `+13 pp` above `T=1.0` sampling (`42%`), unfiltered RLOO raises sampled reward by peaking logits on existing answers rather than discovering new multi-step Burrow circuits.

---

## Pre-Training Mixed-Group Probes (`64` Prompts × `G=8`, `T=0.8`)

| Probe | Parent Checkpoint | Wall Time | Peak VRAM | Greedy Pass | Sampled `pass@8` | Mixed Pass Groups | Mixed Reward Groups | Logp Parity Max Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rloo_probe_lua_exec` | `v9_ep1_lr1e5` | `5.1s` | `246 MiB` | `45.3%` | **`65.6%`** (`+20.3 pp`) | **`25/64` (`39.1%`)** | `25/64` (`39.1%`) | `0.063` |
| `rloo_probe_lua_sft` | `v9_ep3_lr5e5` | `134.0s` | `270 MiB` | `3.1%` | `1.6%` | `1/64` (`1.6%`) | **`55/64` (`85.9%`)** | `0.219` |

---

## Experiment B: Verifiable Lua 5.4 WASM + Format RLOO (`lua_sft`)

Parent: `runs/trapdoor24/trapdoor24_sft_v9_ep3_lr5e5/ckpt_final.pt` (`5b3d87b3cf...`). Train pool: `750` train-only `v9` Lua prompts (`fix`, `edit`, `predict`, `implement`; zero overlap with `instructions_v1/dev` or sealed `test`). Reward: `0.0` cap/format violation/rebind hack, `0.05` format OK, `0.15` Lua 5.4 WASM syntax OK, `1.0` all WASM unit tests pass.

### Paired `120-dev` Results (`data/eval/instructions_v1/dev`)

| Run | Steps / LR / KL | Time | Strict Pass | Pending | Lua EOS | Overall EOS | `unexpected_fence` | `lua:cap_hit` | Dev NLL (`Lua` / `Ast`) | `Quick` Drift (`prose` / `code`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Parent (`v9_ep3_lr5e5`) | — | — | `0/120` | 11 | `77.1%` | `79.2%` | `14` | `16` | `1.649` (`1.408` / `2.429`) | ref |
| **`rloo_lua_sft_40st`** (`seed=1729`) | 40 / `1e-5` / `0.03` | `5m 11s` | **`1/120`** (`EV1-LUA-F-D01`) | 12 | `85.7%` | `85.0%` | **`4`** (`-71%`) | `10` (`-38%`) | **`1.655`** (`1.415` / `2.433`) | **`+0.003` / `+0.004`** |
| **`rloo_lua_sft_v2_60st`** (`seed=2026`) | 60 / `2e-5` / `0.02` | `7m 42s` | **`1/120`** (`EV1-LUA-F-D01`) | 12 | **`92.9%`** | **`87.5%`** | `8` (`-43%`) | **`5`** (`-69%`) | `1.678` (`1.434` / `2.469`) | `+0.014` / `+0.019` |

**Verified `EV1-LUA-F-D01` (`lua:fix`) generation after RLOO (exact zero-fence Lua 5.4 passing all WASM assertions):**
```lua
function sum_evens(xs)
  local total = 0
  for i = 1, #xs do
    if xs[i] % 2 == 0 then total = total + xs[i] end
  end
  return total
end
```

---

## Experiment A: Zero-CoT Silent Burrow VM RLOO (`lua_exec`)

Parent: `runs/trapdoor24/trapdoor24_sft_v9_ep1_lr1e5/ckpt_final.pt` (`abb4f5d938...`). Pure exact-match binary `{0, 1}` reward requiring EOS within `12` tokens.

- **v1 (`trapdoor24_rloo_lua_exec_200st`, `56d9af14...`):** `200` steps × `16` × `8` (`25,600` rollouts, `2m 59s`), `T=0.8`, `lr=1.5e-5`, `kl=0.02`. Discovered bug: `train_full/single_*.jsonl.zst` nests `family` inside `row["meta"]`, causing v1 to load only the first `1,621` rows (skewed toward `numeric_for`/`D1`).
- **v2 (`trapdoor24_rloo_lua_exec_v2_strat`, `e5fec4a2...`):** Fixed `row["meta"]["family"]` stratification (`12,000` prompts balanced across all 6 families), exact on-policy `T=1.0, top_p=1.0`, `250` steps × `16` × `8` (`32,000` rollouts, `3m 52s`), `lr=1e-5`, `kl=0.01`.

| Run | Train Reward (`first_10 → last_10`) | `lua_exec val_id` (`Rb=12` / `16`) | `lua_exec test_ood` (`D4`, `Rb=12`) | `PrOntoQA test_in_range` (`Rb=12`) | `Quick` Drift (`prose` / `code`) | `bAbI` Ans Loss |
|---|---:|---:|---:|---:|---:|---:|
| Parent (`v9_ep1_lr1e5`) | — | **`55.0%`** / **`55.4%`** | **`16.7%`** | `92.0%` | ref | `3.36` |
| `rloo_lua_exec_200st` *(v1, unstrat)* | `54.0% → 53.5%` | `51.7%` / `51.7%` | `15.8%` (`numeric_for` `5%→10%`) | **`92.1%`** | `-0.002` / `-0.002` | `3.34` |
| `rloo_lua_exec_v2_strat` *(v2, 6-fam on-policy)* | **`41.6% → 47.2%`** (`+5.5 pp`) | `53.8%` / `52.9%` | `15.8%` (`builtins` `50%`, `table_ptr` `25%`) | `91.3%` | `+0.002` / `+0.001` | **`3.31`** |

---

## Key Takeaways & Next Directions

1. **Verifiable RLOO shines on format, stopping, and boundary polish (`lua_sft`):** In just 5 minutes (`39` updates), RLOO cured `71%` of `unexpected_fence` failures, lifted Lua EOS stopping to `85.7–92.9%`, and unlocked `trapdoor24`'s first strict verified `120-dev` Lua WASM pass with `+0.003` Quick drift.
2. **Outcome-only RLOO needs `pass@k > 0` headroom (and hard-example filtering for zero-CoT):**
   - On `lua_sft`, `pass@8` was only `1.6%`, capping strict gains at `1/70` until the base model learns stronger Lua code synthesis (e.g., via `hula_loop_fuel_v1` `lua_plan_to_code` + `lua_exec_trace`).
   - On zero-CoT `lua_exec`, unfiltered on-policy RLOO sharpened logits (`T=1.0` accuracy `+5.5 pp`) without improving greedy (`55.0% → 53.8%`). For future zero-CoT RL, **filter training prompts strictly to the hard frontier (`greedy == 0` and `pass@16 > 0`)** so sharpening existing greedy predictions receives zero gradient and the Burrow is forced to flip wrong answers.
