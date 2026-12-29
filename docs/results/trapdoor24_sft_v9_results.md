# Trapdoor-24M (`trapdoor24`) v9 + SmolTalk SFT & Evaluation Results

First supervised fine-tuning (SFT) campaign for `TrapdoorSpider-24M` (`24,833,704` params, `12.0 MiB` O(1) KV cache, `R_sync=4`, `R_burrow=12` eval) on `popos` (`NVIDIA GeForce RTX 5070 Ti`, 16 GB VRAM, Blackwell `sm_120`), starting from the Stage 2 v2 silent-reasoning checkpoint (`runs/trapdoor24/trapdoor24_1B_stage2_icot_v2/ckpt_final_ema.pt`) and running with our verified custom Blackwell kernels (`--kernels custom`).

## Decision Summary

- **Engineering & stability:** **PASS** — `28/28` local post-training/eval tests and `2/2` `popos` SFT trainer tests passing; `99.3%` 16-row overfit loss drop (`2.8326 → 0.0195`, `max_grad_norm=2.61`, `2.11 GiB` peak VRAM); `load_balance_bias` unchanged across all runs; 32-expert routing entropy (`0.8654 → 0.8619..0.8801`), 4-lane diversity (`offdiag_cos 0.770 → 0.769..0.779`), and lane RMS (`31.8..34.1`) stayed rock-solid.
- **`Quick` retention & drift gate (`<= 0.05` nats/tok):**
  - `trapdoor24_sft_v9_ep1_lr1e5`: **PASS** (`loss/prose +0.0454`, `loss/code +0.0393`), **and improved both general language AND silent multi-hop reasoning** to new Hula highs!
  - `trapdoor24_sft_v9_ep3_lr5e5` and `trapdoor24_sft_v9_smol20k_ep1_lr5e5`: exceed the `0.05` drift cap as expected for multi-epoch / 22k SFT (`+0.13` to `+0.19` prose/code drift).
- **`120-dev` instruction gate (`data/eval/instructions_v1/dev`):** **DO NOT OPEN BLIND PANEL** — `trapdoor24` beat `shrew16`'s all-time best dev answer NLL by **`-0.154` nats/tok** (`1.6489` vs `1.8024` on `v9_ep3_lr5e5`, EOS stopping `0.8% → 79.2%`, `11–13` format-compliant prose items awaiting rubric review), and `v9_ep3_lr5e5` generated a Lua 5.4 WASM-passing fix for `EV1-LUA-F-D01` (`sum_evens`), **but strict verified passes remained `0/120`** because the model wrapped raw-code fixes in a leading sentence + ```` ```lua ```` fence (`14/70` Lua items failed on `unexpected_fence`).
- **Outcome:** Keep `data/eval/instructions_v1/test` (240 blind items) **sealed**. Keep **`trapdoor24_sft_v9_ep1_lr1e5/ckpt_final.pt`** as the new best all-around silent-reasoning checkpoint (beating `stage2_icot_v2` on unseen-syntax `PrOntoQA`, 4–5 hop OOD `PrOntoQA`, `Quick synth/id`, `BLiMP`, `LAMBADA`, and `bAbI`), and use `trapdoor24_sft_v9_ep3_lr5e5` / `v9_smol20k_ep1_lr5e5` as diagnostics for the next targeted post-training step.

---

## Frozen Artifact Hashes

| Artifact | Path (on `popos`) | SHA-256 |
|---|---|---|
| Frozen parent (`stage2_icot_v2`) | `runs/trapdoor24/trapdoor24_1B_stage2_icot_v2/ckpt_final_ema.pt` | `4de3269af60118148f569f271e9d02f28739c1f002b644c4c89abb29d425ed98` |
| SFT Run 1 (`v9_ep1_lr1e5`) | `runs/trapdoor24/trapdoor24_sft_v9_ep1_lr1e5/ckpt_final.pt` | `abb4f5d93891133d77d1a95720f54d6e7e5646295b4d5c5537f9e176346fd9f1` |
| SFT Run 2 (`v9_ep3_lr5e5`) | `runs/trapdoor24/trapdoor24_sft_v9_ep3_lr5e5/ckpt_final.pt` | `5b3d87b3cf60d898be3a26f41776e2020621d6173856e3809e9654002da5422b` |
| SFT Run 3 (`v9_smol20k_ep1_lr5e5`) | `runs/trapdoor24/trapdoor24_sft_v9_smol20k_ep1_lr5e5/ckpt_final.pt` | `00d26e38b770c92f472d2880985891a77571e073587d6843fc2a61bbb36998c3` |
| Tokenizer (`loop30_tokenizer`) | `~/Projects/trainingdata/loop30_tokenizer/tokenizer.json` | `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d` |
| Quick/Mid 2048 manifest | `data/eval/quick_mid_2048_v1.json` | `6493756dbe402d0b5815422fc57f8d660f5e479e1e7f48d9fed67e0e8e57b819` |
| Blind panel (`instructions_v1/test`) | `data/eval/instructions_v1/test/` (**sealed**) | `e5bed28d676d92f0...` / `c475a0fb96555007...` |

---

## Preflight & Training Summary

- **16-row overfit diagnostic (`runs/trapdoor24/trapdoor24_sft_v9_diag16`, `100` steps, `peak_lr=5e-5`, `--kernels custom`):** `initial_loss 2.8326 → final_loss 0.0195` (**`99.3%` drop**, required `>= 20%`), `max_grad_norm=2.614`, peak VRAM `2,163.9 MiB`, `load_balance_bias` unchanged, weights discarded.
- **Full SFT runs (`batch_size=16`, `microbatch_size=4`, `seed=1729`, `--kernels custom`):**

| Run | Dataset | Epochs / Peak LR | Steps | Sup. Tokens | Wall Time | Peak VRAM | Final Loss | Expert Entropy (0 → End) | Lane Cos (0 → End) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `v9_ep1_lr1e5` | 2k v9 | 1 / `1e-5` | 125 | 169,068 | `27.4s` | `3,740 MiB` | `1.397` | `0.8654 → 0.8619` | `0.7700 → 0.7686` |
| `v9_ep3_lr5e5` | 2k v9 | 3 / `5e-5` | 375 | 507,204 | `79.5s` | `3,758 MiB` | `1.077` | `0.8654 → 0.8636` | `0.7700 → 0.7793` |
| `v9_smol20k_ep1_lr5e5` | 22k v9+smol | 1 / `5e-5` | 1,375 | 2,082,082 | `289.8s` | `3,777 MiB` | `1.573` | `0.8654 → 0.8801` | `0.7700 → 0.7739` |

---

## Paired `120-dev` Instruction Panel (`data/eval/instructions_v1/dev`)

Comparison files on `popos`: `runs/trapdoor24/<run>/compare_dev.json` (`0` infra errors; paired family-cluster bootstrap 95% CI).

| Run | Strict Pass | Pending | EOS Rate | Overall NLL (Delta, 95% CI) | Lua NLL (70) | Assistant NLL (50) | `unexpected_fence` (WASM pass if stripped) |
|---|---:|---:|---:|---|---:|---:|---:|
| Parent (`stage2_icot_v2`) | `0/120` | 0 | `0.8%` | `2.0434` *(ref)* | `1.811` | `2.796` | — |
| `v9_ep1_lr1e5` | `0/120` | 3 | `42.5%` | `1.8219` (`-0.2215`, `[-0.254, -0.192]`) | `1.592` | `2.566` | `7` (`0`) |
| **`v9_ep3_lr5e5`** | `0/120` | 11 | **`79.2%`** | **`1.6489`** (`-0.3945`, `[-0.443, -0.351]`) | **`1.408`** | **`2.429`** | `14` (**`1`**: `EV1-LUA-F-D01`) |
| `v9_smol20k_ep1_lr5e5` | `0/120` | **13** | `74.2%` | `1.7304` (`-0.3130`, `[-0.355, -0.272]`) | `1.492` | `2.501` | `9` (`0`) |
| *Ref: `shrew16_sft_v9_ep3_lr5e5`* | *`1/120`* | *15* | *`81.7%`* | *`1.8024` (`-0.6581`)* | *`1.557`* | *`2.598`* | — |

**Per-intent NLL highlights (`v9_ep3_lr5e5`):** `lua:implement` `1.35 → 0.74`, `lua:fix` `1.12 → 0.83`, `lua:edit` `1.10 → 0.84`, `lua:predict` `4.79 → 2.85` (`-1.94`), `assistant:json` `1.68 → 0.76`, `assistant:extraction` `2.12 → 1.31`.

---

## `Quick` (`438` Items) Retention & Drift (`data/eval/quick_mid_2048_v1.json`)

| Run | `loss/prose` (Delta) | `loss/code` (Delta) | `loss/synth` (Delta) | `BLiMP` | `synth/id` | `synth/ood` | `LAMBADA` word NLL | `bAbI` ans loss | Prose Rep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent (`stage2_icot_v2`) | `3.6790` | `2.2579` | `1.7414` | `90.6%` | `32.0%` | `14.0%` | `5.684` | `3.80` | `0.443` |
| **`v9_ep1_lr1e5`** | `3.7244` (**`+0.0454`**) | `2.2972` (**`+0.0393`**) | `1.8581` (`+0.1167`) | `92.2%` | **`34.0%`** | **`14.0%`** | `5.353` | **`3.36`** | `0.414` |
| `v9_ep3_lr5e5` | `3.8101` (`+0.1311`) | `2.3879` (`+0.1300`) | `1.7649` (`+0.0235`) | **`93.8%`** | `32.0%` | `12.0%` | **`5.303`** | `3.42` | `0.487` |
| `v9_smol20k_ep1_lr5e5` | `3.8710` (`+0.1920`) | `2.4048` (`+0.1469`) | `1.7539` (`+0.0125`) | `89.1%` | `26.0%` | `8.0%` | `5.515` | `4.04` | **`0.142`** |

---

## Zero-CoT Silent-Looping Retention (`R_burrow=12` vs `R_burrow=0`)

| Run | `PrOntoQA dev` (paired / single) | `PrOntoQA test_in_range` (unseen syntax) | `PrOntoQA test_depth` (4–5h OOD) | `lua_exec` ID (`240` items, `Rb=0 → 12`) |
|---|---:|---:|---:|---:|
| Parent (`stage2_icot_v2`) | `98.5%` / `99.2%` | `87.5%` / `93.2%` | `20.5%` (`4h 33.7%`, `5h 8.3%`) | `0.4% → 55.4%` |
| **`v9_ep1_lr1e5`** | **`98.5%`** / `99.0%` | **`92.0%`** / **`95.8%`** (**`+4.5 pp`**) | **`24.0%`** (**`4h 39.4%`**, `5h 7.3%`) | `0.4% →` **`55.0%`** |
| `v9_ep3_lr5e5` | **`98.5%`** / **`99.2%`** | `77.5%` / `88.2%` | `6.5%` (`4h 6.7%`, `5h 6.2%`) | `0.8% → 52.9%` |
| `v9_smol20k_ep1_lr5e5` | `97.0%` / `98.5%` | `39.5%` / `69.0%` | `2.5%` (`4h 2.9%`, `5h 2.1%`) | `0.8% → 49.6%` |

---

## Key Takeaways & Next Steps

1. **Gentle SFT (`v9_ep1_lr1e5`) acts as a linguistic stabilizer for silent looping:** 125 steps at `1e-5` sharpened English syntax (`BLiMP 90.6% → 92.2%`, `LAMBADA 5.68 → 5.35`, `bAbI 3.80 → 3.36`) without perturbing the 4-lane Burrow circuit, pushing unseen-syntax `PrOntoQA test_in_range` from **`87.5% → 92.0%`**, 4-hop OOD `test_depth` from **`33.7% → 39.4%`**, and `Quick synth/id` to a new all-time Hula high of **`34.0%`** (`17/50`).
2. **Longer pure-chat SFT trades off OOD silent reasoning unless paired with replay:** Pushing to `375`–`1,375` steps without PrOntoQA/`lua_exec` replay cut `120-dev` NLL sharply (`2.043 → 1.649`) and crushed prose repetition (`0.443 → 0.142` on `smol20k`), while preserving in-distribution `dev` (`97.0–98.5%`), but eroded unseen-syntax `test_in_range` (`87.5% → 39.5%`) and 4–5 hop `test_depth` (`20.5% → 2.5%`).
3. **Why strict `120-dev` passes stayed `0/120` despite `-0.154` better NLL than `shrew16`:**
   - **Format boundary confusion (`unexpected_fence`):** `14/70` Lua dev items in `v9_ep3_lr5e5` emitted a prose sentence + ```` ```lua ```` fence when the prompt required raw code (including `EV1-LUA-F-D01`, whose Lua function passes all WASM unit tests once the fence is stripped).
   - **Instruction / Lua code reasoning capacity at 24.8M:** Even when format is right, `lua:implement` / `lua:test` / `assistant:json` still hallucinate semantics on multi-constraint prompts (`EV1-LUA-I-D01`, `EV1-AST-J-D01`).
4. **High-leverage next experiments:**
   - **Verifiable RL / RLOO** (on `lua_exec`, 3–5 hop `PrOntoQA`, and/or Lua 5.4 WASM unit-tested `fix`/`edit`/`implement` prompts with strict format reward) from `v9_ep1_lr1e5` or `v9_ep3_lr5e5` — directly rewards exact raw-code compliance + passing WASM tests instead of NLL imitation.
   - **Build `hula_loop_fuel_v1` ([LOOP_FUEL_DATA_PLAN.md](../../LOOP_FUEL_DATA_PLAN.md))** — specifically `lua_plan_to_code` and `lua_exec_trace` step-dropping so the Burrow learns to silently trace code before emitting Lua!
