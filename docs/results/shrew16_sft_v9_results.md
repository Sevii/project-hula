# Shrew-16M v9 SFT & Evaluation Results

Matched first SFT experiment executing [SHREW16_SFT_EVAL_PLAN.md](../../SHREW16_SFT_EVAL_PLAN.md) end-to-end on `popos` (`NVIDIA GeForce RTX 5070 Ti`, 16 GB VRAM).

## Decision Summary

- **Engineering & reproducibility:** **PASS** — all 6 phases implemented, `32/32` local tests and `11/11` `popos` post-training/eval tests passing, `438/438` zero-delta Quick repeat, `87.2%` 16-row overfit drop, exact `2,000`-row / `169,068`-supervised-token epoch, reloadable native `shrew16` child checkpoint, frozen `load_balance_bias`, stable routing entropy (`0.9685 → 0.9721`).
- **Quick retention & drift gate (`<= 0.05` nats/tok):** **PASS** — `loss/prose` `+0.0271`, `loss/code` `+0.0478`, `loss/synth` `-0.0003`.
- **120-dev instruction gate (at least one dataset improves in verified passes):** **DO NOT OPEN BLIND PANEL** — EOS stopping rose sharply (`0.0% → 51.7%`) and teacher-forced answer NLL dropped across all 17 intents (`2.4605 → 2.0600`, `-0.4005` nats/tok, 95% CI `[-0.4501, -0.3549]`), but verified task passes remained `0/70` Lua and `0/50` Assistant (`7` newly format-compliant prose outputs all failed semantic inspection).
- **Outcome:** Keep `data/eval/instructions_v1/test` (240 blind items) **sealed** for future iterations and keep frozen `runs/shrew16/shrew16_1B/ckpt_final.pt` as the fallback.

---

## Frozen Artifact Hashes

| Artifact | Path (on `popos`) | SHA-256 |
|---|---|---|
| Frozen parent checkpoint | `runs/shrew16/shrew16_1B/ckpt_final.pt` | `9fea1dda3ff9e706d69b0addfde23bf46215633244f27cf0750e2481b2a77950` |
| SFT 1-epoch child checkpoint | `runs/shrew16/shrew16_sft_v9_ep1/ckpt_final.pt` | `5f4881d1e5d85545bb96a88ad23177d8d7d09e85f28dbbac7258ad14d54d8946` |
| Tokenizer (`loop30_tokenizer`) | `~/Projects/trainingdata/loop30_tokenizer/tokenizer.json` | `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d` |
| Pinned Lua 5.4 WASM worker | `data/lua_sft/lua.wasm` | `95f3f19ddb740125883bc41d5ec670cd0828e7b58c8bdad385323cbff497b55c` |
| Quick/Mid 2048 manifest | `data/eval/quick_mid_2048_v1.json` | `6493756dbe402d0b5815422fc57f8d660f5e479e1e7f48d9fed67e0e8e57b819` |
| v9 Lua `candidates.jsonl` | `data/sft_reviewed_v9/lua_sft/candidates_1000/candidates.jsonl` | `fa4d10852ff65c54a6e29cb5e36d88100ffcb1bdbe01fa1979c83706f72864e5` |
| v9 Assistant `candidates.jsonl` | `data/sft_reviewed_v9/assistant_sft/candidates_1000/candidates.jsonl` | `53732879e390ec6a7f966d36dba6464968c3f22df62066211d8066ca2edeabd7` |
| Dev panel `prompts.jsonl` / `keys.jsonl` | `data/eval/instructions_v1/dev/` | `8a262c4414ab514c...` / `8ce55f94ff43be98...` |
| Blind panel `prompts.jsonl` / `keys.jsonl` (**sealed**) | `data/eval/instructions_v1/test/` | `e5bed28d676d92f0...` / `c475a0fb96555007...` |

Note on historical tokenizer provenance: the current `loop30_tokenizer/tokenizer.json` matches both v9 manifest checksums (`de370561...`) and Shrew16's 8,192 vocab, while the original pretraining checkpoint did not embed a `tokenizer_sha256` field (the SFT child checkpoint now records `tokenizer_sha256` explicitly).

---

## Preflight & 16-Row Diagnostic

- **Longest-batch VRAM trial** (4 longest v9 rows, shape `(4, 720)`, eager BF16 autocast + FP32 master weights + backward): `1,464.3 MiB` peak VRAM, initial loss `2.099`.
- **Frozen base Quick repeat** (`runs/shrew16/shrew16_1B/repeat_quick.json`): `438/438` items exact match, `0.0` delta across all non-timing metrics (`n_passes=6, kv_policy="per_loop"`, `context_length=2048`).
- **16-row overfit diagnostic** (`runs/shrew16/shrew16_sft_v9_diag16`, includes `P01` and `GA-M07`, `100` updates, `peak_lr=1e-5`, `batch_size=16`, `microbatch_size=4`, `seed=1729`):
  - Initial loss `2.9795` → final loss `0.3810` (**`87.2%` drop**, required `>= 20%`).
  - Max grad norm `6.1046` (finite), peak VRAM `993.1 MiB`, wall time `12.1s`, `load_balance_bias` unchanged, weights discarded.

---

## 1-Epoch v9 SFT Training Run

- **Command:** `uv run python -m shared.posttrain sft --ckpt runs/shrew16/shrew16_1B/ckpt_final.pt --tokenizer "$TOK" --data-root data/sft_reviewed_v9 --run-dir runs/shrew16/shrew16_sft_v9_ep1 --seed 1729 --batch-size 16 --microbatch-size 4 --epochs 1 --peak-lr 1e-5 --min-lr-ratio 0.1 --warmup-steps 6 --weight-decay 0.01 --grad-clip 1.0 --save-every 25 --expert-probe-every 25`
- **Accounting:** `125` optimizer updates, `2,000` unique conversations (`1,000` Lua / `1,000` Assistant), `169,068` supervised tokens (`58.4%` Lua / `41.6%` Assistant), `216,971` padded tokens, `16.6s` total wall time, `1,581.9 MiB` peak VRAM.
- **Loss curve:** first-10-step mean `2.2816` → last-10-step mean `1.8673` (step 125: `1.5839`).
- **Unpadded routing stability (`evals.jsonl`):**

| Step | Expert entropy (norm) | Min expert load | Max expert load | Expert switch rate |
|---:|---:|---:|---:|---:|
| 0 | 0.9685 | 0.0008 | 0.1360 | 0.1916 |
| 25 | 0.9716 | 0.0055 | 0.1336 | 0.1993 |
| 50 | 0.9722 | 0.0047 | 0.1313 | 0.1987 |
| 75 | 0.9719 | 0.0031 | 0.1297 | 0.1961 |
| 100 | 0.9722 | 0.0031 | 0.1297 | 0.1995 |
| 125 | 0.9721 | 0.0031 | 0.1289 | 0.2005 |

---

## Paired Quick Retention & Drift (`data/eval/quick_mid_2048_v1.json`)

Comparison file on `popos`: `runs/shrew16/shrew16_sft_v9_ep1/compare_quick.json` (`primary = shrew16_sft_v9_ep1`, `baseline = shrew16_1B`, `n_passes=6, kv_policy="per_loop"`).

| Metric | Frozen Parent | SFT ep1 | Delta (`SFT - Base`) | 95% CI | Gate |
|---|---:|---:|---:|---|---|
| `loss/prose` | 3.6704 | 3.6975 | `+0.0271` | `[+0.0244, +0.0299]` | **PASS** (`<= 0.05`) |
| `loss/code` | 2.4427 | 2.4904 | `+0.0478` | `[+0.0458, +0.0498]` | **PASS** (`<= 0.05`) |
| `loss/synth` | 1.1385 | 1.1382 | `-0.0003` | `[-0.0004, -0.0003]` | — |
| `loss` (unweighted mean) | 2.4172 | 2.4421 | `+0.0249` | `[+0.0233, +0.0264]` | — |
| `blimp` accuracy | 0.8750 | 0.9062 | `+0.0312` | `[0.0000, +0.0781]` | — |
| `gym` accuracy | 0.1458 | 0.1667 | `+0.0208` | `[0.0000, +0.0625]` | — |
| `synth` accuracy | 0.0900 | 0.0800 | `-0.0100` | `[-0.0600, +0.0400]` | — |
| `synth/ood` accuracy | 0.0800 | 0.1000 | `+0.0200` | `[-0.0400, +0.0800]` | — |
| `grid` accuracy | 0.0375 | 0.0125 | `-0.0250` | `[-0.0625, 0.0000]` | — |
| `shallow` accuracy | 0.0625 | 0.0000 | `-0.0625` | `[-0.1562, 0.0000]` | — |
| `lambada` answer loss | 2.5706 | 2.4356 | `-0.1350` | `[-0.2090, -0.0655]` | — |
| `babi` answer loss | 5.6720 | 5.3392 | `-0.3328` | `[-0.3577, -0.3085]` | — |

---

## Paired 120-Dev Instruction Evaluation (`data/eval/instructions_v1/dev`)

Comparison file on `popos`: `runs/shrew16/shrew16_sft_v9_ep1/compare_dev.json` (`0` infrastructure errors, `0` cross-split hard overlaps against all 2,000 v9 training rows).

| Dataset | Items | Pass (Base → SFT) | Rubric Pending (SFT) | EOS Rate (Base → SFT) | Answer NLL/tok (Base → SFT) | Delta NLL (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **Lua** | 70 | 0 → 0 | 2 | 0.0% → 50.0% | 2.3172 → 1.8769 | `-0.4403` (`[-0.4990, -0.3904]`) |
| **Assistant** | 50 | 0 → 0 | 5 | 0.0% → 54.0% | 2.9246 → 2.6531 | `-0.2715` (`[-0.3442, -0.2092]`) |
| **Overall** | **120** | **0 → 0** | **7** | **0.0% → 51.7%** | **2.4605 → 2.0600** | **`-0.4005`** (`[-0.4501, -0.3549]`) |

### Per-Intent Dev Breakdown

| Dataset | Intent | N | Pass (Base→SFT) | Pending | EOS (Base→SFT) | NLL/tok (Base→SFT) | Delta NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| lua | `implement` | 10 | 0→0 | 0 | 0.00→0.20 | 2.2345→1.4458 | -0.7887 |
| lua | `fix` | 10 | 0→0 | 0 | 0.00→0.80 | 1.5685→1.1670 | -0.4015 |
| lua | `edit` | 10 | 0→0 | 0 | 0.00→0.90 | 1.6183→1.1942 | -0.4241 |
| lua | `test` | 10 | 0→0 | 0 | 0.00→0.20 | 2.0500→1.6967 | -0.3533 |
| lua | `predict` | 10 | 0→0 | 0 | 0.00→0.60 | 5.4839→3.9655 | -1.5184 |
| lua | `explain` | 10 | 0→0 | 2 | 0.00→0.40 | 3.6292→3.4409 | -0.1883 |
| lua | `clarify` | 10 | 0→0 | 0 | 0.00→0.40 | 3.9395→3.6384 | -0.3010 |
| assistant | `instruction` | 5 | 0→0 | 0 | 0.00→0.40 | 3.1982→2.6534 | -0.5447 |
| assistant | `explanation` | 5 | 0→0 | 1 | 0.00→0.60 | 3.4660→3.4018 | -0.0643 |
| assistant | `summary` | 5 | 0→0 | 0 | 0.00→0.60 | 1.9259→1.6314 | -0.2945 |
| assistant | `rewrite` | 5 | 0→0 | 0 | 0.00→0.20 | 1.8148→1.6065 | -0.2083 |
| assistant | `extraction` | 5 | 0→0 | 0 | 0.00→0.60 | 2.2929→1.5480 | -0.7449 |
| assistant | `json` | 5 | 0→0 | 0 | 0.00→0.80 | 1.9722→1.4212 | -0.5510 |
| assistant | `multi_turn` | 5 | 0→0 | 0 | 0.00→0.20 | 2.5343→2.0832 | -0.4511 |
| assistant | `clarification` | 5 | 0→0 | 0 | 0.00→0.60 | 3.9163→3.6178 | -0.2985 |
| assistant | `uncertainty` | 5 | 0→0 | 4 | 0.00→0.80 | 3.3547→3.0755 | -0.2792 |
| assistant | `constraints` | 5 | 0→0 | 0 | 0.00→0.60 | 4.4633→4.4444 | -0.0189 |

### Qualitative Failure Analysis

1. **Format & stopping learned first:** One epoch (`125` updates at `1e-5` LR) cleanly moved the 16M-parameter model from `0%` to `51.7%` EOS termination (reaching `80–90%` on `lua:fix`, `lua:edit`, `assistant:json`, `assistant:uncertainty`) and cut Lua answer NLL from `2.32 → 1.88` nats/tok.
2. **Why `0` verified passes at 1 epoch (`169k` supervised tokens):**
   - On `lua:fix` / `lua:edit`, the model often echoed the original buggy function verbatim (e.g., `EV1-LUA-F-D05`, `EV1-LUA-F-D07`) or emitted markdown fences when raw code was requested.
   - On `assistant` prose/uncertainty (`rubric_pending`), outputs terminated cleanly with EOS but looped generic phrases or hallucinated values rather than following task semantics.
   - This reflects a combination of a tiny 16.6M / 1B-token base model and a very conservative 1-epoch (`125`-step, `1e-5` LR) SFT budget — validating the plan's separation of engineering verification from model capability gain.

---

## Follow-Up LR / Epoch Sweep (2,000 v9 Rows, Dev-Only)

To test whether the `0/120` dev pass rate was simply due to undertraining at `1 epoch / 1e-5`, we ran four stronger SFT configs from the frozen `shrew16_1B` parent (keeping the 240-item blind panel sealed):

| Run | Epochs / Peak LR | Steps | Final Train Loss | Quick Prose Drift | Quick Code Drift | BLiMP | Dev Pass | Pending | EOS Rate | Dev Answer NLL (Delta) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ep1` (`1e-5`) | 1 / `1e-5` | 125 | 1.584 | `+0.0271` | `+0.0478` | 0.906 | `0/120` | 7 | 51.7% | `2.0600` (`-0.4005`) |
| **`ep3_lr5e5`** | **3 / `5e-5`** | **375** | **1.034** | `+0.2247` | `+0.3380` | **0.906** | **`1/120`** (`EV1-LUA-F-D01`) | 15 | 81.7% | **`1.8024` (`-0.6581`)** |
| `ep3_lr1e4` | 3 / `1e-4` | 375 | 0.871 | `+0.4063` | `+0.5823` | 0.828 | `1/120` (`EV1-LUA-F-D01`) | 14 | 90.0% | `1.8162` (`-0.6443`) |
| `ep5_lr1e4` | 5 / `1e-4` | 625 | 0.475 | `+0.6896` | `+0.9157` | 0.734 | `1/120` (`EV1-LUA-F-D01`) | 14 | 91.7% | `1.9163` (`-0.5442`) |
| `ep5_lr3e4` | 5 / `3e-4` | 625 | 0.231 | `+1.6642` | `+2.0043` | 0.641 | `0/120` | 17 | 92.5% | `2.0926` (`-0.3679`) |

**Takeaway:** Held-out dev NLL bottoms out at `ep3_lr5e5` (`1.8024`, achieving the first verified Lua WASM dev pass on `EV1-LUA-F-D01` while preserving BLiMP at `0.906`), and pushing harder (`1e-4`–`3e-4`, 3–5 epochs) memorizes the 2,000-row dataset (`train_loss → 0.231`) while degrading dev NLL (`→ 2.0926`), BLiMP (`→ 0.641`), and Quick prose/code (`+1.66` / `+2.00`).

---

## 20,000-Conversation Assistant Expansion (`v9 + smol_sft_v1`, 22,000 Rows, 2.08M Supervised Tokens)

Following [docs/reviews/smol_sft.md](../reviews/smol_sft.md), we tested 1-epoch SFT (`1,375` updates, `22,000` unique rows, `5,097,702` rendered tokens, `2,082,082` supervised tokens; `167s`, `1,598 MiB` peak VRAM, `load_balance_bias` unchanged) at three peak LRs from the untouched `shrew16_1B` parent (keeping the 240-item blind panel sealed):

| Run | Dataset | Peak LR | Final Train Loss | Quick Prose Drift | Quick Code Drift | BLiMP | Dev Pass | Pending | EOS Rate | Dev NLL (Lua / Ast) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v9_ep3_lr5e5` *(ref)* | 2k v9 (3 ep) | `5e-5` | 1.034 | `+0.2247` | `+0.3380` | 90.6% | **`1/120`** | 15 | 81.7% | **`1.8024`** (`1.557` / **`2.598`**) |
| `smol20k_ep1` | 22k v9+smol (1 ep) | `1e-5` | 1.830 | `+0.1232` | `+0.1058` | **95.3%** | `0/120` | 11 | 74.2% | `2.0445` (`1.857` / `2.651`) |
| `smol20k_ep1_lr5e5` | 22k v9+smol (1 ep) | `5e-5` | 1.602 | `+0.2817` | `+0.3366` | 89.1% | `0/120` | 12 | **88.3%** | `1.9008` (`1.678` / `2.622`) |
| `smol20k_ep1_lr1e4` | 22k v9+smol (1 ep) | `1e-4` | 1.530 | `+0.4029` | `+0.5355` | 92.2% | `0/120` | 11 | 86.7% | `1.8911` (`1.653` / `2.663`) |

**Takeaway:** Scaling SFT data `12.3×` (`169k → 2.08M` supervised tokens) lifted BLiMP grammar accuracy to `95.3%` (`+7.8 pp` over base) and EOS stopping to `88.3%`, and broke the `"local x = x"` loop in English chat, **but did not improve strict task accuracy (`0/120` passes, assistant dev NLL flat at `2.62–2.66`)**. This isolates the remaining bottleneck to **Shrew-16M's 16.6M-parameter / 1B-token pretrained base capacity** (rather than SFT data size alone). The 240-item blind test panel remains sealed for stronger/larger bases (e.g., Gecko-50M).

