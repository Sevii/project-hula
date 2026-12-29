# ProbeLoop-50M — Progress, Results & Resume State

> **Last updated:** 24 Dec 2026
> **Spec:** [docs/probeloop50_spec.md](../model_concepts/probeloop50_spec.md) · **Plan:** [PROBELOOP50_TRAINING_PLAN.md](../../PROBELOOP50_TRAINING_PLAN.md)
> **Hardware:** `popos` — RTX 5070 Ti (16 GB VRAM, `sm_120`, CUDA 13.2), Ryzen 9 9950X

---

## 1. Current Status Snapshot

| Item | Status | Location on `popos` |
| --- | --- | --- |
| Multi-model refactor (`shared/` + `models/loop30/` + `models/probeloop50/`) | **Done** (`50` pytest + `3` Rust tests pass) | `~/Projects/hula` |
| 10% Pilot (`warmstart` 100M → `probe` 20M + `ctrl_recurrence` 20M) | **Done** | `runs/probeloop50/pilot_*` |
| **Stage 1: Warm-Start Foundation (`1B` tok, BF16)** | **Done & Evaluated** (`1h 46m`, `val = 2.4873`, Quick `grid = 7.5%`) | `runs/probeloop50/stage1_warmstart/ckpt_final.pt` |
| **Stage 2A: ProbeLoop-50M (`200M` tok, `272.04 PF`, strict FP32 core)** | **Done, Evaluated & X-Rayed** (`4h 10m`, `val = 2.4857`, `GRID = 20.0%`, Quick `grid = 21.3%`) | `runs/probeloop50/stage2a_probeloop50/ckpt_final.pt` |
| **Stage 2B: FLOP-Matched Ordinary Recurrence (`201.5M` tok, `272.19 PF`, strict FP32)** | **Done, Evaluated & X-Rayed** (`5h 04m`, `val = 2.5054`, `GRID = 12.7%`, Quick `grid = 13.8%`) | `runs/probeloop50/stage2b_ctrl_recurrence/ckpt_final.pt` |
| **v2 Dataset for Gecko & Future Models (`shared_shards_v2`)** | **Done & Verified** (`45% prose / 15% science / 30% code / 10% v2 synth`) | `~/Projects/trainingdata/shared_shards_v2/` |

> **Important:** `probeloop50_shards` (`~/Projects/trainingdata/probeloop50_shards`) was kept untouched so Stage 2B matches Stage 2A on identical tokens. Use `shared_shards_v2` only for Gecko and new models.

---

## 2. Full-Run Quantitative Results (Complete: Stage 1 vs. Stage 2A vs. Stage 2B)

### 2.1 Direct `models.probeloop50.eval` Comparison (Exact FLOP Match: `272.04 PF` vs `272.19 PF`)

| Metric | Stage 1 Warm-Start (`1B`, 1-pass) | Stage 2A ProbeLoop-50M (`+200M`, `R=4`) | Stage 2B Ordinary Recurrence (`+201.5M`, `R=8`) | 2A vs. 2B |
| --- | ---: | ---: | ---: | ---: |
| Training wall time & FLOPs | `1h 46m` (`145.9k tok/s`) | `4h 10m` (`272.04 PF`) | `5h 04m` (`272.19 PF`) | FLOP-matched |
| **Eval val loss (`12` batches, `B=2`)** | `2.4873` | **`2.4857`** | `2.5054` | **`-0.0198`** |
| — `prose` | `3.1931` | **`3.1910`** | `3.2124` | **`-0.0214`** |
| — `code` | `1.5663` | **`1.5666`** | `1.5885` | **`-0.0220`** |
| — `synth` | `1.0159` | **`1.0107`** | `1.0143` | **`-0.0035`** |
| **Synth `val_id` EM** | `9.0%` | `11.5%` | **`11.7%`** *(dyck `30%`, ptr `15%`)* | `-0.2 pp` |
| **Synth `val_ood` EM** | `7.5%` | **`10.0%`** | `8.3%` | **`+1.7 pp`** |
| **Pointer-Chasing `GRID` EM** | `5.5%` | **`20.0%`** | `12.7%` | **`+7.3 pp`** |
| **Edit-Sens `base` EM** | `10.5%` | **`23.5%`** | `17.0%` | **`+6.5 pp`** |
| **Edit-Sens `rel` / `irr` / `triple_all`** | `51.5%` / `1.0%` / `0.0%` | `49.5%` / `1.0%` / `0.0%` | `48.3%` / `0.3%` / `0.0%` | *(v1 `graph_edit` self-loop)* |

- **Round-count sweeps (`4`-batch val loss):**
  - Stage 2A (`probe`): `R=1: 2.7310` · **`R=2: 2.6418`** *(best)* · `R=3: 2.6427` · `R=4: 2.6561` · `R=6: 2.7164`
  - Stage 2B (`ctrl_recurrence`): `R=1: 2.8598` · `R=2: 2.6995` · **`R=4: 2.6586`** *(best)* · `R=6: 2.6614` · `R=8: 2.6761`

### 2.2 Frozen 4,096-Token Quick Suite (`data/eval/manifest.json`, Paired Reports on `popos`)

Reports saved at `runs/probeloop50/comparison_quick_{2a_vs_2b,2a_vs_1,2b_vs_1}.json`:

| Quick Metric | Stage 1 Warm-Start | Stage 2A ProbeLoop (`R=4`) | Stage 2B Ord. Recurrence (`R=8`) | 2A − 2B (`95% CI`) |
| --- | ---: | ---: | ---: | --- |
| `loss/prose` | `3.4088` | **`3.4003`** | `3.4187` | **`-0.0184`** (`[-0.0186, -0.0183]`) |
| `loss/code` | `2.0300` | **`2.0328`** | `2.0540` | **`-0.0212`** (`[-0.0264, -0.0161]`) |
| `loss/synth` | `1.0477` | **`1.0390`** | `1.0415` | **`-0.0025`** (`[-0.0032, -0.0018]`) |
| `blimp` accuracy | `92.2%` | **`87.5%`** | `82.8%` | `+4.7 pp` (`[0.0, +9.4]`) |
| `synth` (ID) / `synth/ood` acc | `8.0%` / `8.0%` | **`15.0%`** / **`14.0%`** | `11.0%` / `8.0%` | `+4.0 pp` / `+6.0 pp` |
| `grid` acc / answer loss | `7.5%` / `0.911` | **`21.3%`** / **`0.688`** | `13.8%` / `0.868` | **`+7.5 pp`** / **`-0.180`** (`[-0.215, -0.143]`) |
| `shallow` acc / answer loss | `12.5%` / `0.874` | **`21.9%`** / **`0.569`** | `12.5%` / `0.797` | **`+9.4 pp`** / **`-0.227`** (`[-0.293, -0.160]`) |
| `lambada` answer loss | `2.375` | **`2.362`** | `2.402` | **`-0.039`** (`[-0.074, -0.004]`) |
| `babi` answer loss | `5.260` | **`5.525`** | `5.558` | **`-0.033`** (`[-0.041, -0.023]`) |
| `gym` acc | `8.3%` | `8.3%` | **`10.4%`** | `-2.1 pp` |

- **Deep Model X-Ray (`stage2b_ctrl_recurrence`, step `1538`, `20.2s`):** `0/17,920` dead MLP neurons (`0.0%`), Core Jacobian spectral radius `ρ = 1.980` (`41.5%` expansive, `46.5%` contractive) vs. Stage 2A `ρ = 2.170` (`40.8%` expansive, `50.1%` contractive).

### 2.3 Critical Mechanistic Finding: Why 2A Beat 2B Without Using `s_new`

Per [docs/probeloop50_spec.md](../model_concepts/probeloop50_spec.md): *"Accuracy gains that survive removal of the response signal do not establish that the proposed mechanism helped."*

| Eval Condition (Stage 2A, `R=4`) | Val Loss (`4` batches) | `val_id` EM (`100`) | `pointer_grid` EM (`100`) |
| --- | ---: | ---: | ---: |
| **`normal`** | `2.6561` | `13.0%` | `21.0%` |
| **`scramble_s`** *(scramble signed response `s_new`)* | `2.6564` (**`+0.0003`**) | `11.0%` | **`21.0%`** *(0 drop)* |
| **`zero_u`** *(disable `U` completely)* | `2.7007` (**`+0.0445`**) | **`15.0%`** | **`24.0%`** *(+3 pp higher)* |

**Input-slice attribution on `0.1 * U(concat(u, s_new, s))`** (`drop_*_diff = RMS(U_full - U_with_slice_zeroed)`):

| Round | `rms(0.1 * U)` | Drop `u` | Drop `s_new` | Drop `s` | Ratio (`u / s_new`) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| **R1** | `0.0982` | **`0.0809`** | `0.0187` | `0.0000` | `4.3×` |
| **R2** | `0.1083` | **`0.0671`** | `0.0145` | `0.0314` | `4.6×` |
| **R3** | `0.0388` | **`0.0235`** | `0.0059` | `0.0141` | `4.0×` |
| **R4** | `0.0437` | **`0.0238`** | `0.0063` | `0.0154` | `3.8×` |

**Interpretation (with Stage 2B complete):**
1. **Shorter, better-conditioned recurrence (`R ∈ {2,3,4}`) beat FLOP-matched deeper unrolling (`R ∈ {4,6,8}`):** Stage 2A consistently outperformed Stage 2B across prose (`-0.0184`), code (`-0.0212`), synth (`-0.0025`), BLiMP (`+4.7 pp`), `pointer_grid` (`20.0%` vs `12.7%`; Quick `21.3%` vs `13.8%`), and `shallow` (`21.9%` vs `12.5%`). Stage 2B's 8-round unrolling over-stretched the shared core (`val_loss` degraded from `2.6586` at `R=4` to `2.6761` at `R=8` and BLiMP dropped `-9.4 pp` vs Stage 1).
2. **However, signed probe response `s_new` did not drive Stage 2A's win:** `U` learned to lean `3.8×–4.6×` harder on its `u` input (an extra residual MLP shortcut on `h`), while scrambling `s_new` changed loss by only `+0.0003` nats and had `0.0 pp` impact on `pointer_grid` (`zero_u` actually hit `24.0%`). Per the spec's falsification criterion, the paired finite-difference probe mechanism is **falsified** as the source of the gain, even though 2–4 round cross-attention recurrence with a light residual update clearly outperformed 8-round unrolled recurrence.

---

## 3. Profiling & Hardware Notes (RTX 5070 Ti)

- **CUDA training profiler (`probe`, `B=1, T=4096, R=3`, `301.4 ms/step`, `7.7 GiB` VRAM uncheckpointed):**
  - **55.5%** (`167.3 ms`): FP32 cross-attention (`fmha_cutlassB_f32_sm80` bwd `42.6%` + fwd `12.9%`).
  - **30.1%** (`90.8 ms`): Core GEMMs (`magma_sgemmEx` strict FP32 fwd + `cutlass_s1688` TF32 bwd).
  - **~7.0%** (`~21 ms`): All probe pre/post math + SwiGLU + RMSNorm + RoPE combined.
  - **Kernel conclusion:** Small elementwise custom kernels aren't worthwhile (`<2–3%` max gain); only a custom `sm_120` paired-query FP32 cross-attention kernel would move the needle, and should wait until Stage 2B / architecture direction is decided.
- **Inference latency (`B=1`):**
  - `warmstart` (BF16): `40.0 MiB` KV @ 4K, prefill `2.0 / 5.0 / 10.8 ms` (`512/2048/4096`), decode `1.63 ms/tok`, `431 MiB` peak.
  - `probe` (`R=4`, strict FP32 core): `60.0 MiB` KV @ 4K, prefill `14.3 / 59.6 / 131.8 ms`, decode `3.46 / 3.98 / 8.57 ms/tok` (`256/1024/3840`), `797 MiB` peak.

---

## 4. Next Steps (Commands to Run Tonight)

### 4.1 Launch Stage 2B Overnight (`stage2b_ctrl_recurrence`, `201.5M` tokens, ~4h 15m)
```bash
ssh popos 'cd "$HOME/Projects/hula" && mkdir -p runs/probeloop50/stage2b_ctrl_recurrence && \
  CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$HOME/.local/bin:$PATH \
  nohup uv run python -m models.probeloop50.train \
    --stage ctrl_recurrence \
    --init-from runs/probeloop50/stage1_warmstart/ckpt_final.pt \
    --micro-batch-size 1 --no-grad-checkpoint \
    --log-every 10 --val-every 150 --ckpt-every 500 \
  > runs/probeloop50/stage2b_ctrl_recurrence/train.log 2>&1 < /dev/null &'
```

### 4.2 Evaluate Stage 2B After Completion
```bash
ssh popos 'cd "$HOME/Projects/hula" && \
  CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$HOME/.local/bin:$PATH \
  uv run python -m models.probeloop50.eval \
    --ckpt runs/probeloop50/stage2b_ctrl_recurrence/ckpt_final.pt \
    --data-dir ~/Projects/trainingdata/probeloop50_shards \
    --synth-eval-dir ~/Projects/trainingdata/probeloop50_synth/eval \
    --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
    --val-batches 12 --max-em 200 --round-sweep 2,4,6,8,12'
```

### 4.3 Optional Frozen `mid` Suite Comparison (Stage 2A vs. Stage 2B vs. Stage 1)
```bash
ssh popos 'cd "$HOME/Projects/hula" && \
  uv run python -m models.probeloop50.eval --ckpt runs/probeloop50/stage2a_probeloop50/ckpt_final.pt --suite mid && \
  uv run python -m models.probeloop50.eval --ckpt runs/probeloop50/stage2b_ctrl_recurrence/ckpt_final.pt --suite mid'
```

---

## 5. Ready for Gecko & Future Models (`shared_shards_v2`)

Built and verified on `popos` at `~/Projects/trainingdata/shared_shards_v2/` (documented in [docs/guides/text_training_data_format.md](../guides/text_training_data_format.md)):
- **`prose` (45%):** `1.20B` train / `5.0M` val (symlinked FineWeb-Edu)
- **`science` (15%, new):** `600M` train (`400M` Proof-Pile-2 `open-web-math` + `200M` `arxiv`) / `5.0M` val (`3M` + `2M`)
- **`code` (30%):** `600M` train / `5.0M` val (symlinked `algebraic-stack`)
- **`synth` (10%, rebuilt v2):** `300M` train / `0.47M` val + `~/Projects/trainingdata/shared_synth_v2/eval/` — all 6 audit issues fixed (equal `11–17%` token share per task, zero `graph_edit` self-loops, natural `state_edit` programs with no last-line leak, uniform `0..999` node IDs, exact `125/253/513/1023` `pointer_grid` lengths).
