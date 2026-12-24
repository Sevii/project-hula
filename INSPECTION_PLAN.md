# Project Hula — Model Inspection & Visualization Suite Plan (`shared/inspection/`)

> **Complement to:** [EVALUATION_PLAN.md](EVALUATION_PLAN.md) (`shared/evaluation/` measures *how well* a model scores; `shared/inspection/` reveals *how it works internally* — dead capacity, loop dynamics, shortcuts, and spectral geometry)
> **Scope:** Model-agnostic across **Loop30**, **ProbeLoop-50M**, **Gecko**, and all future tiny models in `models/`
> **Hardware target:** RTX 5070 Ti (`popos`) — **Quick scan in ~15–25s**, **Deep scan in ~2–3 min**, rendered interactively in `shared/dashboard.py` (zero CDN dependencies) with standalone HTML/PNG export.

---

## 1. Core Design Principles

1. **Same tiny-model advantage, maximized:** At `30M–50M` params (`d = 512–640`, 8 distinct blocks), we can run **exact** diagnostics that are impossible at 70B scale — full per-layer SVDs in `<5 ms`, exact `d × d` core Jacobians $J_F(h)$, full Taylor importance `|act × grad|` across every SwiGLU neuron, and real causal pruning verification in seconds.
2. **First-class loop axis:** Every visualization treats **iteration (`pass 1 → 2` or `round 1 → R`)** as a primary dimension alongside layer depth and token position.
3. **Always pair geometry with causality:** Never report a pretty SVD spectrum or activation norm in isolation — pair dead-neuron detection with **verified pruning (`Δval_loss`)**, pair submodule norms with **input-slice knockouts** (the exact check that caught `U` bypassing `s_new` in ProbeLoop-50M), and pair `SVD(W)` with **`ΔW = W_stage2 − W_stage1`** and **Jacobian $J_F(h)$**.
4. **Zero-coupling architecture:** All analysis lives in `shared/inspection/`, talking to any model through a tiny adapter contract (`shared/inspection/adapter.py`) so adding a new model under `models/<name>/` automatically unlocks the entire X-Ray suite.

---

## 2. Two-Tier Inspection Suite (`quick` vs. `deep`)

| Diagnostic Module | `quick` (~15–25s) | `deep` (~2–3 min) | What Question It Answers |
| --- | --- | --- | --- |
| **1. Logit Lens & Loop Effort** | 12 frozen diagnostic prompts | Same + 32 solved vs. failed multi-hop prompts | Does each loop round actually refine the answer, and *which tokens* use extra rounds? |
| **2. Dead Neurons & Dead Heads** | Activation stats + `|act × grad|` Taylor scores (16 val batches) | Same (32 batches) + **verified pruning curve** (mask bottom `5/10/20/35/50%`) | What fraction of SwiGLU neurons, heads, and controllers are dead, constant, or nullspace? |
| **3. Weight & `ΔW` Spectral Analysis** | Full SVD of all linear weights + `ΔW` (if `--base-ckpt` passed) | Same + OV (`W_v W_o`) & QK (`W_q^T W_k`) per-head spectra | Which layers are still near random Marchenko-Pastur init vs. low-rank collapsed vs. richly trained? |
| **4. Activation PCA & Trajectory Geometry** | Residual covariance rank & step-size decay across rounds (`16` batches) | Same + per-domain (`prose` / `code` / `science` / `synth`) trajectory separation | Does looping expand representation dimensionality or collapse states onto a narrow cone? |
| **5. Core Jacobian Spectrum $J_F(h)$** | Power-iteration top-5 singular values & spectral radius estimate (4 tokens) | **Exact `d × d` `jacrev` eigenvalues** (8 tokens × all rounds) + probe alignment $\cos(u, v_i(J_F))$ | Why does extra looping contract, hold state, or blow up (`ρ(J_F) > 1`)? Are ProbeLoop probes aligned with high-curvature directions? |
| **6. Attention Atlas & Causal Knockouts** | Head `entropy × mean_distance` scatter + cross-round hop tracing (4 prompts) | Full **`n_blocks × n_heads` knockout heatmap** (`Δval_loss` + `Δpointer_grid`) + submodule/slice attribution | Which heads chase pointers across rounds, which are BOS sinks, and are any submodules bypassing their intended signal? |

---

## 3. Exact Methods & Math Per Module

### 3.1 Logit Lens, Loop Effort & Trajectory Geometry (`logit_lens.py`)
- **Stage snapshots:** Capture hidden states $h^{(s)} \in \mathbb{R}^{B \times T \times d}$ at every checkpoint along the forward graph:
  - Loop30: `embed`, `in0`, `in1`, `c0_p1..c3_p1`, `c0_p2..c3_p2`, `out0`, `out1`, `final`.
  - ProbeLoop-50M: `embed`, `in0`, `in1`, `round1..roundR` (plus `core_c0..c3` inside each round), `out0`, `out1`, `final`.
- **Logit lens projection:** At every snapshot $s$, compute $p^{(s)} = \operatorname{softmax}(\text{tok\_emb} \cdot \text{final\_norm}(h^{(s)}))$:
  - Record per-token top-1 token ID, top-1 probability, Shannon entropy $H(p^{(s)}_t)$, and probability of the ground-truth next token $p^{(s)}_t(y_t)$.
  - Record **prediction flip rate** between Pass 1 / Round 1 and the final pass/round.
- **Per-token loop effort:**
  - Residual displacement: $e_t = \|h^{(R)}_t - h^{(1)}_t\|_2 / \max(\|h^{(1)}_t\|_2, 10^{-6})$.
  - Distributional shift: $d_t = D_{\text{KL}}(p^{(R)}_t \,\|\, p^{(1)}_t)$.
  - Step-size contraction curve: $\delta_r = \mathbb{E}_t[\|h^{(r)}_t - h^{(r-1)}_t\|_2 / \|h^{(r-1)}_t\|_2]$ for $r = 1 \dots R$.
- **Frozen 12-prompt diagnostic probe set (`probes.py`):**
  - 2 English prose paragraphs (with rare factual/syntactic tokens), 2 code snippets (Python/Rust with variable copying & bracket closing), 2 `arithmetic`, 3 `pointer_chasing` (`2`, `4`, `8` hops), and 3 `edit_sensitivity` triples (`base`, `relevant`, `irrelevant` from v2 synth).

### 3.2 Dead Neurons, Dead Heads & Verified Pruning (`dead_units.py`)
Because our models use smooth **SwiGLU** (`SiLU(z W_gate) * (z W_up)`) and **GELU** (`P`/`U`), neurons rarely output exact `0.0`. Every SwiGLU hidden neuron $j \in \{0 \dots d_{\text{ff}}-1\}$ (and every bottleneck unit in `P`/`U`) is classified using **four complementary statistics** over validation batches:

1. **Output-weighted contribution norm:**
   $$\text{contrib}_j = \mathbb{E}_t\left[\,|a_j(t)| \cdot \|W_{\text{down}}[:, j]\|_2\,\right]$$
2. **Activation variability & sparsity:** $\mu_j = \mathbb{E}_t[a_j]$, $\sigma_j = \operatorname{std}_t(a_j)$, and $q_{99.9, j} = \text{quantile}_{0.999}(|a_j|)$.
3. **First-order Taylor / Fisher loss importance** (via `backward()` on 16–32 val batches, ~3s):
   $$I_j = \mathbb{E}_{b,t}\left[\,|a_j(b,t) \cdot \nabla_{a_j}\mathcal{L}|\,\right]$$
4. **4-way taxonomy per layer:**
   - **Dead / inert:** $I_j < 0.01 \cdot \text{median}(I)$ **and** $\text{contrib}_j < 0.05 \cdot \text{median}(\text{contrib})$.
   - **Nullspace-active (redundant):** $\text{contrib}_j$ normal, but $I_j < 0.01 \cdot \text{median}(I)$ (fires actively yet doesn't affect loss!).
   - **Constant / bias-like:** $|\mu_j| > 3\,\sigma_j$ and $\sigma_j < 0.05 \cdot \text{median}(\sigma)$.
   - **Sparse specialist *(NOT dead!)*:** low median $|a_j|$, but $q_{99.9, j} > 10 \cdot \text{median}(|a_j|)$ or high $I_j$.

- **Dead attention heads:** Per block $l$ and query head $h$, measure output contribution $\mathbb{E}_t[\|\text{head}_{l,h}(t) W_{o,h}\|_2]$, Taylor importance $I_{l,h}$, mean attention entropy, and fraction of mass on position 0 (`bos_sink_mass`).
- **Verified pruning curve (`deep` tier):** Temporarily zero-mask the lowest-Taylor `{5%, 10%, 20%, 35%, 50%}` of SwiGLU neurons (and separately top-to-bottom dead heads) and re-evaluate `val_loss` + 50-example `pointer_grid` EM. If masking 20% of neurons gives `Δval_loss < 0.005`, that capacity is genuinely dead.

### 3.3 Spectral Decomposition & Dynamical Systems Analysis (`spectral.py`)
1. **Weight & Update Spectra (`SVD(W)` and `SVD(ΔW)`):**
   - For every 2D weight matrix (`wq, wk, wv, wo, w_gate, w_up, w_down`, `tok_emb`, and model-specific `P`/`U`/gates):
     - Normalized singular values $p_i = \sigma_i / \sum_k \sigma_k$ (or squared energy $\sigma_i^2 / \sum \sigma_k^2$).
     - **Roy-Vetterli Effective Rank:** $r_{\text{eff}}(W) = \exp\!\left(-\sum_i p_i \log p_i\right)$ and relative rank $r_{\text{eff}} / \min(m, n)$.
     - **90% / 99% energy rank** (number of singular values needed to capture 90% and 99% of $\|W\|_F^2$).
     - **Condition number** $\sigma_1 / \sigma_{\min}$ and **top-1 energy fraction** $\sigma_1^2 / \|W\|_F^2$ (spots rank-1 collapse).
     - **Random-init baseline check:** Compare against the theoretical Marchenko-Pastur upper edge $\sigma_{\text{MP}} = \sigma_{\text{init}} (\sqrt{m} + \sqrt{n})$ to detect matrices that barely moved from initialization.
   - When `--base-ckpt` is provided (e.g. `stage1_warmstart` → `stage2a_probeloop50` or `stage1_base` → `stage2a_loop30`), run the exact same SVD on **`ΔW = W_stage2 − W_stage1`** to measure the **effective rank of what looping actually learned**.
2. **OV & QK Circuit Spectra (`deep` tier):**
   - For each attention head $(l, h)$, compute SVD of the small `d_model × d_model` low-rank head products $W_{V,h} W_{O,h}$ (OV copying/writing circuit) and $W_{Q,h}^T W_{K,h}$ (QK routing circuit) — fast because each head has rank $\le d_{\text{head}} = 64$.
3. **Activation Covariance PCA Across Rounds:**
   - Collect centered residual activations $H^{(r)} \in \mathbb{R}^{N \times d}$ (`N = 4,096` sampled tokens) after `in1` and after each loop round $r = 1 \dots R$, compute SVD of $H^{(r)}$ → **activation effective rank** and **participation ratio** $(\sum \lambda_i)^2 / \sum \lambda_i^2$.
   - Reveals whether extra rounds expand representational dimensionality or collapse states onto a low-dimensional cone.
4. **Core Jacobian Spectrum $J_F(h)$ *(Looped-Model Signature Diagnostic)*:**
   - For a sampled token position $t$ (holding causal prefix memory `C` fixed), compute the exact $d \times d$ Jacobian of one core pass/round $J_F(h_t) = \frac{\partial F(h_t, C)}{\partial h_t}$ via `torch.func.jacrev` (takes ~20–50 ms per token for `d = 512 / 640`!).
   - Compute:
     - **Complex eigenvalues** $\{\lambda_i\}_{i=1}^d$ and **spectral radius** $\rho(J_F) = \max_i |\lambda_i|$ (plots cleanly on the complex plane against the unit circle $|\lambda| = 1$!).
     - **Fraction of expansive modes** ($|\lambda_i| > 1.05$), **neutral/memory-holding modes** ($0.95 \le |\lambda_i| \le 1.05$), and **contractive modes** ($|\lambda_i| < 0.95$).
     - **Singular values** $\sigma_1 \dots \sigma_d$ of $(J_F(h_t) - I)$ (the residual update operator).
     - **ProbeLoop-specific probe alignment:** cosine similarity between learned probe vector $u_t$ and the top-$k$ right singular vectors of $(J_F(h_t) - I)$, plus **Rayleigh gain** $\| (J_F - I) u_t \| / \sigma_{\text{rms}}(J_F - I)$ — directly measures whether `P` finds high-curvature directions!

### 3.4 Attention Atlas, Cross-Round Hop Tracer & Submodule Attribution (`logit_lens.py` + `dead_units.py`)
- **Head Atlas:** For every `(block, head)` compute `(mean_entropy, mean_attend_distance, bos_sink_frac, self_attend_frac)` across validation prompts.
- **Cross-Round Hop Tracer:** On 4 multi-hop `pointer_chasing` prompts (2 solved, 2 failed), extract attention weights from the final `=` token back onto every edge in the prompt at **Round 1, 2, ..., R** — maps attention mass directly onto `[hop_0_edge, hop_1_edge, ..., hop_k_edge, distractors, query]`!
- **Generalized Bypass / Input-Slice Attribution:** Hookable per-architecture check (for ProbeLoop-50M: `U(u, s_new, s)` slice attribution + `scramble_s` / `zero_u`; for Loop30: 16-gate selectivity + Pass-2 local-mass vs. uniform drowning curve; for future models: custom slice/gate hooks registered on the adapter).

---

## 4. Repository Layout & Dashboard Integration

```text
shared/
├── dashboard.py                    # Add "X-Ray / Inspect" tab reading runs/**/inspect/**/report.json
└── inspection/
    ├── __init__.py
    ├── adapter.py                  # Uniform trace & hook adapter for Loop30, ProbeLoop50, Gecko, future models
    ├── probes.py                   # Frozen 12-prompt multi-domain diagnostic probe set
    ├── dead_units.py               # SwiGLU/controller/head dead-unit classifier, Taylor scores, verified pruning curve
    ├── spectral.py                 # SVD(W), SVD(ΔW), OV/QK spectra, activation PCA, exact core Jacobian J_F(h)
    ├── logit_lens.py               # Layer/round logit lens, per-token loop effort, head atlas, cross-round hop tracer
    ├── html_export.py              # Self-contained offline report.html + clean PNG/SVG chart export
    └── runner.py                   # CLI entrypoint: uv run python -m shared.inspection.runner
```

### CLI Ergonomics
```bash
# Quick X-Ray (~20s on RTX 5070 Ti) — works on ANY model checkpoint automatically
uv run python -m shared.inspection.runner \
  --ckpt runs/probeloop50/stage2a_probeloop50/ckpt_final.pt \
  --base-ckpt runs/probeloop50/stage1_warmstart/ckpt_final.pt \
  --data-dir ~/Projects/trainingdata/probeloop50_shards \
  --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --tier quick

# Deep X-Ray (~2-3 min: adds exact jacrev Jacobian spectrum, verified pruning curve, head knockout heatmap)
uv run python -m shared.inspection.runner \
  --ckpt runs/probeloop50/stage2a_probeloop50/ckpt_final.pt \
  --base-ckpt runs/probeloop50/stage1_warmstart/ckpt_final.pt \
  --data-dir ~/Projects/trainingdata/probeloop50_shards \
  --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --tier deep --export-html
```

### Interactive Dashboard Views (`shared/dashboard.py` → New **X-Ray** Tab)
All rendered with zero-dependency Canvas/SVG in the existing dark-mode UI (with a **Download PNG** button on every card for clean screenshots):
1. **Logit-Lens & Loop-Effort Explorer:** Prompt selector → token-highlighted text (colored by loop effort / KL shift / gate / `RMS(d)`) + interactive `token × layer/round` heatmap with hover tooltips showing top-3 predicted tokens and `P(target)`.
2. **Dead Capacity & Pruning Panel:** Per-block stacked bar (`active` / `sparse` / `constant` / `nullspace` / `dead`) for SwiGLU neurons and attention heads + verified `Δval_loss vs. % pruned` curve.
3. **Spectral & Jacobian Dynamical Panel:** Effective-rank bar chart (`W` & `ΔW` vs. Marchenko-Pastur init line), activation PCA dimensionality across rounds, and the **Complex-Plane Eigenvalue Plot of $J_F(h)$** with the unit circle $|\lambda| = 1$ overlaid.
4. **Attention Head Atlas & Multi-Hop Tracer:** `entropy × distance` scatter of all heads, `block × head` knockout heatmap, and a **Round 1 → R Hop-Attention Matrix** (`round × hop_edge`) showing whether attention actually hops along pointer chains.
5. **Model Diff Mode:** Pick any two inspected checkpoints (`Loop30 Stage 2A` vs `Stage 2B`, `ProbeLoop-50M Stage 2A` vs `Stage 2B`, or `ProbeLoop-50M` vs `Gecko`) to overlay dead-neuron rates, Jacobian spectral radii, and logit-lens convergence side by side.

---

## 5. Phased Implementation Roadmap

### Phase 0 — Adapter & Frozen Probe Set (~1 hr)
- Build `shared/inspection/adapter.py` supporting `loop30` and `probeloop50` via `models.load_model_from_ckpt` (unified `trace_forward`, `iter_swiglu_layers`, `iter_attention_blocks`, `core_step_fn` for Jacobian, and optional model-specific attribution hooks).
- Build `shared/inspection/probes.py` (12 frozen multi-domain prompts with token/edge annotations).
- Add fast CPU unit tests (`tests/test_inspection.py`) verifying the adapter works identically on tiny `Loop30Transformer` and `ProbeLoop50Transformer`.

### Phase 1 — Dead Units & Spectral / Jacobian Engine (~2 hr)
- Implement `shared/inspection/dead_units.py` (SwiGLU output-weighted contribution, variance/kurtosis, Taylor `|act × grad|`, dead heads, verified pruning curve).
- Implement `shared/inspection/spectral.py` (`SVD(W)`, `SVD(ΔW)`, effective rank, Marchenko-Pastur ratio, activation PCA across rounds, and exact `torch.func.jacrev` core Jacobian eigenvalues + ProbeLoop probe-to-Jacobian alignment).
- Unit-test on tiny models (verify pruning a manually zeroed neuron gives `0.0` Taylor score and `Δloss = 0`, verify `jacrev` on a linear core recovers exact eigenvalues).

### Phase 2 — Logit Lens, Attention Atlas, Hop Tracer & CLI Runner (~1.5–2 hr)
- Implement `shared/inspection/logit_lens.py` (per-layer/round logit lens, KL loop effort, head atlas, cross-round pointer-hop attention matrix, head knockout grid).
- Implement `shared/inspection/runner.py` writing compact `runs/<arch>/<run>/inspect/<step>/<tier>/report.json`.
- Test end-to-end on `popos` against our existing `Loop30` (`stage1_base`, `stage2a_v02_*`) and `ProbeLoop-50M` (`stage1_warmstart`, `stage2a_probeloop50`) checkpoints!

### Phase 3 — Dashboard "X-Ray" Tab & Standalone HTML/PNG Export (~2 hr)
- Add `/api/inspect/<run>` endpoint and the interactive **X-Ray** tab to [shared/dashboard.py](shared/dashboard.py) + standalone `html_export.py` with one-click PNG export on each chart.
- Run a side-by-side X-Ray comparison across **Loop30** and **ProbeLoop-50M** (and Stage 2B once it finishes overnight) and document findings.
