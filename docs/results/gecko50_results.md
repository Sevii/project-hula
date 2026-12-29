# Gecko-50M — Full Pretraining & FLOP-Matched Control Results

> **Last updated:** 24 Dec 2026
> **Architecture & Spec:** [models/gecko50/README.md](../../models/gecko50/README.md)
> **Hardware:** `popos` — RTX 5070 Ti (16 GB VRAM, `sm_120`, CUDA 13.2), Ryzen 9 9950X
> **Queue ID:** `20261224_102322_gecko-only` (5/5 jobs succeeded, 0 failures, `3h 55m` total)

---

## 1. Run Summary

| Run | Mode | Params | Tokens | Steps | Cumulative FLOPs | Wall Time | Throughput | Peak VRAM | Location on `popos` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`gecko50_1B`** | `gecko50` (1→1/2→2 loop) | `49.16M` | `1.000B` | `15,259` | **`426.0 PF`** | `1h 53m 34s` | `124.3k tok/s` (`65.1 TF`) | `3.87 GiB` | `runs/gecko50/gecko50_1B/ckpt_final.pt` |
| **`ctrl_nonlooped_1303M`** | `ctrl_nonlooped` (1-pass) | `49.16M` | `1.303B` | `19,878` | **`425.2 PF`** | `1h 51m 07s` | `199.2k tok/s` (`65.0 TF`) | `2.74 GiB` | `runs/gecko50/ctrl_nonlooped_1303M/ckpt_final.pt` |

- Exact parameter match (`49,162,880` params) and exact training FLOP match (`426.0 PF` vs `425.2 PF`, within `0.2%`).

---

## 2. FLOP-Matched Head-to-Head (`models.gecko50.eval`)

### 2.1 Five-Domain Validation Loss

| Domain | `gecko50_1B` (`p=1`) | `gecko50_1B` (`p=2`, primary) | `gecko50_1B` (`p=3`, extrap) | `ctrl_nonlooped_1303M` (`p=1`) | `gecko (p=2) - ctrl` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Overall `val_loss`** | `2.7527` | `2.7118` | `2.7330` | **`2.6809`** | `+0.0309` |
| `prose` | `3.4009` | `3.3527` | `3.3779` | **`3.3097`** | `+0.0431` |
| `code` | `1.4604` | `1.4301` | `1.4504` | **`1.4004`** | `+0.0297` |
| `lua` | `1.4165` | `1.3903` | `1.4175` | **`1.3493`** | `+0.0410` |
| `math_synth` | `2.8321` | `2.7892` | `2.8132` | **`2.7513`** | `+0.0380` |
| `prontoqa` | `2.1051` | `2.0854` | **`2.0647`** | `2.1813` | **`-0.0958`** |

### 2.2 Reasoning & Algorithmic Benchmarks

| Benchmark | `gecko50_1B` (`p=1`) | `gecko50_1B` (`p=2`) | `gecko50_1B` (`p=3`) | `ctrl_nonlooped_1303M` (`p=1`) |
| --- | ---: | ---: | ---: | ---: |
| **PrOntoQA `dev` — direct pair** *(prompt)* | **`5.0%`** *(51.0%)* | `1.0%` *(46.0%)* | `2.0%` *(49.0%)* | `2.0%` *(50.0%)* |
| **PrOntoQA `dev` — reason pair** *(prompt)* | **`99.0%`** *(99.5%)* | `98.0%` *(99.0%)* | `98.0%` *(99.0%)* | `92.0%` *(96.0%)* |
| **PrOntoQA `test_in_range` — direct pair** *(prompt)* | `4.0%` *(48.5%)* | **`5.0%`** *(50.0%)* | `0.0%` *(50.0%)* | `0.0%` *(25.0%)* |
| **PrOntoQA `test_in_range` — reason pair** *(prompt)* | `3.0%` | `9.0%` *(47.0%)* | `10.0%` *(47.5%)* | **`14.0%`** *(51.0%)* |
| **PrOntoQA `test_depth` (4–5 hop) — reason pair** | `3.0%` | `0.0%` | `0.0%` | **`5.0%`** |
| **Synth `val_id.jsonl` EM** *(194 ex)* | `12.9%` | `14.4%` | `12.4%` | **`17.5%`** |
| — `dyck_counter` | `32.5%` | `32.5%` | `25.0%` | **`40.0%`** |
| — `perm_s5` | `10.0%` | **`17.5%`** | `10.0%` | `15.0%` |
| — `pointer_chasing` | `20.6%` | **`23.5%`** | **`23.5%`** | `20.6%` |
| — `var_tracking` / `arithmetic` | `2.5%` / `0.0%` | `0.0%` / `0.0%` | `2.5%` / `0.0%` | **`12.5%`** / `0.0%` |
| **Synth `val_ood.jsonl` EM** *(183 ex)* | **`10.4%`** | `9.8%` | `9.8%` | `9.8%` |
| **Synth `pointer_grid.jsonl` EM** *(150 ex)* | `18.0%` | `16.0%` | `13.3%` | **`18.7%`** |

---

## 3. Token-Matched vs. FLOP-Matched Trajectory

Comparing validation checkpoints across `metrics.jsonl` separates **token efficiency** from **FLOP efficiency**:

| Tokens Seen | `gecko50_1B` (`val` / `prose` / `code` / `lua` / `pqa`) | `ctrl_nonlooped` (`val` / `prose` / `code` / `lua` / `pqa`) | Winner (same tokens) |
| ---: | --- | --- | --- |
| `~250M` | `3.0495` (`3.743` / `1.741` / `1.749` / `1.998`) | `3.0401` (`3.739` / `1.741` / `1.746` / `1.887`) | Tie *(ctrl lower `pqa`)* |
| `~508M` | **`2.8429`** (**`3.510`** / **`1.552`** / **`1.530`** / `1.984`) | `2.8458` (`3.520` / `1.560` / `1.538` / `1.869`) | **Gecko** on prose/code/lua/math (`-0.011`) |
| `~754M` | **`2.7524`** (**`3.406`** / **`1.470`** / **`1.433`** / `1.991`) | `2.7561` (`3.419` / `1.483` / `1.442` / `1.864`) | **Gecko** on prose/code/lua/math (`-0.012`) |
| `~1,000M` | `2.7118` (`3.353` / `1.430` / `1.390` / `2.085`) | **`2.7035`** (**`3.348`** / **`1.429`** / **`1.382`** / `2.008`) | **Control** *(even before LR cooldown)* |
| `1,303M` *(FLOP match)* | — | **`2.6809`** (**`3.310`** / **`1.400`** / **`1.349`** / `2.181`) | **Control** (`-0.0309` FLOP-matched) |

---

## 4. Scientific Conclusions

1. **Plain 2-pass weight-tied looping (`gecko50`) is NOT FLOP-competitive with +30% more tokens at 50M scale:**
   - Within `gecko50_1B` itself, Pass 2 genuinely helps over Pass 1 (`val_loss` `2.7527 → 2.7118`, `-0.0410` nats; `val_id` `12.9% → 14.4%`; `PrOntoQA/test_in_range` reason `3.0% → 9.0%`, and `10.0%` at `p=3`).
   - However, when the exact same `425 PF` training FLOP budget is instead spent training the identical `49.16M` 8-layer non-looped model for `+303M` more tokens (`1.303B` vs `1.000B`), **`ctrl_nonlooped_1303M` beats `gecko50_1B` across overall LM loss (`2.6809` vs `2.7118`), `val_id` synth (`17.5%` vs `14.4%`), `pointer_grid` (`18.7%` vs `16.0%`), and unseen-ontology `PrOntoQA/test_in_range` (`14.0%` vs `9.0%`) and `test_depth` (`5.0%` vs `0.0%`)** — while also running `1.6×` faster at inference with `43%` smaller KV cache (`20 MiB` vs `35 MiB`).
2. **Why `gecko50_1B` led at `500M–750M` tokens but lost ground at `900M–1,000M`:**
   - During the `50/50` 1-pass/2-pass phase (`100M–900M`), Gecko slightly led the control at matched token counts on prose, code, Lua, and math (`-0.011` to `-0.012` nats), with a modest `p2 - p1` gap (`-0.015`).
   - Switching to pure 2-pass at `900M` during final LR decay widened `p2 - p1` to `-0.041` largely by degrading Pass 1 (`2.7527`), while Pass 2 plateaued at `2.7118` — suggesting that completely undifferentiated weight tying (zero per-pass norms, zero pass embeddings, zero residual gating) runs out of representational headroom once the model approaches convergence.
3. **PrOntoQA mix overfit in both runs:**
   - `val_loss_prontoqa` bottomed out around `260M` tokens (`1.74` ctrl / `1.96` gecko) and climbed steadily to `2.18` / `2.09` by the end (`6.25%` of `1B+` tokens repeatedly cycled over the training ontology), producing `92–99%` on `dev` vs `9–14%` on unseen-ontology `test_in_range` and `0–5%` on `<|direct|>` mode. Future pretraining mixes should lower PrOntoQA share (~`1–2%`) or increase ontology diversity.
