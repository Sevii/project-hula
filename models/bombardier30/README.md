# Bombardier-30M (`bombardier30`)

**Test-Time Contrastive Energy-Gradient Loop (`29,522,744` exact parameters, `12.00 MiB` BF16 KV cache).**

Bombardier-30M pairs a fast `R_warm = 2` Trapdoor-24M proposal generator with a contrastively supervised, spectral-normed **`4.69M`-parameter Energy Critic `E_psi(h, K_mem, V_mem) >= 0`**. Inside the loop (`R_grad ∈ {4, 6, 8}`, OOD stretch `12, 16`), the transition operator IS **preconditioned Riemannian gradient descent `-eta_r P(h_r) ∇_h E_psi(h_r, ctx)` on the unit RMS sphere**.

## Architecture & Parameter Ledger (`29,522,744` params)

- **Proposal Generator (`24,833,704` params):** `Trapdoor24` donor (`12.00 MiB` BF16 KV cache @ `B=1, T=2,048`, exact `R = 0` prefill), run for `R_warm = 2` burrow steps -> `post_anchor` -> Coda SwiGLU -> unit-RMS `h_0` in tied-`tok_emb` space.
- **`2`-Layer Spectral-Normed Energy Critic (`4,196,480` params):** Two untied verification blocks querying `(K_mem, V_mem)` with smooth SwiGLU (`f = 1,024`) and double-backward-safe `SDPBackend.MATH`.
- **Quadratic Energy Head (`65,536` params):** `W_energy [128, 512]` emitting `E_psi(h) = 0.5 * ||W_energy c_2(h)||_2^2 >= 0`.
- **Riemannian Preconditioner (`66,064` params):** `W_p1 [64, 512]`, `W_p2 [512, 64] + b_p [512]`, and `16` per-step `log_eta` step sizes.
- **Tangent & Anchor Bridge (`360,960` params):** `W_tangent [512, 512]` (`init = I + N(0, 0.005)`) + `SyncAnchor (98,816)`.

## Wave-4 Bindings & Loss

- **Post-Coda Energy Descent:** Places `h_r` directly in tied-`tok_emb` target basin space (`h_pos = sg(RMS(tok_emb[y_gold]))`).
- **VRAM Hygiene:** `max_forward_batch_size = 1` sub-batching, `N_sup <= 512` supervised positions per row (prioritizing `role == 2` answer tokens), and truncated `create_graph=True` on the final `2` inner steps.
- **Three-Part Loss:** `L = L_ce + 0.20 * L_contrast + 0.05 * L_monotone`.
- **Test-Time Best-of-`K` Restarts (`predict_best_of_k()`):** Forks `K = 4` jittered seeds around `h_0`, runs `R_grad` descent steps in parallel, and selects `argmin_k E_psi(h_R^{(k)}, ctx)` with zero external verifier.

## Zero-Training Kill-Switches

- `grad_mode="flip_sign"` — runs `+eta_r` gradient ascent instead of `-eta_r` descent.
- `grad_mode="random_direction"` — replaces `∇_h E_psi` with norm-matched Gaussian noise.

## Quick Commands

```bash
# CPU invariant & parity gate
.venv/bin/python -m scripts.check_bombardier30

# Unit & training recovery tests
.venv/bin/pytest -v models/bombardier30/tests/

# GPU preflight & 100M pilot via hula-q
hula-q submit queues/bombardier30_preflight.yaml
hula-q submit queues/bombardier30_pilot_100m.yaml
```
