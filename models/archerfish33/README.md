# Archerfish-33M (`archerfish33`)

**Latent SMC Particle Fork-and-Prune Tournament (`32,308,929` exact parameters, `12.00 MiB` BF16 KV cache).**

Archerfish-33M replaces additive 4-lane `mHC` with **Sequential Monte Carlo (SMC) latent tree search**: each active token evolves **`P = 8` competing world particles**, scores every particle's factual consistency against the read-only Latch `(K_mem, V_mem)` every 2 steps (`r = 2, 4, ... < R`), prunes the bottom 4 contradicted particles, forks the top 4 winners into `(+delta_fork, -delta_fork)` children, and applies cross-particle repulsion so siblings explore distinct branches.

## Architecture & Parameter Ledger (`32,308,929` params)

- **Front End, Burrow Attn & Coda (`11,769,216` params):** Trapdoor-24M donor (`Emb` + `Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`, fixed `12.00 MiB` KV cache, exact `R = 0` prefill) + `BurrowAttn (525,376)` + token-wise `Coda(1,280) (1,967,104)`.
- **Orthogonal Particle Seeder (`8,192` params):** QR-orthogonalized `P_offsets [8, 512]` (`RMS = 0.25`) + input gate `W_seed_gain [8, 512]`.
- **Shared `48`-Expert Particle Core (`19,415,552` params):** `Exp_256(E=48, S=1, top_k=2)` + `SyncAnchor`.
- **Cross-Particle Repulsion (`328,192` params):** `repel_norm [512]`, rank-64 `W_qk_repel [128, 512]`, `W_v_repel [512, 512]`.
- **Latch Evidence Fitness Scorer (`524,609` params):** `W_q_fit [512, 512]`, `Q_fit_norm [64]`, `W_fit1 [256, 1024]`, `W_fit2 [1, 256] + b_fit [1]`.
- **Orthogonal Fork Generator (`263,168` params):** `fork_norm [512]`, `W_fork1 [256, 512]`, `W_fork2 [512, 256]`, `exit_norm [512]`.

## Wave-4 Pretraining Bindings

- **Sequential Soft-Masking STE Top-4:** Replaces static `rank_bias_4x8` with sequential without-replacement top-4 selection (exact hard top-4 in forward, smooth sequential softmax gradients in backward).
- **Chunked `P*T x T` Causal Latch Attention:** `q_chunk_tokens = 256` keeps transient attention masks bounded while preserving strict causal + intra-doc isolation across all `P = 8` particles.
- **Gated Winner-Take-All Diversity Loss (`0.05 * min_p CE`):** Capped to `N_act <= 2,048` active tokens per microbatch (prioritizing `role == 2` answer tokens); selects winning particles under `no_grad()` and backpropagates only through the single winning particle per token.

## Zero-Training Kill-Switches

- `smc_mode="no_prune_uniform"` — disables top-4 pruning/forking and uses uniform `1/8` exit weights.
- `smc_mode="single_particle"` — initializes all 8 particles identically with zero fork split and zero repulsion (`P = 1` FLOP-matched trajectory control).

## Quick Commands

```bash
# CPU invariant & parity gate
.venv/bin/python -m scripts.check_archerfish33

# Unit & training recovery tests
.venv/bin/pytest -v models/archerfish33/tests/

# GPU preflight & 100M pilot via hula-q
hula-q submit queues/archerfish33_preflight.yaml
hula-q submit queues/archerfish33_pilot_100m.yaml
```
