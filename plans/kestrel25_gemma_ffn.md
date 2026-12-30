# Kestrel-25M with Gemma base feed-forward weights

[Completed results](../docs/results/kestrel25_gemma_ffn.md) · [CPU check](https://modal.com/apps/nicksledgian/main/ap-JaCmwb2XsnMh7SEnmShvD0) · [Training on one H100](https://modal.com/apps/nicksledgian/main/ap-FrLBtvts36CWzhyL7r9jLb) · [Embedding-only baseline](../docs/results/kestrel25_gemma_base_width.md)

Do projected Gemma feed-forward networks (FFNs) improve on initializing only Kestrel's embeddings? Compare the aligned two-block graft with a shuffled control to see whether the FFNs have to line up with the embedding coordinates.

## Runs

All five models start from seed 1729 with all 25,210,552 weights trainable. Each follows the same 1,984 updates over 100,007,936 positions. Only the last three arms need new training.

| ID | Initialization | Donor-derived entries | Share |
|---|---|---:|---:|
| S | Archived scratch | 0 | 0% |
| G512 | Archived Gemma embeddings | 3,431,424 | 13.61% |
| GP | G512 plus Prelude FFN | 5,004,288 | 19.85% |
| GPS | GP plus Sync FFN | 6,577,152 | 26.09% |
| GPSs | G512 plus both FFNs with shuffled residual coordinates | 6,577,152 | 26.09% |

Kestrel reuses the same Sync block four times. We count its parameters once. Every FFN arm has the original G512 embeddings on the same 6,702 token rows. All attention weights, specialist networks, routers, norms and recurrent components retain their seeded initialization. Fresh optimizers train each model from step zero.

## Projection and control

1. Use the [pinned Gemma 4 E2B base checkpoint](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53). Reproduce the archived embedding projection and retain its 1,536 by 512 PCA basis. Map text layers 0 and 1 to Prelude and Sync respectively. This mapping is a hypothesis.
2. Probe each Gemma FFN in isolation with the matched, RMS-normalized embeddings. The same 5,365 tokens fit the projection, rank channels and calibrate outputs. The other 1,337 tokens are for diagnostics. These probes approximate the inputs to an FFN without running Gemma's contextual layers.
3. Rank the 6,144 channels by mean squared gated activation times squared length of the projected output column. Keep the best 1,024 channels together in gate, up and down. Project the gate and up inputs through the shared PCA basis. Initialize the output matrix from the matching projected down columns.
4. Fit a ridge correction to the down matrix to predict the isolated Gemma GELU-gated outputs from Kestrel's narrower SiLU-gated activations. Scale the target to the root mean square (RMS) of the initial output on fit tokens. The penalty is 0.1 times the mean diagonal of the feature Gram matrix. Match each final matrix to the seeded Kestrel matrix's RMS in double precision.
5. For GPSs, apply one fixed permutation with no fixed points to the 512 input columns of gate and up and the 512 output rows of down in both FFNs. This preserves all matrix values, singular values and internal neuron pairings. It changes how the two blocks interact with the unpermuted embeddings and the rest of the network. A consistent permutation of the 1,024 intermediate units alone would leave the function unchanged.

## Reading the results

Use raw final bits per byte (BPB) at 12 cycles on 135 documents, weighted validation loss, domain BPB and 600 Lua execution pairs. Check all 15 data cursors and depth measurements. Use 10,000 paired resamples of whole documents within domain or pairs within Lua family. Intervals refer to held-out examples at a single training seed.

For a longer test, require an aligned arm to beat G512 on both aggregate scores, with the paired 95% BPB interval favoring the graft, no domain over 1% worse and no wholly negative Lua interval. If both pass, choose the lower final BPB. Separately compare GPS with GP for the incremental effect of Sync and GPS with GPSs for evidence of alignment. Better results relative to scratch alone cannot establish that adding FFNs helped. Equal training budgets cannot quantify training savings.

## Reproduction

Reuse the [Gemma base cache](kestrel25_gemma_base_width.md#reproduce-from-the-repository-root) and the archived 100M reference Lua files. The [stager](../scripts/stage_kestrel_ffn.py) verifies all donor range hashes, previous token IDs and the original projected table. The [worker](../scripts/kestrel_ffn.py) verifies reference weights and training schedules against the [archive](../docs/audits/kestrel25_gemma_base_width_v1.json). The [launcher](../scripts/modal_kestrel_width.py) runs exactly the three FFN arms with a 55-minute worker limit and no automatic retries.

```sh
cache=outputs/spectral_graft/gemma_e2b_433813a
url=https://huggingface.co/google/gemma-4-E2B/resolve/433813a669639fd7eaa83155828e9000ed357d53
curl -fL "$url/config.json" -o "$cache/config.json"
curl -fL -r 6119921946-6176545049 --max-filesize 56623104 "$url/model.safetensors" -o "$cache/layer0.mlp.bf16"
curl -fL -r 6192290076-6248913179 --max-filesize 56623104 "$url/model.safetensors" -o "$cache/layer1.mlp.bf16"
bin="$PWD/.venv/bin"
controls="$cache/controls"
mkdir -p "$controls/100M/G512"
for file in reference_lua.json 100M/G512/lua.json; do
  "$bin/modal" volume get hula-kestrel25-gemma-base "30e70f3988ce4f7a82cf00cbc8869e14/$file" "$controls/$file"
done
stage=$("$bin/python" -B -m scripts.stage_kestrel_ffn "$cache" "$controls")
cd "$stage"
"$bin/modal" run scripts/modal_kestrel_width.py --check-only
# This command starts another billable batch.
"$bin/modal" run --detach scripts/modal_kestrel_width.py
```

To inspect the existing batch, use the following command from the repository root.

```sh
.venv/bin/modal volume get hula-kestrel25-gemma-ffn 32ff749a127e4df3bb4b0a1a4c1bd14d/status.json -
```
