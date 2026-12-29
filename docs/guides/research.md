# Research dashboard

Start the existing Hula server at the repository root with `.venv/bin/python -m shared.dashboard --runs-dir runs --host 127.0.0.1 --port 8791`. Open [Research](http://127.0.0.1:8791/research). The server reads captures and feature indexes without loading weights. It never trains or downloads models on a page request. Old X-Ray reports remain available at `/xray`.

## Try an investigation

1. Choose the Mantis-Hive diagnostic capture and search for `code_py`. Select a token, then rank neurons by **Magnitude at token**. Click a row to pin that neuron. The table uses the matching positions across all selected prompts. The prompt dropdown changes the displayed context.
2. Shift-click another token to restrict the statistics to that range. Use arrow keys and Enter on the heatmap. The color scale adapts to the visible tile. Hover or focus to read the actual value. Blank-looking pieces may be whitespace or a continuation byte.
3. Select a distribution bin to narrow the example lists. The gray bars count the entire capture and teal bars count the current selection. Clear the bin or range to widen the selection. CSV includes the filtered unit ranking and PNG saves the current plot.
4. Switch to **SAE features**. Select a dictionary, enter a feature ID or search its hypothesis, then compare with a second feature from either dictionary on those exact positions. Firing overlap is the intersection divided by the union of nonzero positions. A dash indicates undefined correlation, overlap or incompatible decoder coordinates.
5. Copy the link to reopen the investigation on a server with the same artifacts. The link contains filter text. Avoid sharing sensitive queries or exposing the dashboard publicly.

## Generate captures

Only use trusted checkpoints. Hula loads the checkpoint's training state. The tokenizer must match the checkpoint. Use this command for the local 12-prompt diagnostic capture.

```bash
run=runs/mantis_hive/mantis_hive_continue_1b_h100_v1
.venv/bin/python -m shared.inspection.research.capture \
  --ckpt "$run/ckpt_final_ema.pt" --tokenizer data/lua_sft/tokenizer.json \
  --threads 4 --sites all
```

The command prints a directory under `<run>/research/<step>/<capture_id>`. Use `--cycles` to override supported evaluation depths and `--sites` for a comma-separated subset. A capture defaults to CPU. For a CUDA host set `--device cuda`. The sites come from [the hook registry](../../shared/inspection/research/sites.py).

| Architecture | Measurements |
| --- | --- |
| Mantis-Hive | Prelude, Sync and Coda pre-projection MLP neurons, plus the post-Coda residual before normalization. Coda runs once per forward pass. Compare separate captures for different cycle counts. |
| Loop30 | Input, output and repeated core MLP neurons, with separate calls per pass. |
| ProbeLoop-50M | MLP neurons by round, separating positive and negative branches in paired modes. |

The latter two models also expose `final.resid_pre_norm`. Select a repeated core site with multiple captured invocations to enable the rounds view. Other model types and routed experts need additional hooks.

For custom data pass `--documents file.jsonl [more.jsonl ...]` and `--split train|val|discovery|test`. Each row needs `text`, `prompt` or `messages` with string content. Optional fields include `id` and `domain`. The sampler hashes trimmed document text into 70/10/10/10 partitions before selecting seeded document prefixes. It ignores any existing split labels. Use a corpus reserved for this purpose. This controls exact text overlap across SAE splits, without guaranteeing independence of related templates or the base model's training data.

Interactive captures are limited to 8,192 tokens. Training requires an explicit `--output` and writes a separate memory-mapped training matrix. Use `--no-text` to omit display text. Token IDs remain decodable. Keep sensitive data private. Never place checkpoints or private data under the static directory.

## Reproduce a small SAE pilot

SAELens uses its own environment to keep Hula's tokenizer pin intact. The [pilot script](../../scripts/research_pilot.sh) uses the local checkpoint above and reviewed v9 Lua and assistant records. Use a fresh `PILOT_DIR` for every new experiment. The four stages can also be run separately by replacing `all` with `capture`, `train`, `evaluate` or `index`.

```bash
uv venv --python 3.12 outputs/sae-env
uv pip install --python outputs/sae-env/bin/python -r shared/inspection/sae/requirements.txt
bash scripts/research_pilot.sh all
```

Skip the first two commands when the environment already exists. The default output is `runs/research_pilots/hive_k32`. The example workflow indexes the discovery split. The [queue manifest](../../queues/examples/research_pilot.yaml) runs the same stages as dependent CPU jobs. For snapshot jobs install the separate worker at `runs/sae-env` on the queue host and check input availability there. Verify the manifest with `uv run hula-q submit queues/examples/research_pilot.yaml --dry-run` before scheduling.

To train another dictionary, resume a checkpoint, score it, or add its features to a capture, use the worker directly.

```bash
pilot=runs/research_pilots/hive_k32
worker=outputs/sae-env/bin/python
"$worker" -m shared.inspection.sae.train "$(cat "$pilot/train.path")" \
  --output "$pilot/k16" --width 1024 --k 16 --batch 256 --lr 0.001 --steps 512
"$worker" -m shared.inspection.sae.index index "$(cat "$pilot/val.path")" \
  --model "$pilot/k16/model" --evaluate "$run/ckpt_final_ema.pt"
"$worker" -m shared.inspection.sae.index index "$(cat "$pilot/discovery.path")" \
  --model "$pilot/k16/model" --discovery "$(cat "$pilot/discovery.path")"
```

For resume use the same training options with `--resume "$pilot/k16/step-256"` and a fresh output. Validation on final pre-normalization residuals compares reconstruction error and next-token loss against the training-mean replacement. Both must improve to publish a locally trained dictionary. For a chosen dictionary, use the test capture with `--evaluate` for a final measurement. Add `--test "$(cat "$pilot/test.path")"` alongside `--discovery` at index time to score the token hypotheses.

### Pretrained dictionaries and review

```bash
outputs/sae-env/bin/python -m shared.inspection.sae.index fetch \
  --release gpt2-small-res-jb --sae-id blocks.0.hook_resid_pre \
  --output outputs/gpt2-import
```

This example downloads a GPT-2 dictionary and checks local reload. It has no compatible Hive site. The worker records the release, SAE ID and file hashes. For a compatible external SAE pass a verified `--signature` JSON file when fetching. Use the fields defined in [signature](../../shared/inspection/research/artifacts.py). Local SAELens directories require `cfg.json`, `sae_weights.safetensors` and `provenance.json` containing that signature and the SHA-256 digests under `config` and `weights`. Encoding requires compatible model, checkpoint, tokenizer, mode, depth, site, width and raw inputs. Unverified imports remain available for metadata inspection.

Automatic explanations propose a single token ID that predicts a positive activation. The discovery rule maximizes F1 among tokens with at least three hits. Precision, recall and the overall firing rate use separate test documents. The UI marks a rule tested only with at least five predicted and five actual positives. Review counterexamples before assigning meaning. These are associations, without causal attribution. To add human hypotheses when building a fresh index, use `--annotations notes.json` with an array of records containing `unit`, `author`, `version`, `label` and `evidence` row IDs. Human annotations are displayed as unverified. Published indexes are immutable.

## Local pilot results

The nine-cycle Hive EMA experiment used 32,768 unique training positions, four passes, batch size 256, learning rate 0.001 and 1,024 features on the 512-dimensional Coda residual. The original demonstration used 4,096 discovery tokens. The shorter example script uses 3,072. Validation and test each used 3,072 tokens. Loss excludes document boundaries.

| Split | TopK | Variance explained vs. training mean | Original loss | Reconstructed loss | Mean replacement | Never active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 16 | 65.5% | 2.404 | 3.611 | 9.200 | 769 |
| Validation | 32 | 73.0% | 2.404 | 3.101 | 9.200 | 567 |
| Test | 32 | 73.2% | 2.812 | 3.494 | 9.211 | 574 |

TopK-32 had the lower validation loss. Both pilots lost predictive information. A feature that did not fire on this sample may fire on other inputs. This pilot is smaller than the proposed million-position experiment.

Run `.venv/bin/python -m pytest tests/test_research.py tests/test_inspection.py tests/test_dashboard.py tests/test_queue.py` and `outputs/sae-env/bin/python -m pytest tests/test_research.py` to include the optional training and resume check.
