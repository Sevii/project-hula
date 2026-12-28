#!/usr/bin/env bash
# Reproducible local CPU pilot. Each stage can also be run as a hula-q job.
set -euo pipefail
stage=${1:-all}
root=${PILOT_DIR:-runs/research_pilots/hive_k32}
worker=${SAE_PYTHON:-outputs/sae-env/bin/python}
native=${HULA_PYTHON:-.venv/bin/python}
ckpt=${HIVE_CHECKPOINT:-runs/mantis_hive/mantis_hive_continue_1b_h100_v1/ckpt_final_ema.pt}
tokenizer=${HIVE_TOKENIZER:-data/lua_sft/tokenizer.json}
docs=(data/sft_reviewed_v9/{assistant_sft,lua_sft}/candidates_1000/records.jsonl)
mkdir -p "$root"

capture_split() {
    local split=$1 budget=$2 sites=$3 result
    shift 3
    result=$("$native" -m shared.inspection.research.capture --threads 4 --ckpt "$ckpt" \
        --tokenizer "$tokenizer" --output "$root" --sites "$sites" --split "$split" \
        --max-tokens "$budget" --documents "${docs[@]}" "$@")
    printf '%s\n' "$result" | tail -1 > "$root/$split.path"
}

case "$stage" in
    all)
        for part in capture train evaluate index; do bash "$0" "$part"; done ;;
    capture)
        capture_split train 32768 coda.resid_post --no-text
        for split in val test discovery; do
            capture_split "$split" 3072 coda.mlp_hidden,coda.resid_post
        done ;;
    train)
        "$worker" -m shared.inspection.sae.train "$(cat "$root/train.path")" \
            --output "$root/dictionary" --k 32 --width 1024 --batch 256 \
            --lr 0.001 --steps 512 --save-every 256 ;;
    evaluate)
        "$worker" -m shared.inspection.sae.index index "$(cat "$root/val.path")" \
            --model "$root/dictionary/model" --evaluate "$ckpt" ;;
    index)
        "$worker" -m shared.inspection.sae.index index "$(cat "$root/discovery.path")" \
            --model "$root/dictionary/model" --discovery "$(cat "$root/discovery.path")" \
            --test "$(cat "$root/test.path")" | tee "$root/index.path.tmp"
        mv "$root/index.path.tmp" "$root/index.path" ;;
    *) echo "Choose capture, train, evaluate, index or all" >&2; exit 2 ;;
esac
