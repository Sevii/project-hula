#!/usr/bin/env bash
set -euo pipefail

# Sync project source code to popos:~/Projects/hula (excluding local venvs, rust target, runs, secrets)
rsync -avh --delete \
  --exclude '.venv/' \
  --exclude 'target/' \
  --exclude 'runs/' \
  --exclude 'uv.lock' \
  --exclude 'Cargo.lock' \
  --exclude 'data/eval/manifest.json' \
  --exclude 'data/eval/quick_mid_*.json' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude 'secrets.env' \
  --exclude '.env*' \
  --exclude '.DS_Store' \
  --exclude 'data_build/out/' \
  --exclude 'data_build/out_lua/' \
  ./ popos:~/Projects/hula/
