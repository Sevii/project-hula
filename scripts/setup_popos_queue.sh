#!/usr/bin/env bash
# Idempotent setup script for pueue + hula-dashboard user services on popos.
#
# Usage (from Mac):
#   ssh popos 'bash -s' < scripts/setup_popos_queue.sh
#   ssh popos 'bash -s -- --skip-dashboard-start' < scripts/setup_popos_queue.sh
#
# Usage (directly on popos):
#   bash scripts/setup_popos_queue.sh
set -euo pipefail

SKIP_DASHBOARD_START=0
HULA_DIR="${HULA_DIR:-$HOME/Projects/hula}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8787}"
PUEUE_VERSION="${PUEUE_VERSION:-v4.0.1}"

for arg in "$@"; do
  case "$arg" in
    --skip-dashboard-start) SKIP_DASHBOARD_START=1 ;;
    -h|--help)
      echo "Usage: $0 [--skip-dashboard-start]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user" "$HULA_DIR/runs/queue/meta" "$HOME/Projects/hula_snapshots"

install_pueue() {
  if command -v pueue >/dev/null 2>&1 && command -v pueued >/dev/null 2>&1; then
    echo "[ok] pueue already installed: $(pueue --version)"
    return 0
  fi

  arch="$(uname -m)"
  if [[ "$arch" == "x86_64" ]]; then
    echo "[info] Installing pueue ${PUEUE_VERSION} static binaries into ~/.local/bin..."
    base_url="https://github.com/Nukesor/pueue/releases/download/${PUEUE_VERSION}"
    curl -fsSL "${base_url}/pueue-x86_64-unknown-linux-musl" -o "$HOME/.local/bin/pueue"
    curl -fsSL "${base_url}/pueued-x86_64-unknown-linux-musl" -o "$HOME/.local/bin/pueued"
    chmod +x "$HOME/.local/bin/pueue" "$HOME/.local/bin/pueued"
    echo "[ok] Installed: $(pueue --version)"
    return 0
  fi

  if command -v cargo >/dev/null 2>&1; then
    echo "[info] Building pueue via cargo install..."
    cargo install pueue --locked
    echo "[ok] Installed: $(pueue --version)"
    return 0
  fi

  echo "[error] Could not install pueue automatically for arch=${arch}." >&2
  exit 1
}

install_pueue

PUEUED_BIN="$(command -v pueued)"
PUEUE_BIN="$(command -v pueue)"
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"

echo "[info] Enabling systemd user linger for $USER..."
if loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q "Linger=yes"; then
  echo "[ok] Linger already enabled."
else
  loginctl enable-linger "$USER" || echo "[warn] Could not enable linger automatically; run: sudo loginctl enable-linger $USER"
fi

cat > "$HOME/.config/systemd/user/pueued.service" <<EOF
[Unit]
Description=Pueue Daemon - Project Hula Job Queue
After=default.target

[Service]
Type=simple
Restart=on-failure
RestartSec=2
Environment=PATH=%h/.local/bin:%h/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=${PUEUED_BIN} -vv

[Install]
WantedBy=default.target
EOF

cat > "$HOME/.config/systemd/user/hula-dashboard.service" <<EOF
[Unit]
Description=Project Hula Mission Control & Queue Dashboard
After=pueued.service
Wants=pueued.service

[Service]
Type=simple
WorkingDirectory=${HULA_DIR}
Restart=on-failure
RestartSec=3
Environment=PATH=%h/.local/bin:%h/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONUNBUFFERED=1
ExecStart=${UV_BIN} run --no-sync python -m shared.dashboard --runs-dir runs --host 127.0.0.1 --port ${DASHBOARD_PORT}

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now pueued.service

# Wait briefly for pueued socket to be ready
for _ in $(seq 1 20); do
  if "$PUEUE_BIN" status >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

echo "[info] Configuring pueue resource groups (gpu=1, cpu=2)..."
"$PUEUE_BIN" group add gpu 2>/dev/null || true
"$PUEUE_BIN" group add cpu 2>/dev/null || true
"$PUEUE_BIN" parallel 1 -g gpu
"$PUEUE_BIN" parallel 2 -g cpu
echo "[ok] pueue groups:"
"$PUEUE_BIN" group

port_in_use() {
  ss -tln 2>/dev/null | grep -q ":${DASHBOARD_PORT} " || lsof -iTCP:"${DASHBOARD_PORT}" -sTCP:LISTEN >/dev/null 2>&1
}

if [[ "$SKIP_DASHBOARD_START" -eq 1 ]]; then
  echo "[info] --skip-dashboard-start set; hula-dashboard.service written & enabled (not started)."
  systemctl --user enable hula-dashboard.service >/dev/null 2>&1 || true
elif systemctl --user is-active --quiet hula-dashboard.service; then
  echo "[ok] hula-dashboard.service is already active (restart when ready: systemctl --user restart hula-dashboard.service)."
elif port_in_use; then
  echo "[warn] Port ${DASHBOARD_PORT} is already in use by an existing process (likely manual nohup dashboard)."
  echo "       Skipping hula-dashboard.service start to avoid disruption."
  echo "       At cutover: stop the old dashboard process, then run:"
  echo "         systemctl --user enable --now hula-dashboard.service"
  systemctl --user enable hula-dashboard.service >/dev/null 2>&1 || true
else
  systemctl --user enable --now hula-dashboard.service
  echo "[ok] hula-dashboard.service started on 127.0.0.1:${DASHBOARD_PORT}."
fi

echo ""
echo "[done] popos queue foundation ready."
echo "       pueued:         $(systemctl --user is-active pueued.service || true)"
echo "       hula-dashboard: $(systemctl --user is-active hula-dashboard.service || true)"
