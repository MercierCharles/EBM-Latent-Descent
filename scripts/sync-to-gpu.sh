#!/usr/bin/env sh
# Sync this repository to a remote GPU host over SSH/rsync.
# Set GPU_HOST to the target (e.g. user@host, or an ~/.ssh/config alias).
set -eu

REMOTE="${GPU_HOST:?Set GPU_HOST to your remote GPU host (user@host or an SSH alias)}"
REMOTE_DIR="${GPU_REMOTE_DIR:-~/Prog/latent-posttrain}"
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"

ssh "$REMOTE" "mkdir -p $REMOTE_DIR"
rsync -az --delete \
  --exclude '.venv/' \
  --exclude '.git/' \
  --exclude 'runs/' \
  --exclude 'data/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  "$REPO_ROOT/" "$REMOTE:$REMOTE_DIR/"

echo "Synced $REPO_ROOT -> $REMOTE:$REMOTE_DIR"
