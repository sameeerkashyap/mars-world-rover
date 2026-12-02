#!/usr/bin/env bash
set -euo pipefail
[[ "${TRAINING_RUN_ID:-}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$ ]] || { echo 'Invalid TRAINING_RUN_ID'; exit 1; }
mkdir -p /data/runs/"$TRAINING_RUN_ID"
exec 9>/data/training.lock
flock -n 9 || { echo 'Another trainer is using this data volume'; exit 1; }
exec > >(tee -a /data/runs/"$TRAINING_RUN_ID"/console.log) 2>&1
exec python -u /app/deploy/coolify-training/train.py
