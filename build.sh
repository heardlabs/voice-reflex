#!/usr/bin/env bash
# Packs the module for the Viam registry: source + run.sh. viam-server unpacks it and runs run.sh,
# which creates the venv on first start (needs pip access; Whisper models download on first listen).
set -euo pipefail
cd "$(dirname "$0")"
rm -f module.tar.gz
tar czf module.tar.gz --exclude='__pycache__' --exclude='*.pyc' \
  meta.json run.sh main.py requirements-module.txt reflex README.md LICENSE
echo "built $(pwd)/module.tar.gz"
