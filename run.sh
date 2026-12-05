#!/usr/bin/env bash
# viam-server launches this as the module executable. It builds a venv on first start and again
# whenever requirements-module.txt changes.
set -e
cd "$(dirname "$0")"
VENV=.venv-module
STAMP="$VENV/.requirements.sha"
want=$(sha256sum requirements-module.txt 2>/dev/null | cut -d' ' -f1 || shasum -a 256 requirements-module.txt | cut -d' ' -f1)
if [ ! -x "$VENV/bin/python" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$want" ]; then
  echo "reflex-layer: setting up Python environment (first start takes a minute)" >&2
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r requirements-module.txt
  echo "$want" > "$STAMP"
fi
exec "$VENV/bin/python" main.py "$@"
