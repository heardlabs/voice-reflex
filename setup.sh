#!/usr/bin/env bash
# One-shot setup for the listener. Works on Debian/Ubuntu (e.g. the robot's computer) and macOS.
# Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ "$(uname)" = "Darwin" ]; then
  echo "== macOS: no system packages needed (sounddevice ships its own PortAudio) =="
  if ! $PY -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "Need Python 3.10+. Install it with:  brew install python@3.12   then re-run:  PYTHON=python3.12 ./setup.sh"
    exit 1
  fi
else
  echo "== Linux system packages (needs sudo) =="
  if command -v sudo >/dev/null && command -v apt-get >/dev/null; then
    sudo apt-get update -qq || true
    sudo apt-get install -y -qq python3-venv python3-dev portaudio19-dev alsa-utils || true
    sudo usermod -aG audio "$USER" || true
  fi
fi

echo "== python venv =="
$PY -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "== pre-download Whisper models (so the first run isn't a 1-minute stall) =="
python - <<'PY'
from faster_whisper import WhisperModel
for m in ["tiny.en", "base.en"]:
    WhisperModel(m, device="cpu", compute_type="int8"); print("whisper", m, "ok")
PY

[ -f vars.env ] || cp vars.env.example vars.env
echo
echo "Audio inputs:"; python reflex_run.py --list-devices || true
echo
echo "Next: edit vars.env (Viam address + API key, MIC_DEVICE from the list above), then:"
echo "  set -a; source vars.env; set +a; . .venv/bin/activate"
echo "  python reflex_run.py --dry"
