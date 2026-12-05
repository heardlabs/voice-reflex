"""Every knob in one place. Override any of them with environment variables
(put them in vars.env, then `set -a; source vars.env; set +a`)."""
from __future__ import annotations

import os


def _s(name, default=""):
    return os.environ.get(name, default)


def _f(name, default):
    return float(os.environ.get(name, default))


def _i(name, default):
    return int(os.environ.get(name, default))


# --- Viam connection (machine page -> CONNECT tab -> Python SDK) ---
VIAM_ADDRESS = _s("VIAM_ADDRESS")
VIAM_API_KEY = _s("VIAM_API_KEY")
VIAM_API_KEY_ID = _s("VIAM_API_KEY_ID")

# The real arm driver (any Viam arm component). The reflex layer always keeps a
# direct line to it so STOP never depends on anything else.
ARM_NAME = _s("ARM_NAME", "arm")
# Optional: the guarded-arm component from this module. If set, slow/correct go through it.
GUARDED_ARM_NAME = _s("GUARDED_ARM_NAME", "")

# --- Speeds ---
BASE_JOINT_SPEED_DEG_S = _f("BASE_JOINT_SPEED_DEG_S", 60)   # what "100%" means for joint moves
BASE_TCP_SPEED_MM_S = _f("BASE_TCP_SPEED_MM_S", 150)        # what "100%" means for Cartesian moves
MIN_SPEED_SCALE = _f("MIN_SPEED_SCALE", 0.1)
# Voice commands other than STOP are only obeyed from short utterances, so bystander chatter
# ("can you go down and hit the table?", "I added stop and continue") doesn't move the arm.
MAX_COMMAND_WORDS = _i("MAX_COMMAND_WORDS", 6)
SLOW_FACTOR = _f("SLOW_FACTOR", 0.5)                        # "slower" multiplies speed by this

# --- Corrections ---
NUDGE_MM = _f("NUDGE_MM", 30)            # "a bit"
SMALL_NUDGE_MM = _f("SMALL_NUDGE_MM", 15)  # "a tiny bit", "a touch"
BIG_NUDGE_MM = _f("BIG_NUDGE_MM", 80)    # "a lot"
MAX_NUDGE_MM = _f("MAX_NUDGE_MM", 150)   # hard cap on any single spoken correction
MAX_OFFSET_MM = _f("MAX_OFFSET_MM", 200)  # hard cap on the accumulated bias
# How spoken directions map to the arm base frame. Stand where the demo audience stands,
# say "left a bit", and flip signs here if it goes the wrong way.
# Format: word=axis with sign, comma separated.
DIRECTION_MAP = _s("DIRECTION_MAP", "left=+y,right=-y,forward=+x,back=-x,up=+z,down=-z")
# Apply accumulated corrections as an offset to every Cartesian target a policy sends
# through the guarded arm (1), or only nudge the arm once (0).
BIAS_POSE_TARGETS = _s("BIAS_POSE_TARGETS", "1") == "1"

# Wrist rotation ("rotate left 20 degrees"): turns the last joint. Flip ROTATE_SIGN if "clockwise" goes
# the wrong way.
ROTATE_DEG = _f("ROTATE_DEG", 15)
MAX_ROTATE_DEG = _f("MAX_ROTATE_DEG", 90)
ROTATE_SIGN = _f("ROTATE_SIGN", 1)
# Allowed tool box in the arm base frame, mm: "xmin,xmax,ymin,ymax,zmin,zmax" (empty = no limit).
# Spoken nudges and "go to" are clamped into it; a Cartesian move through the guarded arm that ends
# outside it is refused. Joint-space moves are not checked.
WORKSPACE_BOX = _s("WORKSPACE_BOX", "")
# Saved poses ("remember this as pick", "go to pick", "go home"). Default: LOG_DIR/poses.json.
POSES_FILE = _s("POSES_FILE", "")

# --- Voice command options ---
# If set (e.g. "robot"), every command except STOP must start with it: "robot, left 2 cm".
COMMAND_PREFIX = _s("COMMAND_PREFIX", "")
# Your own phrases: "phrase=>what it means;..." e.g. "nudge it=>a bit;park=>go home;cut=>stop".
# An alias that maps to a stop word also works on the fast stop path.
ALIASES = _s("ALIASES", "")

# --- Optional talk-back (listener service with a "speaker" attribute) ---
TTS_ENGINE = _s("TTS_ENGINE", "auto")        # auto (piper, then espeak-ng) | piper | espeak | none
PIPER_VOICE = _s("PIPER_VOICE", os.path.expanduser("~/.local/share/piper/en_US-lessac-medium.onnx"))
TTS_VOLUME = _f("TTS_VOLUME", 0.9)
SPEAKER_RATE = _i("SPEAKER_RATE", 48000)
SPEAKER_CHANNELS = _i("SPEAKER_CHANNELS", 2)
LEAD_SILENCE_S = _f("LEAD_SILENCE_S", 0.35)  # USB speakers swallow the start of each clip
TALK_IGNORED = _s("TALK_IGNORED", "0") == "1"  # say "Sorry?" for speech that wasn't a command
# While the robot talks the mic is muted, so it can't command itself. A barge-in louder than the
# robot's own bleed (someone saying "stop" close to the mic) still gets through; the level adapts.
ECHO_GUARD = _s("ECHO_GUARD", "1") == "1"
ECHO_BARGE_RMS = _f("ECHO_BARGE_RMS", 2500)
ECHO_BARGE_X = _f("ECHO_BARGE_X", 2.5)
ECHO_BARGE_MAX = _f("ECHO_BARGE_MAX", 9000)
ECHO_TAIL_S = _f("ECHO_TAIL_S", 0.5)

# --- Stop enforcement ---
HOLD_WATCHDOG_HZ = _f("HOLD_WATCHDOG_HZ", 20)   # while held, re-stop the raw arm if anything moves it

# --- Audio ---
MIC_DEVICE = _s("MIC_DEVICE") or None          # index or name substring, e.g. "USB"; empty = system default
SAMPLE_RATE = 16000
FRAME_MS = 30
VAD_AGGRESSIVENESS = _i("VAD_AGGRESSIVENESS", 2)
SPEECH_START_MS = _i("SPEECH_START_MS", 120)
SPEECH_END_MS = _i("SPEECH_END_MS", 500)
PARTIAL_EVERY_MS = _i("PARTIAL_EVERY_MS", 150)  # how often the stop spotter looks at new audio
SPOT_WINDOW_S = _f("SPOT_WINDOW_S", 1.2)        # how much recent audio the stop spotter transcribes
# "keyword": only stop words stop the arm.  "yield": the arm holds the moment anyone starts talking,
# and resumes on its own if what they said was not a command (fastest, but chatty rooms trigger it).
BARGE_IN = _s("BARGE_IN", "keyword")

# --- Speech recognition ---
WHISPER_MODEL = _s("WHISPER_MODEL", "base.en")            # full utterances (corrections)
SPOTTER_WHISPER_MODEL = _s("SPOTTER_WHISPER_MODEL", "tiny.en")  # partials, for fast stop
WHISPER_THREADS = _i("WHISPER_THREADS", 4)

# --- Optional LLM for free-form corrections. Never used for stop. ---
# none | http (any OpenAI-compatible endpoint) | command (any CLI) | anthropic | claude-cli. See llm.py.
LLM_BACKEND = _s("LLM_BACKEND", "none")
LLM_MODEL = _s("LLM_MODEL", "")          # required for http; optional for anthropic / claude-cli
LLM_URL = _s("LLM_URL", "")              # http: base URL, e.g. http://localhost:11434/v1
LLM_API_KEY = _s("LLM_API_KEY", "")      # http: bearer token, if the endpoint needs one
LLM_COMMAND = _s("LLM_COMMAND", "")      # command: e.g. "ollama run llama3.2"
LLM_TIMEOUT_S = _f("LLM_TIMEOUT_S", 20)

LOG_DIR = _s("REFLEX_LOG_DIR", os.path.expanduser("~/reflex-logs"))


# --- Module attributes -------------------------------------------------------------------------
# In the Viam module, every knob above can also be set as a config attribute in snake_case
# (e.g. "max_command_words": 4, "direction_map": "left=-y,..."). Attributes override the environment.
_FIXED = {"SAMPLE_RATE", "FRAME_MS", "VIAM_ADDRESS", "VIAM_API_KEY", "VIAM_API_KEY_ID"}
_ALIASES = {"log_dir": "LOG_DIR"}


def knobs() -> dict:
    """Every attribute name the module accepts, with its current value."""
    g = globals()
    return {k.lower(): g[k] for k in g if k.isupper() and k not in _FIXED}


def apply(attrs: dict) -> list[str]:
    """Set knobs from a module config. Returns the attribute names it did not recognize."""
    g = globals()
    unknown = []
    for key, val in attrs.items():
        name = _ALIASES.get(key, key.upper())
        if name in _FIXED or name not in g or not name.isupper():
            unknown.append(key)
            continue
        cur = g[name]
        if isinstance(cur, bool):
            val = val if isinstance(val, bool) else str(val).lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            val = int(val)
        elif isinstance(cur, float):
            val = float(val)
        elif val is not None:
            val = str(val)
        g[name] = val
    return unknown
