"""Spoken text -> reflex intents, with no network and no LLM.

Two entry points:
  * `spot_stop(text)`  - the hot path. A plain keyword check, safe to run on half-finished
                         partial transcripts many times a second.
  * `parse(text)`      - the full rules grammar for finished utterances: stop, resume, slower,
                         faster, "N percent", directional nudges with amounts, undo, reset.
                         Returns [] if nothing matched (the caller may then ask the optional LLM).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config as C

STOP_PHRASES = (
    "stop", "freeze", "halt", "hold on", "hold it", "hold up", "pause", "wait", "whoa", "woah",
    "no no", "abort", "emergency", "don't move", "do not move", "stay there", "stay still",
)
# Bare "start" is deliberately NOT here: Whisper sometimes hears "stop" as "start".
RESUME_PHRASES = (
    "continue", "go on", "keep going", "carry on", "resume", "go ahead", "proceed", "you can go",
    "okay go", "ok go", "go again", "let's go", "unpause", "as you were",
)
# No "start ..." phrases at all: Whisper heard "Stop moving" as "I start moving" and released the arm.
NEGATED_STOP = ("don't stop", "do not stop", "dont stop", "never stop", "no need to stop")

SLOW_RE = re.compile(r"\b(slow(er)?( it)?( down)?|careful(ly)?|gentl[ey]|gently|easy|take it easy|not so fast|too fast)\b")
FAST_RE = re.compile(r"\b(fast(er)?|speed (it )?up|quicker|hurry( up)?|too slow)\b")
NORMAL_SPEED_RE = re.compile(r"\b(normal|full|regular|original) speed\b")
PERCENT_RE = re.compile(r"\b(\d{1,3})\s*(percent|%)\b")
HALF_RE = re.compile(r"\bhalf speed\b")
QUARTER_RE = re.compile(r"\bquarter speed\b")
UNDO_RE = re.compile(r"\b(undo( that)?|go back( to where you were)?|put it back|other way)\b")
RESET_RE = re.compile(r"\b(reset|clear|forget)( (the|all|your))? (correction|corrections|offset|offsets|adjustments?)\b")
A_BIT_SPEED_RE = re.compile(r"\b(a (little|bit|tad|touch)( bit)?|slightly|little) (slower|faster|quicker)\b")
MUCH_SPEED_RE = re.compile(r"\b(much|way|a lot|lots|really) (slower|faster|quicker)\b")
STATUS_RE = re.compile(r"\b(what are you doing|what's happening|status( report)?|where are you|how are you set)\b")
SAVE_RE = re.compile(r"\b(remember|save|mark|call) (this|here|this pose|this position|this spot|the pose|it)"
                     r"( as| spot as)? (the )?(?P<name>[a-z0-9]+)( pose| position| spot)?\s*$")
GOTO_RE = re.compile(r"\b(go|move|return|head|come|back)( back)? (to (the |your )?(?P<n1>[a-z0-9]+)|(?P<n2>home))"
                     r"( pose| position| spot)?\s*$")
OPEN_RE = re.compile(r"\b(open( up)?( the| your)?( gripper| hand| claws?| fingers)?|let (it )?go|release( it)?|drop it)\b")
CLOSE_RE = re.compile(r"\b(close( the| your)?( gripper| hand| claws?| fingers)?|grab( it)?|grip( it)?|grasp( it)?|pick it up)\b")
ROTATE_RE = re.compile(r"\b(rotate|turn|twist|spin)\b")
CW_RE = re.compile(r"\b(clockwise|cw|right)\b")
CCW_RE = re.compile(r"\b(counter ?clockwise|anti ?clockwise|ccw|left)\b")
MORE_RE = re.compile(r"^(a (bit|little|tad) )?(more|again|further|keep going that way|same again)$")

DIRECTION_WORDS = {
    "left": "left", "right": "right",
    "forward": "forward", "forwards": "forward", "ahead": "forward", "away": "forward",
    "back": "back", "backward": "back", "backwards": "back", "closer": "back", "toward me": "back",
    "towards me": "back",
    "up": "up", "higher": "up", "raise": "up", "lift": "up",
    "down": "down", "lower": "down", "drop": "down",
}
OPPOSITE = {"left": "right", "right": "left", "forward": "back", "back": "forward", "up": "down", "down": "up"}

NUMBER_WORDS = {
    "zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "half a": 0.5, "half": 0.5, "a couple": 2, "couple": 2, "a few": 3, "few": 3,
}
UNIT_MM = {
    "mm": 1, "millimeter": 1, "millimeters": 1, "millimetre": 1, "millimetres": 1, "mil": 1, "mils": 1,
    "cm": 10, "centimeter": 10, "centimeters": 10, "centimetre": 10, "centimetres": 10, "centi": 10,
    "inch": 25.4, "inches": 25.4, "in": 25.4,
}
_num_pat = r"(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True)) + r")"
_unit_pat = "(" + "|".join(sorted(map(re.escape, UNIT_MM), key=len, reverse=True)) + r")\b"
AMOUNT_RE = re.compile(_num_pat + r"\s*" + _unit_pat)
DEG_RE = re.compile(_num_pat + r"\s*(degrees?|deg)\b")
QUARTER_TURN_RE = re.compile(r"\b(quarter turn|90 degrees)\b")
BARE_UNIT_RE = re.compile(r"\b(centimeters?|centimetres?|cm|millimeters?|millimetres?|mm|inch(?:es)?)\b")
TINY_RE = re.compile(r"\b(tiny|teeny|touch|smidge|hair|little bit|tad|slightly|just a little)\b")
BIG_RE = re.compile(r"\b(a lot|lots|way|much|a long way|far)\b")


@dataclass
class Intent:
    kind: str  # stop | resume | speed_mul | speed_set | nudge | undo | reset | rotate | gripper | goto | save_pose | status
    value: float = 0.0              # speed factor / scale
    delta: tuple = (0.0, 0.0, 0.0)  # nudge in arm base frame, mm
    text: str = ""
    source: str = "rules"           # rules | llm | key
    extra: dict = field(default_factory=dict)

    def __repr__(self):
        if self.kind == "nudge":
            return f"Intent(nudge {tuple(round(d) for d in self.delta)} mm)"
        if self.kind in ("speed_mul", "speed_set"):
            return f"Intent({self.kind} {self.value:g})"
        if self.kind == "rotate":
            return f"Intent(rotate {self.value:g} deg)"
        if self.kind == "gripper":
            return f"Intent(gripper {'open' if self.value else 'close'})"
        if self.kind in ("goto", "save_pose"):
            return f"Intent({self.kind} {self.extra.get('name')})"
        return f"Intent({self.kind})"


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9%.' ]+", " ", t)
    t = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "


def _has(t: str, phrases) -> bool:
    return any(f" {p} " in t for p in phrases)


def _aliases() -> list[tuple[str, str]]:
    out = []
    for item in C.ALIASES.split(";"):
        if "=>" in item:
            a, b = item.split("=>", 1)
            if a.strip():
                out.append((normalize(a).strip(), normalize(b).strip()))
    return sorted(out, key=lambda ab: -len(ab[0]))


def apply_aliases(t: str) -> str:
    for a, b in _aliases():
        t = t.replace(f" {a} ", f" {b} ")
    return t


def spot_stop(text: str) -> bool:
    """True if `text` (possibly a partial transcript) contains a stop word. No LLM, no parsing."""
    t = apply_aliases(normalize(text))
    if _has(t, NEGATED_STOP):
        return False
    return _has(t, STOP_PHRASES)


def parse_direction_map(spec: str | None = None) -> dict[str, tuple]:
    spec = spec or C.DIRECTION_MAP
    axes = {"x": 0, "y": 1, "z": 2}
    out = {}
    for item in spec.split(","):
        word, ax = item.strip().split("=")
        sign = -1.0 if ax.strip().startswith("-") else 1.0
        v = [0.0, 0.0, 0.0]
        v[axes[ax.strip().lstrip("+-")]] = sign
        out[word.strip()] = tuple(v)
    return out


def _amount_mm(t: str) -> float:
    m = AMOUNT_RE.search(t)
    if m:
        n = m.group(1)
        num = float(n) if re.match(r"\d", n) else float(NUMBER_WORDS[n])
        return num * UNIT_MM[m.group(2)]
    m = BARE_UNIT_RE.search(t)
    if m:                       # "a centimeter", or Whisper's "to the centimeter" for "two centimeters"
        return UNIT_MM[m.group(1)] * (2 if re.search(r"\b(to|too) (the )?" + re.escape(m.group(1)), t) else 1)
    if TINY_RE.search(t):
        return C.SMALL_NUDGE_MM
    if BIG_RE.search(t):
        return C.BIG_NUDGE_MM
    return C.NUDGE_MM


def _directions(t: str) -> list[str]:
    """Direction words in order of appearance, with 'too far left' style phrases inverted."""
    found = []
    for word, d in sorted(DIRECTION_WORDS.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(rf"\b{re.escape(word)}\b", t):
            if any(a <= m.start() < b for a, b, _ in found):
                continue
            before = t[max(0, m.start() - 22):m.start()]
            inverted = bool(re.search(r"\btoo( far)?( to the| to)?\s*$", before))
            found.append((m.start(), m.end(), OPPOSITE[d] if inverted else d))
    found.sort()
    # "hold on" / "go back" etc. are not directions
    if re.search(r"\b(go back to where|put it back)\b", t):
        found = [f for f in found if f[2] != "back"]
    return [d for _, _, d in found]


def parse(text: str, last_nudge: tuple | None = None, require_prefix: bool = True) -> list[Intent]:
    t = apply_aliases(normalize(text))
    out: list[Intent] = []
    if not t.strip():
        return out
    if spot_stop(t):
        out.append(Intent("stop", text=text))
    if C.COMMAND_PREFIX and require_prefix:
        pre = normalize(C.COMMAND_PREFIX)
        i = t.find(pre)
        if i < 0:
            return out          # no wake word: only a stop counts
        t = " " + t[i + len(pre):].lstrip()
    if len(t.split()) > C.MAX_COMMAND_WORDS:
        return out              # long utterance = conversation: only a stop word counts
    if out and out[0].kind == "stop":
        pass                    # stop wins: "stop ... continue" in one breath stays stopped
    elif _has(t, RESUME_PHRASES) or _has(t, NEGATED_STOP):
        out.append(Intent("resume", text=text))

    if HALF_RE.search(t):
        out.append(Intent("speed_set", value=0.5, text=text))
    elif QUARTER_RE.search(t):
        out.append(Intent("speed_set", value=0.25, text=text))
    elif m := PERCENT_RE.search(t):
        out.append(Intent("speed_set", value=int(m.group(1)) / 100.0, text=text))
    elif NORMAL_SPEED_RE.search(t):
        out.append(Intent("speed_set", value=1.0, text=text))
    elif m := A_BIT_SPEED_RE.search(t):
        f = C.SLOW_FACTOR ** 0.5
        out.append(Intent("speed_mul", value=f if m.group(4) == "slower" else 1.0 / f, text=text))
    elif m := MUCH_SPEED_RE.search(t):
        f = C.SLOW_FACTOR ** 2
        out.append(Intent("speed_mul", value=f if m.group(2) == "slower" else 1.0 / f, text=text))
    elif SLOW_RE.search(t):
        out.append(Intent("speed_mul", value=C.SLOW_FACTOR, text=text))
    elif FAST_RE.search(t):
        out.append(Intent("speed_mul", value=1.0 / C.SLOW_FACTOR, text=text))

    if RESET_RE.search(t):
        out.append(Intent("reset", text=text))
    elif UNDO_RE.search(t):
        out.append(Intent("undo", text=text))
    else:
        td = t
        if out and out[0].kind == "stop":
            # Only directions said AFTER the stop word count: "stop, left a bit" nudges, but
            # "right, stop" (or a misheard "nice, stop") just stops.
            last = max(t.rfind(f" {p} ") for p in STOP_PHRASES)
            if last >= 0:
                td = " " + t[last:]
        # Strip phrases whose words would otherwise read as directions ("slow down", "hold up").
        for rx in (SLOW_RE, FAST_RE, NORMAL_SPEED_RE):
            td = rx.sub(" ", td)
        for p in STOP_PHRASES + RESUME_PHRASES:
            td = td.replace(f" {p} ", "  ")
        td = re.sub(r"\btoo far\b", "too", td)
        if other := _other_command(td, text):
            out.append(other)
            return out
        dirs = _directions(td)
        if dirs:
            dmap = parse_direction_map()
            amt = min(_amount_mm(td), C.MAX_NUDGE_MM)
            delta = [0.0, 0.0, 0.0]
            for d in dirs:
                for i, s in enumerate(dmap[d]):
                    delta[i] += s * amt
            out.append(Intent("nudge", delta=tuple(delta), text=text))
        elif last_nudge and MORE_RE.match(t.strip()):
            out.append(Intent("nudge", delta=tuple(last_nudge), text=text))
    return out


def _rotate_deg(t: str) -> float:
    if QUARTER_TURN_RE.search(t):
        deg = 90.0
    elif m := DEG_RE.search(t):
        n = m.group(1)
        deg = float(n) if re.match(r"\d", n) else float(NUMBER_WORDS[n])
    elif TINY_RE.search(t):
        deg = C.ROTATE_DEG / 3
    elif BIG_RE.search(t):
        deg = C.ROTATE_DEG * 3
    else:
        deg = C.ROTATE_DEG
    return min(deg, C.MAX_ROTATE_DEG)


def _other_command(td: str, text: str) -> Intent | None:
    """Commands that are not plain nudges: status, saved poses, gripper, wrist rotation."""
    s = td.strip()
    if STATUS_RE.search(td):
        return Intent("status", text=text)
    if m := SAVE_RE.search(s):
        return Intent("save_pose", text=text, extra={"name": m.group("name")})
    if (m := GOTO_RE.search(s)) and (name := m.group("n1") or m.group("n2")) not in DIRECTION_WORDS:
        return Intent("goto", text=text, extra={"name": name})
    if ROTATE_RE.search(td):
        sign = -1.0 if CW_RE.search(td) and not CCW_RE.search(td) else 1.0
        return Intent("rotate", value=sign * C.ROTATE_SIGN * _rotate_deg(td), text=text)
    if CLOSE_RE.search(td):
        return Intent("gripper", value=0.0, text=text)
    if OPEN_RE.search(td):
        return Intent("gripper", value=1.0, text=text)
    return None
