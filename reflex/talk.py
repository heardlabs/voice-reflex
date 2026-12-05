"""Optional talk-back: the robot says what it heard and did ("Stopped.", "Left 3 centimeters.").

Ported from the talkback/ demo so the module is self-contained:
  * Voice      offline TTS (Piper, else espeak-ng) -> a Viam audio_out component. Never blocks the
               reflex: say() queues, urgent phrases ("Stopped.") jump the queue, common phrases are
               synthesized once at startup.
  * Narrator   turns reflex events (anything with a log(kind, **kw) method) into short phrases.
  * EchoGuardListener  mutes the mic while the robot talks, so it can't command itself; a barge-in
               clearly louder than the robot's own bleed still gets through, so "stop" always works.
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
import time
import wave

import numpy as np

from . import config as C
from .listener import VoiceListener

COMMON = ["Stopped.", "Going.", "Slower.", "Faster.", "Normal speed.", "Undone.", "Corrections cleared.",
          "Okay.", "Gripper open.", "Gripper closed."]


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(x) == 0:
        return x
    n = int(round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


# ------------------------------------------------------------------ TTS -> (float32 mono, rate)
class PiperTTS:
    name = "piper"

    def __init__(self):
        import os

        from piper import PiperVoice

        if not os.path.exists(C.PIPER_VOICE):
            raise RuntimeError(f"no Piper voice at {C.PIPER_VOICE}")
        self.v = PiperVoice.load(C.PIPER_VOICE)

    def __call__(self, text):
        chunks = list(self.v.synthesize(text))
        if not chunks:
            return np.zeros(0, np.float32), 22050
        return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32), chunks[0].sample_rate


class EspeakTTS:
    name = "espeak"

    def __init__(self):
        self.bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.bin:
            raise RuntimeError("espeak-ng not installed (apt install espeak-ng)")

    def __call__(self, text):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run([self.bin, "-s", "175", "-w", f.name, text], check=True, capture_output=True)
            with wave.open(f.name) as w:
                rate = w.getframerate()
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x, rate


class SilentTTS:
    name = "none"

    def __call__(self, text):
        return np.zeros(0, np.float32), 16000


def make_tts(engine=None):
    engine = engine or C.TTS_ENGINE
    order = {"auto": [PiperTTS, EspeakTTS], "piper": [PiperTTS], "espeak": [EspeakTTS], "none": [SilentTTS]}[engine]
    errs = []
    for cls in order:
        try:
            return cls()
        except Exception as e:
            errs.append(f"{cls.__name__}: {e}")
    print(f"[talk] no TTS available ({'; '.join(errs)}); phrases are only logged")
    return SilentTTS()


class ViamSpeaker:
    """Plays through a Viam audio_out component."""

    def __init__(self, comp):
        self.comp = comp
        self.name = f"viam:{getattr(comp, 'name', 'speaker')}"

    async def play(self, x: np.ndarray, src_rate: int):
        from viam.components.audio_out import AudioInfo

        rate, ch = C.SPEAKER_RATE, C.SPEAKER_CHANNELS
        pcm = (np.clip(resample(x, src_rate, rate) * C.TTS_VOLUME, -1, 1) * 32767).astype(np.int16)
        if ch > 1:
            pcm = np.repeat(pcm[:, None], ch, axis=1)
        await self.comp.play(pcm.tobytes(), AudioInfo(codec="pcm16", sample_rate_hz=rate, num_channels=ch))


# ------------------------------------------------------------------ the voice
class Voice:
    def __init__(self, tts, speaker):
        self.tts, self.speaker = tts, speaker
        self.cache: dict[str, tuple] = {}
        self.pending: list[tuple[str, bool]] = []
        self._wake = asyncio.Event()
        self.busy_until = 0.0
        self.working = False
        self.spoken: list[tuple[float, str]] = []

    def warm(self, phrases=COMMON):
        for p in phrases:
            self._synth(p)

    def _synth(self, text):
        if text not in self.cache:
            x, rate = self.tts(text)
            if len(x):
                x = np.concatenate([np.zeros(int(C.LEAD_SILENCE_S * rate), np.float32), x,
                                    np.zeros(int(0.1 * rate), np.float32)])
            self.cache[text] = (x, rate)
        return self.cache[text]

    def speaking(self) -> bool:
        return self.working or time.time() < self.busy_until

    def say(self, text: str, urgent=False):
        if not text:
            return
        if urgent:
            self.pending = [p for p in self.pending if p[1]]
        else:
            calm = [p for p in self.pending if not p[1]]
            if len(calm) >= 2:                      # stay current: drop the stalest reply
                self.pending.remove(calm[0])
        self.pending.append((text, urgent))
        self._wake.set()

    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            while not self.pending:
                self._wake.clear()
                await self._wake.wait()
            text, _ = self.pending.pop(0)
            self.working = True
            x, rate = self.cache.get(text) or await loop.run_in_executor(None, self._synth, text)
            dur = len(x) / rate if rate else 0
            self.busy_until = time.time() + 0.25 + dur + C.ECHO_TAIL_S
            print(f"[talk] says: {text!r}", flush=True)
            self.spoken.append((time.time(), text))
            try:
                if len(x):
                    await self.speaker.play(x, rate)
            except Exception as e:
                print(f"[talk] play failed: {e}", flush=True)
            finally:
                self.working = False
            rest = self.busy_until - C.ECHO_TAIL_S - time.time()
            if rest > 0 and self.pending:
                await asyncio.sleep(min(rest, 3))


# ------------------------------------------------------------------ what to say
def _dist(mm: float) -> str:
    mm = abs(mm)
    if mm < 10:
        n = int(round(mm))
        return f"{n} millimeter" + ("" if n == 1 else "s")
    cm = round(mm / 10)
    return f"{cm} centimeter" + ("" if cm == 1 else "s")


def describe_delta(delta, dir_map: dict) -> str:
    """(0, 30, 0) with left=+y -> 'Left 3 centimeters.'"""
    parts = []
    for axis in range(3):
        d = delta[axis]
        if abs(d) < 3:
            continue
        for word, vec in dir_map.items():
            if vec[axis] != 0 and (vec[axis] > 0) == (d > 0):
                parts.append(f"{word} {_dist(d)}")
                break
    if not parts:
        return "Barely moved."
    s = " and ".join(parts)
    return s[0].upper() + s[1:] + "."


class Narrator:
    def __init__(self, voice):
        self.voice = voice
        self.last_speed = 1.0

    def phrase(self, kind: str, kw: dict) -> tuple[str, bool] | None:
        """-> (text, urgent) or None. Phrases avoid the command words where possible."""
        from .intents import parse_direction_map

        res = str(kw.get("result", ""))
        if kind == "STOP":
            why = str(kw.get("why", ""))
            if "starts held" in why:
                return "Ready. Say continue when you want me to go.", False
            if "failed" in why:
                return "That move failed, so I'm holding.", True
            return "Stopped.", True
        if kind == "RESUME":
            return "Going.", False
        if kind == "SPEED":
            new = float(kw.get("scale", self.last_speed))
            old, self.last_speed = self.last_speed, new
            pct = int(round(new * 100))
            if abs(new - old) < 1e-3:
                return f"Already at {pct} percent.", False
            if pct == 100:
                return "Normal speed.", False
            return (f"Slower, {pct} percent." if new < old else f"Faster, {pct} percent."), False
        if "failed" in res:
            return "I couldn't do that.", False
        if kind == "NUDGE":
            return describe_delta(kw.get("delta", (0, 0, 0)), parse_direction_map()), False
        if kind == "ROTATE":
            return f"Turned {abs(round(float(kw.get('deg', 0))))} degrees.", False
        if kind == "GRIPPER":
            if "no gripper" in res:
                return "I don't have a gripper set up.", False
            return ("Gripper open." if kw.get("action") == "open" else "Gripper closed."), False
        if kind == "SAVE_POSE":
            return f"Saved as {kw.get('name')}.", False
        if kind == "GOTO":
            if "no pose" in res or res == "unknown pose":
                return f"I don't know {kw.get('name')} yet.", False
            return f"At {kw.get('name')}.", False
        if kind == "STATUS":
            t = str(kw.get("text", ""))
            return (t[0].upper() + t[1:] + ".") if t else None, False
        if kind == "UNDO":
            return ("Nothing to undo." if "nothing" in res else "Undone."), False
        if kind == "RESET":
            return "Corrections cleared.", False
        if kind == "IGNORED" and C.TALK_IGNORED:
            return "Sorry?", False
        return None

    def attach(self, target):
        """Wrap target.log(kind, **kw) (a ReflexController or a RemoteSink) to also speak."""
        orig = target.log

        def log(kind, **kw):
            orig(kind, **kw)
            try:
                p = self.phrase(kind, kw)
                if p and p[0]:
                    self.voice.say(p[0], urgent=p[1])
            except Exception as e:      # talking must never break the reflex
                print(f"[talk] narrate error: {e}")

        target.log = log
        return target


# ------------------------------------------------------------------ the echo guard
class EchoGuardListener(VoiceListener):
    """Mutes the mic while the robot talks, unless the user is clearly louder than the robot."""

    def __init__(self, *a, voice=None, **kw):
        super().__init__(*a, **kw)
        self.voice = voice
        self.bleed_max = 0.0
        self._reply_peak = 0.0
        self._was_speaking = False
        self._loud_run = 0
        self._barged = False
        self.muted_frames = 0

    @property
    def barge_level(self):
        return min(C.ECHO_BARGE_MAX, max(C.ECHO_BARGE_RMS, C.ECHO_BARGE_X * self.bleed_max))

    def gate(self, frame: bytes) -> bytes:
        speaking = bool(C.ECHO_GUARD and self.voice and self.voice.speaking())
        if not speaking:
            if self._was_speaking:
                self._was_speaking = False
                if not self._barged:             # don't learn the user's own shout as "bleed"
                    self.bleed_max = max(self.bleed_max, self._reply_peak)
                self._reply_peak, self._barged, self._loud_run = 0.0, False, 0
            return frame
        self._was_speaking = True
        rms = float(np.sqrt(np.mean(np.frombuffer(frame, np.int16).astype(np.float32) ** 2)))
        level = self.barge_level
        if rms >= level:
            self._loud_run += 1
        else:
            self._loud_run = 0
            self._reply_peak = max(self._reply_peak, rms)
        if self._loud_run >= 2 or (self._barged and rms >= 0.5 * level):
            self._barged = True
            return frame
        self.muted_frames += 1
        return bytes(len(frame))
