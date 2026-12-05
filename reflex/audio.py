"""Microphone capture (any input device) and voice-activity endpointing.

The mic is opened at whatever rate the device wants (USB receivers are often 48 kHz, 2 channels),
mixed to mono and resampled to 16 kHz in 30 ms frames for the VAD and Whisper.
"""
from __future__ import annotations

import asyncio
import collections
import time

import numpy as np

from . import config as C

FRAME_SAMPLES = C.SAMPLE_RATE * C.FRAME_MS // 1000  # 480 samples


def list_devices():
    import sounddevice as sd

    print(sd.query_devices())


def find_device(want):
    """Accept an index, or a case-insensitive substring of the device name ("USB", "Mic")."""
    import sounddevice as sd

    if want is None:
        return None
    if str(want).isdigit():
        return int(want)
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and str(want).lower() in d["name"].lower():
            return i
    raise SystemExit(f"No input device matching {want!r}. Run: python reflex_run.py --list-devices")


class Mic:
    """Pushes 30 ms int16 mono 16 kHz frames into an asyncio.Queue."""

    def __init__(self, loop, device=None):
        self.loop = loop
        self.device = find_device(device if device is not None else C.MIC_DEVICE)
        self.q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2000)
        self.stream = None
        self._carry = np.zeros(0, dtype=np.float32)
        self.level = 0.0

    def _push(self, frame):
        try:
            self.q.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    def _cb(self, indata, frames, t, status):
        x = indata.astype(np.float32).mean(axis=1)                 # stereo -> mono
        if self.rate != C.SAMPLE_RATE:
            n_out = int(round(len(x) * C.SAMPLE_RATE / self.rate))
            x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)
        buf = np.concatenate([self._carry, x])
        n = len(buf) // FRAME_SAMPLES
        for i in range(n):
            chunk = np.clip(buf[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES], -32768, 32767).astype(np.int16)
            self.level = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            self.loop.call_soon_threadsafe(self._push, chunk.tobytes())
        self._carry = buf[n * FRAME_SAMPLES:]

    def start(self):
        import sounddevice as sd

        info = sd.query_devices(self.device, "input")
        self.rate = int(info["default_samplerate"])
        ch = max(1, min(2, int(info["max_input_channels"])))
        print(f"[mic] {info['name']!r} @ {self.rate} Hz, {ch} ch -> 16 kHz mono")
        self.stream = sd.InputStream(samplerate=self.rate, blocksize=int(self.rate * C.FRAME_MS / 1000),
                                     dtype="int16", channels=ch, device=self.device, callback=self._cb)
        self.stream.start()
        return self

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()


class Endpointer:
    """webrtcvad turn detection with three callbacks (all async):
         on_start()          user started talking (~SPEECH_START_MS in)
         on_partial(pcm)     every PARTIAL_EVERY_MS while talking (stop spotting)
         on_end(pcm)         after SPEECH_END_MS of silence (full utterance)"""

    def __init__(self, on_start, on_partial, on_end):
        import webrtcvad

        self.vad = webrtcvad.Vad(C.VAD_AGGRESSIVENESS)
        self.on_start, self.on_partial, self.on_end = on_start, on_partial, on_end
        self.start_frames = max(1, C.SPEECH_START_MS // C.FRAME_MS)
        self.end_frames = max(1, C.SPEECH_END_MS // C.FRAME_MS)
        self.partial_frames = max(1, C.PARTIAL_EVERY_MS // C.FRAME_MS)
        self.preroll = collections.deque(maxlen=10)
        self.in_speech = False
        self.voiced = 0
        self.silence = 0
        self.since_partial = 0
        self.buf = bytearray()
        self.t_start = 0.0

    async def feed(self, frame: bytes):
        speech = self.vad.is_speech(frame, C.SAMPLE_RATE)
        if not self.in_speech:
            self.preroll.append(frame)
            self.voiced = self.voiced + 1 if speech else 0
            if self.voiced >= self.start_frames:
                self.in_speech, self.silence, self.since_partial = True, 0, 0
                self.buf = bytearray(b"".join(self.preroll))
                self.preroll.clear()
                self.t_start = time.time()
                await self.on_start()
                await self.on_partial(bytes(self.buf))   # check right away: "stop" is often already in the preroll
            return
        self.buf.extend(frame)
        self.silence = 0 if speech else self.silence + 1
        self.since_partial += 1
        if self.since_partial >= self.partial_frames:
            self.since_partial = 0
            await self.on_partial(bytes(self.buf))
        if self.silence >= self.end_frames or len(self.buf) > C.SAMPLE_RATE * 2 * 12:
            pcm = bytes(self.buf)
            self.in_speech, self.voiced, self.buf = False, 0, bytearray()
            if len(pcm) > C.SAMPLE_RATE * 2 * 0.2:
                await self.on_end(pcm)
