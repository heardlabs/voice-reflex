"""Voice -> reflex. Two paths that never wait on each other:

  fast path (stop):  VAD onset -> tiny Whisper on the last 1.2 s, every ~150 ms -> keyword match
                     -> sink.stop().  No LLM, no parsing, its own thread so it never queues
                     behind a slow transcription.
  slow path (rest):  end of utterance -> base Whisper on the whole utterance -> rules parser
                     -> optional LLM -> sink.handle_text().
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as C
from .intents import parse, spot_stop

VOCAB_PROMPT = ("Robot commands: stop, wait, freeze, continue, slower, faster, half speed, "
                "left a bit, right, forward, back, up, down, two centimeters, undo, reset, rotate, "
                "degrees, open the gripper, grab it, go home, remember this as.")


class Whisper:
    def __init__(self, model):
        from faster_whisper import WhisperModel

        t0 = time.time()
        self.model = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=C.WHISPER_THREADS)
        self(np.zeros(C.SAMPLE_RATE, dtype=np.int16).tobytes())   # warm-up: the first inference is slow
        print(f"[stt] {model} loaded and warmed up in {time.time() - t0:.1f}s")

    def __call__(self, pcm: bytes) -> str:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segs, _ = self.model.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                        initial_prompt=VOCAB_PROMPT, without_timestamps=True,
                                        condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


class VoiceListener:
    def __init__(self, sink, llm=None, barge_in=None):
        self.sink, self.llm, self.barge_in = sink, llm, barge_in or C.BARGE_IN
        self.spotter = Whisper(C.SPOTTER_WHISPER_MODEL)
        self.full = self.spotter if C.WHISPER_MODEL == C.SPOTTER_WHISPER_MODEL else Whisper(C.WHISPER_MODEL)
        self.fast_pool = ThreadPoolExecutor(1, thread_name_prefix="stop-spotter")
        self.slow_pool = ThreadPoolExecutor(1, thread_name_prefix="stt")
        self._spot_busy = False
        self._stopped_this_utt = False
        self._yielded = False
        self._t_onset = 0.0
        self.spot_ms = 0.0

    async def on_start(self):
        self._stopped_this_utt = False
        self._t_onset = time.time()
        if self.barge_in == "yield" and not getattr(self.sink, "held", False):
            self._yielded = True
            await self.sink.stop(why="barge-in (yield)", source="vad")

    async def on_partial(self, pcm: bytes):
        if self._spot_busy or self._stopped_this_utt:
            return
        self._spot_busy = True
        try:
            tail = pcm[-int(C.SAMPLE_RATE * 2 * C.SPOT_WINDOW_S):]   # only the most recent audio: fast
            t0 = time.time()
            text = await asyncio.get_running_loop().run_in_executor(self.fast_pool, self.spotter, tail)
            self.spot_ms = (time.time() - t0) * 1000
            if text and spot_stop(text):
                self._stopped_this_utt = True
                self._yielded = False
                await self.sink.stop(why=f"heard {text!r}", source="voice")
                print(f"[voice] STOP {(time.time() - self._t_onset) * 1000:.0f} ms after speech onset "
                      f"(spotter inference {self.spot_ms:.0f} ms)", flush=True)
        finally:
            self._spot_busy = False

    async def on_end(self, pcm: bytes):
        text = await asyncio.get_running_loop().run_in_executor(self.slow_pool, self.full, pcm)
        print(f"[voice] heard: {text!r}", flush=True)
        if not text:
            intents = []
        else:
            intents = await self.sink.handle_text(text, llm=self.llm)
        if self._yielded:
            self._yielded = False
            if not any(i.kind in ("stop", "nudge", "undo") for i in intents or []):
                await self.sink.resume(source="vad")   # it was just chatter: carry on

    async def run(self, mic):
        from .audio import Endpointer

        tasks = set()

        def spawn(coro_fn):
            async def cb(pcm):   # never block the mic loop on Whisper
                t = asyncio.create_task(coro_fn(pcm))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
            return cb

        ep = Endpointer(self.on_start, spawn(self.on_partial), spawn(self.on_end))
        print("[voice] listening. Say 'stop' any time. Ctrl+C to quit.", flush=True)
        while True:
            frame = await mic.q.get()
            await ep.feed(self.gate(frame))

    def gate(self, frame: bytes) -> bytes:
        """Hook for subclasses that need to mute the mic (e.g. while the robot talks)."""
        return frame
