"""Listener logic with Whisper stubbed out (the real models download on first run)."""
import asyncio

import reflex.listener as L
from reflex.actuators import FakeActuator, FakeArm
from reflex.core import ReflexController


class StubWhisper:
    def __init__(self, model):
        self.next = ""

    def __call__(self, pcm):
        return self.next


def make(barge_in="keyword"):
    L.Whisper = StubWhisper
    arm = FakeArm()
    c = ReflexController(FakeActuator(arm), verbose=False)
    lis = L.VoiceListener(c, barge_in=barge_in)
    return arm, c, lis


async def test_partial_stop_word_stops_before_utterance_ends():
    arm, c, lis = make()
    lis.spotter.next = "okay st- stop"
    await lis.on_start()
    await lis.on_partial(b"\0" * 3200)
    assert c.held


async def test_full_utterance_correction():
    arm, c, lis = make()
    lis.full.next = "move left two centimeters"
    await lis.on_start()
    await lis.on_end(b"\0" * 32000)
    assert c.state.offset_mm[1] == 20


async def test_yield_mode_resumes_after_chatter():
    arm, c, lis = make("yield")
    await lis.on_start()
    assert c.held                         # paused the moment someone spoke
    lis.full.next = "that's a cool robot"
    await lis.on_end(b"\0" * 32000)
    assert not c.held                     # not a command: carry on


async def test_yield_mode_stays_stopped_on_stop():
    arm, c, lis = make("yield")
    await lis.on_start()
    lis.full.next = "stop"
    await lis.on_end(b"\0" * 32000)
    assert c.held
