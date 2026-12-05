"""Optional talk-back in the listener service: narration, and the mic mute while the robot talks."""
import asyncio

import numpy as np

from reflex import config as C
from reflex.actuators import RemoteSink
from reflex.core import ReflexController
from reflex.talk import EchoGuardListener, Narrator, SilentTTS, Voice
from reflex.voice_service import VoiceReflex
from tests.test_guarded_arm import SimDriver


class FakeSpeaker:
    name = "fake"

    def __init__(self):
        self.played = 0

    async def play(self, x, rate):
        self.played += 1


def said(voice):
    return [p[0] for p in voice.pending] + [t for _, t in voice.spoken]


def test_phrases():
    n = Narrator(Voice(SilentTTS(), FakeSpeaker()))
    assert n.phrase("STOP", {"why": "heard 'stop'"}) == ("Stopped.", True)
    assert n.phrase("NUDGE", {"delta": [0, 30, 0]})[0] == "Left 3 centimeters."
    assert n.phrase("SPEED", {"scale": 0.5})[0] == "Slower, 50 percent."
    assert n.phrase("ROTATE", {"deg": -20})[0] == "Turned 20 degrees."
    assert n.phrase("GRIPPER", {"action": "open", "result": "gripper opened"})[0] == "Gripper open."
    assert n.phrase("GOTO", {"name": "pick", "result": "unknown pose"})[0] == "I don't know pick yet."
    assert n.phrase("NUDGE", {"delta": [0, 0, -30], "result": "nudge failed: IK"})[0] == "I couldn't do that."


async def test_sidecar_service_talks():
    old = C.TTS_ENGINE
    C.TTS_ENGINE = "none"
    svc = VoiceReflex("voice-listener")
    svc._tasks, svc.mic, svc.listener = [], None, None
    try:
        svc._setup(SimDriver(), listen=False, speaker=object())
        svc.voice.speaker = FakeSpeaker()
        await svc.do_command({"say": "stop"})
        await svc.do_command({"say": "up 2 cm"})
        await asyncio.sleep(0.1)
        assert said(svc.voice)[:2] == ["Stopped.", "Up 2 centimeters."]
        st = await svc.do_command({"status": True})
        assert st["talk"]["tts"] == "none"
    finally:
        C.TTS_ENGINE = old
        await svc.close()


async def test_remote_sink_narrates():
    class Guarded:
        async def do_command(self, cmd):
            return {"ok": True, "state": {"speed_scale": 0.5}, "result": "gripper closed"}
    sink = RemoteSink(Guarded())
    voice = Voice(SilentTTS(), FakeSpeaker())
    Narrator(voice).attach(sink)
    task = asyncio.create_task(voice.run())
    for t in ["stop", "slower", "grab it", "continue"]:
        await sink.handle_text(t)
        await asyncio.sleep(0.05)
    task.cancel()
    assert said(voice) == ["Stopped.", "Slower, 50 percent.", "Gripper closed.", "Going."]


def test_echo_gate_mutes_robot_but_not_a_shout():
    lst = EchoGuardListener.__new__(EchoGuardListener)
    lst.voice = type("V", (), {"speaking": lambda self: True})()
    lst.bleed_max, lst._reply_peak, lst._was_speaking, lst._loud_run, lst._barged, lst.muted_frames = 0, 0, False, 0, False, 0
    quiet = (np.ones(480) * 1000).astype(np.int16).tobytes()     # the robot's own voice on the mic
    shout = (np.ones(480) * 8000).astype(np.int16).tobytes()     # the user yelling "stop"
    assert lst.gate(quiet) == bytes(len(quiet))
    lst.gate(shout)
    assert lst.gate(shout) == shout                              # two loud frames open the gate
