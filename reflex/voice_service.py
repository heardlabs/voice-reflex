"""Viam module model  heard:voice-reflex:listener  (a generic service)

Listens on a microphone attached to the machine and turns speech into reflex commands:

  * stop words  -> stop the arm at once (tiny Whisper on partial audio, no LLM), directly on the raw
                   arm and through the guarded arm if there is one
  * everything else (continue, slower, "left 2 cm", undo, ...) -> parsed when the sentence ends

Config:
  {
    "name": "voice-listener", "api": "rdk:service:generic", "model": "heard:voice-reflex:listener",
    "attributes": {
      "arm": "arm",                    # the raw arm driver (required): STOP always goes straight here
      "guarded_arm": "guarded-arm",    # optional: route slow-down and corrections through it
      "gripper": "gripper",            # optional, sidecar mode only (else set it on guarded-arm)
      "speaker": "speaker",            # optional audio_out component: talk-back ("Stopped.", "Left 3 cm.")
      "mic_device": "USB",             # substring of the input device name, or its index
      "max_command_words": 6, "direction_map": "left=+y,right=-y,forward=+x,back=-x,up=+z,down=-z"
      ... any other knob from reflex/config.py, in snake_case
    }
  }

Without "guarded_arm" it runs in sidecar mode: stop/hold (with a watchdog that re-stops the arm if
anything moves it while held) and nudges, applied to the raw arm.

DoCommand:
  {"say": "left two centimeters"}     act on text as if it were spoken
  {"status": true}                    state, listener health and latest stop latency
  {"reflex": ...}                     any ReflexController verb (stop, resume, speed, nudge, ...)
"""
from __future__ import annotations

import asyncio
from typing import Any, ClassVar, Mapping, Sequence

from typing_extensions import Self
from viam.components.arm import Arm
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import struct_to_dict

from . import config as C
from .actuators import HoldWatchdog, RemoteSink, ViamArmActuator
from .core import ReflexController

LOGGER = getLogger(__name__)

# Attributes this model reads itself; everything else must be a knob from config.py.
OWN_ATTRS = {"arm", "guarded_arm", "gripper", "speaker", "listen"}


class VoiceReflex(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("heard", "voice-reflex"), "listener")

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        if not attrs.get("arm"):
            raise ValueError("listener needs attribute 'arm': the name of the real arm component")
        unknown = sorted(k for k in attrs if k not in OWN_ATTRS and k not in C.knobs())
        if unknown:
            raise ValueError(f"listener: unknown attribute(s) {unknown}. Known: {sorted(OWN_ATTRS | set(C.knobs()))}")
        deps = [str(attrs["arm"])]
        if attrs.get("guarded_arm"):
            deps.append(str(attrs["guarded_arm"]))
        if attrs.get("gripper"):
            if attrs.get("guarded_arm"):
                raise ValueError("listener: with guarded_arm, set 'gripper' on the guarded-arm component instead")
            deps.append(str(attrs["gripper"]))
        if attrs.get("speaker"):
            deps.append(str(attrs["speaker"]))
        return deps, []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        self = cls(config.name)
        self._tasks: list[asyncio.Task] = []
        self.mic = None
        self.listener = None
        self.reconfigure(config, dependencies)
        return self

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        self._shutdown()
        attrs = struct_to_dict(config.attributes)
        C.apply({k: v for k, v in attrs.items() if k not in OWN_ATTRS})
        raw = dependencies[Arm.get_resource_name(str(attrs["arm"]))]
        guarded = None
        if attrs.get("guarded_arm"):
            guarded = dependencies[Arm.get_resource_name(str(attrs["guarded_arm"]))]
        gripper = None
        if attrs.get("gripper"):
            from viam.components.gripper import Gripper

            gripper = dependencies[Gripper.get_resource_name(str(attrs["gripper"]))]
        speaker = None
        if attrs.get("speaker"):
            from viam.components.audio_out import AudioOut

            speaker = dependencies[AudioOut.get_resource_name(str(attrs["speaker"]))]
        self._setup(raw, guarded, listen=bool(attrs.get("listen", True)), gripper=gripper, speaker=speaker)

    def _setup(self, raw, guarded=None, listen=True, gripper=None, speaker=None):
        """Build the sink and (optionally) start listening. Split out so tests can call it directly."""
        from .llm import make_llm

        self.llm = make_llm(None)
        loop = asyncio.get_event_loop()
        if guarded is not None:
            self.sink = RemoteSink(guarded, raw_arm=raw, llm=self.llm)
            self.mode = "guarded"
        else:
            self.sink = ReflexController(ViamArmActuator(raw, gripper))
            self._tasks.append(loop.create_task(HoldWatchdog(self.sink, raw).run()))
            self.mode = "sidecar"
        self.voice = None
        if speaker is not None:
            from .talk import Narrator, Voice, ViamSpeaker, make_tts

            self.voice = Voice(make_tts(), ViamSpeaker(speaker))
            Narrator(self.voice).attach(self.sink)
            self._tasks.append(loop.create_task(self._talk()))
        self.error = None
        if listen:
            self._tasks.append(loop.create_task(self._listen()))
        LOGGER.info(f"listener ready ({self.mode} mode, listen={listen})")

    async def _talk(self):
        try:
            await asyncio.get_running_loop().run_in_executor(None, self.voice.warm)
            await self.voice.run()
        except asyncio.CancelledError:
            raise
        except Exception as e:      # talking must never take the reflex down
            LOGGER.error(f"talk-back stopped: {e}")

    async def _listen(self):
        """Load Whisper off the event loop, open the mic, run the listener. Errors are kept for status."""
        try:
            from .audio import Mic
            from .listener import VoiceListener
            from .talk import EchoGuardListener

            loop = asyncio.get_running_loop()
            if self.voice is not None:
                make = lambda: EchoGuardListener(self.sink, llm=self.llm, voice=self.voice)  # noqa: E731
            else:
                make = lambda: VoiceListener(self.sink, llm=self.llm)  # noqa: E731
            self.listener = await loop.run_in_executor(None, make)
            self.mic = Mic(loop).start()
            await self.listener.run(self.mic)
        except asyncio.CancelledError:
            raise
        except BaseException as e:   # SystemExit from a missing mic must not take the module down
            self.error = f"listener stopped: {e}"
            LOGGER.error(self.error)

    def _shutdown(self):
        for t in getattr(self, "_tasks", []):
            t.cancel()
        self._tasks = []
        if getattr(self, "mic", None):
            self.mic.stop()
            self.mic = None

    async def close(self):
        self._shutdown()

    async def do_command(self, command: Mapping[str, Any], *, timeout=None, **kwargs) -> Mapping[str, Any]:
        cmd = dict(command)
        if "say" in cmd:
            intents = await self.sink.handle_text(str(cmd["say"]), llm=self.llm, source=cmd.get("source", "remote"))
            return {"ok": True, "intents": [repr(i) for i in intents or []]}
        if "reflex" in cmd:
            if self.mode == "guarded":
                if cmd["reflex"] == "stop":
                    await self.sink.stop(why=cmd.get("why", "remote"), source=cmd.get("source", "remote"))
                    return {"ok": True}
                return dict(await self.sink.guarded.do_command(cmd))
            return await self.sink.do_command(cmd)
        if cmd.get("status"):
            st = {"ok": True, "mode": self.mode, "listening": self.listener is not None and self.error is None,
                  "error": self.error}
            if self.listener is not None:
                st["last_spotter_ms"] = round(self.listener.spot_ms, 1)
            if self.mic is not None:
                st["mic_level"] = round(self.mic.level, 1)
            if self.voice is not None:
                st["talk"] = {"tts": self.voice.tts.name, "speaking": self.voice.speaking(),
                              "last_said": self.voice.spoken[-1][1] if self.voice.spoken else None}
            if self.mode == "sidecar":
                st["state"] = self.sink.state.as_dict()
            else:
                st["state"] = (await self.sink.guarded.do_command({"reflex": "status"})).get("state")
            return st
        raise ValueError(f"unknown command {cmd}; use 'say', 'status' or 'reflex'")
