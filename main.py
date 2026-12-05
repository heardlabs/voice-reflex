"""Viam module entrypoint: registers the guarded-arm and voice-reflex models."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from viam.module.module import Module  # noqa: E402

from reflex.guarded_arm import GuardedArm  # noqa: E402,F401  (importing registers the model)
from reflex.voice_service import VoiceReflex  # noqa: E402,F401

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
