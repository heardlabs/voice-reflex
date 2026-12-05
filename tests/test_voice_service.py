"""The listener service model, without a microphone (listen=False)."""
import asyncio

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from reflex import config as C
from reflex.voice_service import VoiceReflex
from tests.test_guarded_arm import SimDriver


def cfg(**attrs):
    return ComponentConfig(name="voice-reflex", attributes=dict_to_struct(attrs))


def test_validate_config():
    assert VoiceReflex.validate_config(cfg(arm="arm")) == (["arm"], [])
    assert VoiceReflex.validate_config(cfg(arm="arm", guarded_arm="g", max_command_words=4)) == (["arm", "g"], [])
    with pytest.raises(ValueError, match="needs attribute 'arm'"):
        VoiceReflex.validate_config(cfg())
    with pytest.raises(ValueError, match="unknown attribute"):
        VoiceReflex.validate_config(cfg(arm="arm", max_comand_words=4))


def test_config_apply_coerces_and_reports_unknown():
    old = (C.MAX_COMMAND_WORDS, C.DIRECTION_MAP, C.BIAS_POSE_TARGETS)
    try:
        assert C.apply({"max_command_words": 4.0, "direction_map": "left=-y,right=+y,forward=+x,back=-x,up=+z,down=-z",
                        "bias_pose_targets": "false", "sample_rate": 8000, "nope": 1}) == ["sample_rate", "nope"]
        assert C.MAX_COMMAND_WORDS == 4 and C.BIAS_POSE_TARGETS is False
        from reflex.intents import parse
        assert parse("left 2 cm")[0].delta == (0.0, -20.0, 0.0)
    finally:
        C.MAX_COMMAND_WORDS, C.DIRECTION_MAP, C.BIAS_POSE_TARGETS = old


async def test_sidecar_say_and_status():
    arm = SimDriver()
    svc = VoiceReflex("voice-reflex")
    svc._tasks, svc.mic, svc.listener = [], None, None
    svc._setup(arm, listen=False)
    try:
        r = await svc.do_command({"say": "stop"})
        assert r["intents"] == ["Intent(stop)"]
        st = await svc.do_command({"status": True})
        assert st["mode"] == "sidecar" and st["state"]["held"] is True
        await svc.do_command({"say": "up 2 cm"})
        assert arm.sim.xyz[2] == pytest.approx(320.0, abs=1)
        await svc.do_command({"reflex": "resume"})
        assert svc.sink.state.held is False
    finally:
        await svc.close()


def test_meta_json_matches_models():
    import json
    import os

    from reflex.guarded_arm import GuardedArm

    meta = json.load(open(os.path.join(os.path.dirname(__file__), "..", "meta.json")))
    assert {m["model"] for m in meta["models"]} == {str(GuardedArm.MODEL), str(VoiceReflex.MODEL)}
    assert all(m["model"].startswith(meta["module_id"] + ":") for m in meta["models"])
