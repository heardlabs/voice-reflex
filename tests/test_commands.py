"""The expanded command set: finer speed, wrist rotation, gripper, saved poses, workspace box,
status, wake word and aliases."""
import pytest

from reflex import config as C
from reflex.actuators import FakeActuator, FakeArm, RemoteSink, clamp_to_workspace
from reflex.core import ReflexController
from reflex.intents import parse, spot_stop


@pytest.fixture
def knobs(tmp_path):
    """Set knobs for one test, restore after."""
    saved = dict(vars(C))
    C.POSES_FILE = str(tmp_path / "poses.json")

    def set_(**kw):
        C.apply(kw)
    yield set_
    for k, v in saved.items():
        if k.isupper():
            setattr(C, k, v)


def kinds(s):
    return [repr(i) for i in parse(s)]


def test_grammar(knobs):
    assert kinds("a bit slower") == ["Intent(speed_mul 0.707107)"]
    assert kinds("much slower") == ["Intent(speed_mul 0.25)"]
    assert kinds("rotate left 20 degrees") == ["Intent(rotate 20 deg)"]
    assert kinds("turn the wrist clockwise") == ["Intent(rotate -15 deg)"]
    assert kinds("rotate a quarter turn") == ["Intent(rotate 90 deg)"]
    assert kinds("rotate 200 degrees") == ["Intent(rotate 90 deg)"]          # capped
    assert kinds("open the gripper") == kinds("let go") == ["Intent(gripper open)"]
    assert kinds("grab it") == kinds("close") == ["Intent(gripper close)"]
    assert kinds("remember this as pick") == ["Intent(save_pose pick)"]
    assert kinds("go to pick") == ["Intent(goto pick)"]
    assert kinds("go home") == ["Intent(goto home)"]
    assert kinds("what are you doing?") == ["Intent(status)"]
    assert kinds("stop, open the gripper") == ["Intent(stop)", "Intent(gripper open)"]
    # existing commands are unchanged
    assert kinds("go to the left") == ["Intent(nudge (0, 30, 0) mm)"]
    assert kinds("closer") == ["Intent(nudge (-30, 0, 0) mm)"]
    assert kinds("go back") == ["Intent(undo)"]
    assert kinds("drop a bit") == ["Intent(nudge (0, 0, -30) mm)"]   # not "drop it" (gripper)


def test_wake_word(knobs):
    knobs(command_prefix="robot")
    assert kinds("left 2 cm") == []
    assert kinds("Robot, left 2 cm") == ["Intent(nudge (0, 20, 0) mm)"]
    assert kinds("continue") == []
    assert kinds("robot continue") == ["Intent(resume)"]
    assert kinds("stop") == ["Intent(stop)"]           # stop never needs the wake word


def test_aliases(knobs):
    knobs(aliases="cut=>stop; park=>go home; nudge it=>a bit")
    assert spot_stop("cut!")
    assert kinds("Park.") == ["Intent(goto home)"]
    assert kinds("nudge it left") == ["Intent(nudge (0, 30, 0) mm)"]


def test_workspace_clamp(knobs):
    knobs(workspace_box="200,600,-300,300,50,500")
    assert clamp_to_workspace((700, 0, 10)) == (600, 0, 50)


async def test_rotate_gripper_poses_status(knobs):
    knobs(workspace_box="0,1000,-1000,1000,280,1000")
    arm = FakeArm()
    act = FakeActuator(arm)
    c = ReflexController(act, verbose=False)
    await c.handle_text("rotate left 20 degrees")
    assert act.wrist_deg == 20
    await c.handle_text("grab it")
    assert act.gripper_open is False
    await c.handle_text("remember this as pick")
    assert c.state.poses["pick"]["z"] == pytest.approx(300)
    await c.handle_text("down a lot")                    # clamped at zmin 280
    assert arm.xyz[2] == pytest.approx(280, abs=0.5)
    await c.handle_text("go to pick")
    assert arm.xyz[2] == pytest.approx(300, abs=0.5)
    await c.handle_text("go to nowhere")                 # unknown pose: nothing moves
    assert arm.xyz[2] == pytest.approx(300, abs=0.5)
    assert "poses pick" in await c.status()
    # poses survive a restart
    assert "pick" in ReflexController(act, verbose=False).state.poses


async def test_rotate_keeps_hold(knobs):
    c = ReflexController(FakeActuator(FakeArm()), verbose=False)
    await c.handle_text("stop")
    await c.handle_text("turn right a bit")
    assert c.state.held                             # a spoken move while stopped stays stopped


async def test_remote_sink_forwards_new_verbs(knobs):
    sent = []

    class Guarded:
        async def do_command(self, cmd):
            sent.append(cmd)
            return {"ok": True, "text": "running"}
    s = RemoteSink(Guarded())
    for t in ["rotate left 10 degrees", "open the gripper", "remember this as pick", "go to pick", "status"]:
        await s.handle_text(t)
    assert [c["reflex"] for c in sent] == ["rotate", "gripper", "save_pose", "goto", "status"]
    assert sent[0]["deg"] == 10 and sent[1]["open"] is True and sent[3]["name"] == "pick"
