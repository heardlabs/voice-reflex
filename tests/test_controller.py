import asyncio
import time

from reflex.actuators import FakeActuator, FakeArm
from reflex.core import ReflexController
from reflex_run import fake_policy


async def setup():
    arm = FakeArm()
    c = ReflexController(FakeActuator(arm), verbose=False)
    task = asyncio.create_task(fake_policy(arm, c))
    await asyncio.sleep(0.3)
    return arm, c, task


async def test_stop_is_immediate_and_holds():
    arm, c, task = await setup()
    assert arm.moving
    t0 = time.perf_counter()
    await c.handle_text("stop")
    await asyncio.sleep(0.03)
    assert not arm.moving
    assert time.perf_counter() - t0 < 0.1
    here = list(arm.xyz)
    await asyncio.sleep(0.5)
    assert arm.xyz == here, "arm moved while held"
    await c.handle_text("continue")
    await asyncio.sleep(0.2)
    assert arm.moving
    task.cancel()


async def test_slow_down_reduces_speed():
    arm, c, task = await setup()
    await c.handle_text("slow down")
    assert c.speed_scale == 0.5
    await c.handle_text("slower")
    assert c.speed_scale == 0.25
    await asyncio.sleep(0.4)
    assert any("@0.25" in m for m in arm.log)
    await c.handle_text("normal speed")
    assert c.speed_scale == 1.0
    task.cancel()


async def test_nudge_moves_and_biases_targets():
    arm, c, task = await setup()
    await c.handle_text("stop")
    before = list(arm.xyz)
    await c.handle_text("up 2 cm")
    assert abs(arm.xyz[2] - (before[2] + 20)) < 1
    assert c.held                         # still held after a nudge while held
    assert c.apply_offset((0, 0, 0)) == (0, 0, 20)
    await c.handle_text("undo")
    assert abs(arm.xyz[2] - before[2]) < 1
    await c.handle_text("reset corrections")
    assert c.apply_offset((1, 2, 3)) == (1, 2, 3)
    task.cancel()


async def test_nudge_while_running_hands_control_back():
    arm, c, task = await setup()
    await c.handle_text("left a bit")
    assert not c.held
    await asyncio.sleep(0.2)
    assert arm.moving
    task.cancel()


async def test_do_command_api():
    arm, c, task = await setup()
    r = await c.do_command({"reflex": "stop"})
    assert r["state"]["held"]
    await c.do_command({"reflex": "speed", "scale": 0.3})
    await c.do_command({"reflex": "speed_mul", "factor": 0.5})
    assert abs(c.speed_scale - 0.15) < 1e-6
    await c.do_command({"reflex": "resume"})
    assert not c.held
    task.cancel()


async def test_unchanged_speed_does_not_interrupt():
    c = ReflexController(None, verbose=False)
    events = []
    c.listeners.append(lambda ev, st: events.append(ev))
    await c.set_speed(0.5)
    e = c.epoch
    await c.set_speed(0.5)                  # "half speed" when already at half speed
    assert c.epoch == e and events.count("speed") == 1
