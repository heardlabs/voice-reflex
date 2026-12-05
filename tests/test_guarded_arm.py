"""The Viam module's GuardedArm, wrapped around a simulated driver (no viam-server needed)."""
import asyncio

from viam.components.arm import Arm, JointPositions, Pose
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from reflex.actuators import FakeArm
from reflex.guarded_arm import GuardedArm


class SimDriver(Arm):
    def __init__(self, through_ok=True):
        super().__init__("arm")
        self.sim = FakeArm()
        self.joints = [0.0] * 6
        self.calls = []
        self.through_ok = through_ok

    async def move_to_position(self, pose, **kw):
        self.calls.append(("pose", round(pose.x), round(pose.y), round(pose.z)))
        await self.sim.move_to([pose.x, pose.y, pose.z])

    async def move_to_joint_positions(self, positions, **kw):
        self.calls.append(("joints", [round(v) for v in positions.values]))
        self.joints = list(positions.values)
        await asyncio.sleep(0.01)

    async def move_through_joint_positions(self, positions, options=None, **kw):
        if not self.through_ok:
            raise NotImplementedError
        self.calls.append(("through", options.max_vel_degs_per_sec if options and options.HasField("max_vel_degs_per_sec") else None))
        self.joints = list(positions[-1].values)

    async def move_through_joint_positions_streamed(self, batches, **kw):
        async for _ in batches:
            yield None

    async def get_end_position(self, **kw):
        x, y, z = self.sim.xyz
        return Pose(x=x, y=y, z=z, o_z=-1)

    async def get_joint_positions(self, **kw):
        return JointPositions(values=self.joints)

    async def stop(self, **kw):
        self.calls.append(("stop",))
        await self.sim.stop()

    async def is_moving(self):
        return self.sim.moving

    async def get_kinematics(self, **kw):
        return (0, b"")

    async def get_3d_models(self, **kw):
        return {}

    async def get_geometries(self, **kw):
        return []

    async def set_manual_mode(self, *a, **kw):
        pass

    async def get_manual_mode(self, **kw):
        return False

    async def get_properties(self, **kw):
        return None


def make(through_ok=True):
    drv = SimDriver(through_ok)
    cfg = ComponentConfig(name="guarded-arm", attributes=dict_to_struct({"arm": "arm", "watchdog": True}))
    g = GuardedArm.new(cfg, {Arm.get_resource_name("arm"): drv})
    g.c.verbose = False
    return drv, g


async def test_validate_config_declares_dependency():
    cfg = ComponentConfig(name="g", attributes=dict_to_struct({"arm": "my-arm"}))
    assert GuardedArm.validate_config(cfg)[0] == ["my-arm"]


async def test_hold_blocks_then_resumes_interrupted_move():
    drv, g = make()
    move = asyncio.create_task(g.move_to_position(Pose(x=350, y=200, z=300, o_z=-1)))
    await asyncio.sleep(0.3)
    await g.do_command({"reflex": "stop"})
    await asyncio.sleep(0.1)
    assert not move.done(), "policy call should block while held, not error"
    y_held = drv.sim.xyz[1]
    await asyncio.sleep(0.3)
    assert drv.sim.xyz[1] == y_held
    await g.do_command({"reflex": "resume"})
    await asyncio.wait_for(move, 5)
    assert round(drv.sim.xyz[1]) == 200          # finished the original target after "continue"
    await g.close()


async def test_offset_applies_to_pose_targets():
    drv, g = make()
    await g.do_command({"reflex": "say", "text": "stop"})
    await g.do_command({"reflex": "say", "text": "up 2 cm"})
    await g.do_command({"reflex": "resume"})
    await g.move_to_position(Pose(x=350, y=0, z=300, o_z=-1))
    assert drv.calls[-1] == ("pose", 350, 0, 320)
    await g.close()


async def test_slow_joint_moves_get_velocity_cap():
    drv, g = make()
    await g.do_command({"reflex": "speed", "scale": 0.25})
    await g.move_to_joint_positions(JointPositions(values=[10, 0, 0, 0, 0, 0]))
    assert drv.calls[-1] == ("through", 15.0)    # 60 deg/s * 0.25
    await g.do_command({"reflex": "speed", "scale": 1.0})
    await g.move_to_joint_positions(JointPositions(values=[0] * 6))
    assert drv.calls[-1][0] == "joints"
    await g.close()


async def test_slow_joint_moves_fall_back_to_substeps():
    drv, g = make(through_ok=False)
    await g.do_command({"reflex": "speed", "scale": 0.5})
    await g.move_to_joint_positions(JointPositions(values=[12, 0, 0, 0, 0, 0]))
    steps = [c for c in drv.calls if c[0] == "joints"]
    assert len(steps) > 1 and steps[-1][1][0] == 12
    await g.close()


async def test_watchdog_restops_raw_arm_while_held():
    drv, g = make()
    await g.do_command({"reflex": "stop"})
    other = asyncio.create_task(drv.move_to_position(Pose(x=350, y=-200, z=300)))  # someone bypasses the wrapper
    await asyncio.sleep(0.3)
    assert other.done() and drv.sim.xyz[1] > -200
    await g.close()


async def test_non_reflex_do_command_passes_through():
    drv, g = make()
    called = {}

    async def dc(cmd, **kw):
        called.update(cmd)
        return {"ok": 1}
    drv.do_command = dc
    assert await g.do_command({"set_speed": 10}) == {"ok": 1}
    assert called == {"set_speed": 10}
    await g.close()


async def test_demo_policy_starts_held_and_runs_on_continue():
    from reflex_run import demo_policy

    drv = SimDriver()
    g = GuardedArm.wrap(drv)
    g.c.verbose = False
    t = asyncio.create_task(demo_policy(g, 50))
    await asyncio.sleep(0.3)
    assert g.c.held and not drv.sim.moving
    await g.c.handle_text("continue")
    await asyncio.sleep(0.3)
    assert drv.sim.moving
    await g.c.handle_text("stop")
    await asyncio.sleep(0.05)
    assert not drv.sim.moving
    t.cancel()
    await g.close()


async def test_external_cancel_holds_instead_of_crashing():
    drv, g = make()
    calls = {"n": 0}
    orig = drv.move_to_position

    async def flaky(pose, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("(<Status.CANCELLED: 1>, 'context canceled', None)")
        return await orig(pose, **kw)
    drv.move_to_position = flaky
    move = asyncio.create_task(g.move_to_position(Pose(x=350, y=50, z=300, o_z=-1)))
    await asyncio.sleep(0.2)
    assert g.c.held and not move.done()
    await g.do_command({"reflex": "resume"})
    await asyncio.wait_for(move, 5)
    assert round(drv.sim.xyz[1]) == 50
    await g.close()
