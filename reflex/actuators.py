"""Things the reflex controller can act on.

ViamArmActuator   a Viam Arm (raw driver or anything with the Arm API): stop + small Cartesian nudges.
HoldWatchdog      while held, keeps re-stopping the raw arm if anything tries to move it. This is what
                  makes sidecar mode work with a policy you can't modify.
RemoteSink        listener-side stand-in for a guarded-arm component running in viam-server: forwards
                  every intent over DoCommand, and on STOP also hits the raw arm directly in parallel.
FakeArm           no hardware: a simulated arm that a fake policy drives, for rehearsal and tests.
"""
from __future__ import annotations

import asyncio
import time

from . import config as C
from .intents import Intent, parse


def workspace_box():
    """WORKSPACE_BOX as ((xmin, xmax), (ymin, ymax), (zmin, zmax)), or None."""
    if not C.WORKSPACE_BOX.strip():
        return None
    v = [float(s) for s in C.WORKSPACE_BOX.split(",")]
    if len(v) != 6:
        raise ValueError("WORKSPACE_BOX needs six numbers: xmin,xmax,ymin,ymax,zmin,zmax")
    return (v[0], v[1]), (v[2], v[3]), (v[4], v[5])


def clamp_to_workspace(xyz):
    box = workspace_box()
    if box is None:
        return tuple(xyz)
    return tuple(min(max(c, lo), hi) for c, (lo, hi) in zip(xyz, box))


def in_workspace(xyz) -> bool:
    return clamp_to_workspace(xyz) == tuple(xyz)


class ViamArmActuator:
    def __init__(self, arm, gripper=None):
        self.arm = arm
        self.gripper_ = gripper

    async def hard_stop(self):
        try:
            await self.arm.stop()
        except Exception as e:
            # Some drivers answer Stop with CANCELLED ("context canceled") because stopping cancels
            # the move that was running. The arm does stop, so that one is not an error.
            if "CANCELLED" not in str(e):
                print(f"[actuator] arm.stop() raised: {e}")

    async def nudge(self, delta_mm, speed_scale=1.0):
        from viam.proto.common import Pose

        p = await self.arm.get_end_position()
        x, y, z = clamp_to_workspace((p.x + delta_mm[0], p.y + delta_mm[1], p.z + delta_mm[2]))
        goal = Pose(x=x, y=y, z=z, o_x=p.o_x, o_y=p.o_y, o_z=p.o_z, theta=p.theta)
        await self.arm.move_to_position(goal)
        return f"moved tool by {[round(d) for d in delta_mm]} mm to x={goal.x:.0f} y={goal.y:.0f} z={goal.z:.0f}"

    async def rotate(self, deg, speed_scale=1.0):
        from viam.components.arm import JointPositions

        vals = list((await self.arm.get_joint_positions()).values)
        vals[-1] += deg
        await self.arm.move_to_joint_positions(JointPositions(values=vals))
        return f"turned the wrist {deg:+.0f} deg"

    async def gripper(self, open_):
        if self.gripper_ is None:
            return "no gripper configured (set the 'gripper' attribute)"
        if open_:
            await self.gripper_.open()
            return "gripper opened"
        grabbed = await self.gripper_.grab()
        return "gripper closed" + (" on something" if grabbed else "")

    async def get_pose(self):
        p = await self.arm.get_end_position()
        return {"x": p.x, "y": p.y, "z": p.z, "o_x": p.o_x, "o_y": p.o_y, "o_z": p.o_z, "theta": p.theta}

    async def move_to_pose(self, pose, speed_scale=1.0):
        from viam.proto.common import Pose

        x, y, z = clamp_to_workspace((pose["x"], pose["y"], pose["z"]))
        await self.arm.move_to_position(Pose(x=x, y=y, z=z, o_x=pose.get("o_x", 0), o_y=pose.get("o_y", 0),
                                             o_z=pose.get("o_z", 1), theta=pose.get("theta", 0)))
        return f"moved to x={x:.0f} y={y:.0f} z={z:.0f}"


class HoldWatchdog:
    """While the controller is held (and not nudging), poll the raw arm and stop it if it moves."""

    def __init__(self, controller, arm, hz=None):
        self.c, self.arm, self.period = controller, arm, 1.0 / (hz or C.HOLD_WATCHDOG_HZ)
        self.restops = 0

    async def run(self):
        while True:
            await asyncio.sleep(self.period)
            if not self.c.state.held or self.c.state.nudging:
                continue
            try:
                if await self.arm.is_moving():
                    try:
                        await self.arm.stop()
                    except Exception as e:
                        if "CANCELLED" not in str(e):
                            raise
                    self.restops += 1
                    if self.restops % 10 == 1:
                        print(f"[watchdog] something tried to move the arm while held; re-stopped ({self.restops}x)")
            except Exception as e:
                print(f"[watchdog] {e}")
                await asyncio.sleep(0.5)


class RemoteSink:
    """Listener process -> guarded-arm component (DoCommand). Same interface the listener uses
    for a local ReflexController: stop(), handle_text(), state."""

    def __init__(self, guarded, raw_arm=None, llm=None):
        self.guarded, self.raw, self.llm = guarded, raw_arm, llm
        self.last_nudge = None
        self.held = False

    def log(self, kind, **kw):
        """Event hook, same shape as ReflexController.log (talk-back wraps it)."""

    async def stop(self, why="stop", source="voice"):
        self.held = True
        coros = [self.guarded.do_command({"reflex": "stop", "why": why, "source": source})]
        if self.raw is not None:
            coros.append(self.raw.stop())   # belt and braces: don't depend on the module for STOP
        t0 = time.perf_counter()
        res = await asyncio.gather(*coros, return_exceptions=True)
        print(f"[remote] STOP sent ({(time.perf_counter() - t0) * 1000:.0f} ms) {res}", flush=True)
        self.log("STOP", why=why, source=source)

    async def resume(self, source="voice"):
        self.held = False
        await self.guarded.do_command({"reflex": "resume", "source": source})
        self.log("RESUME", source=source)

    async def handle_text(self, text, llm=None, source="voice"):
        intents = parse(text, self.last_nudge)
        if not intents and len(text.split()) <= C.MAX_COMMAND_WORDS and (llm or self.llm):
            intents = await (llm or self.llm).interpret(text, self.last_nudge)
        if not intents:
            print(f"[remote] ignored: {text!r}")
            self.log("IGNORED", text=text)
            return []
        print(f"[remote] {text!r} -> {intents}", flush=True)
        for it in intents:
            if it.kind == "stop":
                await self.stop(why=text, source=source)
        for it in intents:
            cmd = {"source": it.source if it.source != "rules" else source}
            if it.kind == "resume":
                cmd["reflex"] = "resume"
                self.held = False
            elif it.kind == "speed_set":
                cmd.update(reflex="speed", scale=it.value)
            elif it.kind == "speed_mul":
                cmd.update(reflex="speed_mul", factor=it.value)
            elif it.kind == "nudge":
                cmd.update(reflex="nudge", delta_mm=list(it.delta))
                self.last_nudge = it.delta
            elif it.kind in ("undo", "reset", "status"):
                cmd["reflex"] = it.kind
            elif it.kind == "rotate":
                cmd.update(reflex="rotate", deg=it.value)
            elif it.kind == "gripper":
                cmd.update(reflex="gripper", open=bool(it.value))
            elif it.kind in ("goto", "save_pose"):
                cmd.update(reflex=it.kind, name=it.extra.get("name"))
            else:
                continue
            res = dict(await self.guarded.do_command(cmd) or {})
            if it.kind == "status":
                print(f"[remote] status: {res.get('text')}", flush=True)
            self._log_result(it, res)
        return intents

    def _log_result(self, it, res):
        st = res.get("state") or {}
        r = res.get("result", "")
        if it.kind == "resume":
            self.log("RESUME")
        elif it.kind in ("speed_set", "speed_mul"):
            self.log("SPEED", scale=st.get("speed_scale", it.value))
        elif it.kind == "nudge":
            self.log("NUDGE", delta=list(it.delta), result=r)
        elif it.kind == "rotate":
            self.log("ROTATE", deg=it.value, result=r)
        elif it.kind == "gripper":
            self.log("GRIPPER", action="open" if it.value else "close", result=r)
        elif it.kind in ("goto", "save_pose"):
            self.log(it.kind.upper(), name=it.extra.get("name"), result=r)
        elif it.kind == "status":
            self.log("STATUS", text=res.get("text", ""))
        elif it.kind in ("undo", "reset"):
            self.log(it.kind.upper(), result=r)


class FakeArm:
    """Simulated arm. A fake policy calls `move_to(xyz)`; moves take real time and can be stopped."""

    SPEED_MM_S = 150.0

    def __init__(self):
        self.xyz = [350.0, 0.0, 300.0]
        self.moving = False
        self._gen = 0              # every stop or new move pre-empts the running move, like a real arm
        self.log: list[str] = []

    async def stop(self):
        self._gen += 1
        self.moving = False
        self.log.append("stop")

    async def is_moving(self):
        return self.moving

    async def move_to(self, goal, speed_scale=1.0):
        self._gen += 1
        my = self._gen
        start = list(self.xyz)
        d = sum((g - s) ** 2 for g, s in zip(goal, start)) ** 0.5
        dur = max(0.05, d / (self.SPEED_MM_S * max(speed_scale, 0.05)))
        t0 = time.time()
        self.moving = True
        self.log.append(f"move_to {[round(g) for g in goal]} @{speed_scale:.2f}")
        try:
            while True:
                a = min(1.0, (time.time() - t0) / dur)
                self.xyz = [s + a * (g - s) for s, g in zip(start, goal)]
                if a >= 1.0:
                    return True
                if self._gen != my:
                    self.log.append(f"stopped at {[round(v) for v in self.xyz]}")
                    return False
                await asyncio.sleep(0.01)
        finally:
            if self._gen == my:
                self.moving = False


class FakeActuator:
    def __init__(self, arm: FakeArm):
        self.arm = arm
        self.wrist_deg = 0.0
        self.gripper_open = True

    async def hard_stop(self):
        await self.arm.stop()

    async def nudge(self, delta_mm, speed_scale=1.0):
        goal = list(clamp_to_workspace([v + d for v, d in zip(self.arm.xyz, delta_mm)]))
        await self.arm.move_to(goal, speed_scale)
        return f"nudged to {[round(v) for v in self.arm.xyz]}"

    async def rotate(self, deg, speed_scale=1.0):
        self.wrist_deg += deg
        return f"wrist at {self.wrist_deg:.0f} deg"

    async def gripper(self, open_):
        self.gripper_open = bool(open_)
        return "gripper opened" if open_ else "gripper closed"

    async def get_pose(self):
        x, y, z = self.arm.xyz
        return {"x": x, "y": y, "z": z}

    async def move_to_pose(self, pose, speed_scale=1.0):
        await self.arm.move_to(list(clamp_to_workspace((pose["x"], pose["y"], pose["z"]))), speed_scale)
        return f"moved to {[round(v) for v in self.arm.xyz]}"
