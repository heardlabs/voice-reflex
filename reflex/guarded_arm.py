"""Viam module model  heard:voice-reflex:guarded-arm

An Arm that wraps another Arm. Point any policy, script or teleop at this component instead of the
raw arm and every motion goes through the reflex gate:

  * held      -> new moves wait until "continue"; a move that was interrupted by STOP is re-issued
                 on resume, so the policy just sees a slow call, not an error
  * slow      -> joint moves get a velocity ceiling (MoveThroughJointPositions + MoveOptions, or paced
                 sub-steps if the driver doesn't support it); streamed trajectories are time-stretched;
                 Cartesian moves are split into paced sub-steps
  * corrected -> accumulated spoken nudges are added to every Cartesian target

Config:
  {
    "name": "guarded-arm", "api": "rdk:component:arm", "model": "heard:voice-reflex:guarded-arm",
    "attributes": { "arm": "arm", "base_joint_speed_deg_s": 60, "base_tcp_speed_mm_s": 150,
                    "hold_wait_s": 600, "watchdog": true }
  }

Reflex commands arrive over DoCommand, e.g. {"reflex": "stop"} (see ReflexController.do_command).
"""
from __future__ import annotations

import asyncio
import os
import time
from datetime import timedelta
from typing import Any, ClassVar, Mapping, Sequence

from typing_extensions import Self
from viam.components.arm import Arm, JointPositions, KinematicsFileFormat, Pose
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.proto.component.arm import MoveOptions
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import struct_to_dict

from . import config as C
from .actuators import HoldWatchdog, ViamArmActuator, in_workspace
from .core import ReflexController

LOGGER = getLogger(__name__)
OWN_ATTRS = {"arm", "gripper", "hold_wait_s", "watchdog"}   # plus any knob from config.py, in snake_case


class GuardedArm(Arm, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("heard", "voice-reflex"), "guarded-arm")

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        if not attrs.get("arm"):
            raise ValueError("guarded-arm needs attribute 'arm': the name of the real arm component")
        unknown = sorted(k for k in attrs if k not in OWN_ATTRS and k not in C.knobs())
        if unknown:
            raise ValueError(f"guarded-arm: unknown attribute(s) {unknown}")
        return [str(attrs["arm"])] + ([str(attrs["gripper"])] if attrs.get("gripper") else []), []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        attrs = struct_to_dict(config.attributes)
        C.apply({k: v for k, v in attrs.items() if k not in OWN_ATTRS})   # e.g. max_nudge_mm, max_offset_mm
        gripper = None
        if attrs.get("gripper"):
            from viam.components.gripper import Gripper

            gripper = dependencies[Gripper.get_resource_name(str(attrs["gripper"]))]
        return cls.wrap(dependencies[Arm.get_resource_name(str(attrs["arm"]))], attrs, name=config.name,
                        gripper=gripper)

    @classmethod
    def wrap(cls, inner: Arm, attrs: dict | None = None, name: str = "guarded-arm", gripper=None) -> Self:
        """Wrap an arm in-process (no viam-server module needed), e.g. an Arm client from RobotClient."""
        attrs = {"arm": getattr(inner, "name", "arm"), **(attrs or {})}
        self = cls(name)
        self.inner = inner
        self.base_joint = float(attrs.get("base_joint_speed_deg_s", C.BASE_JOINT_SPEED_DEG_S))
        self.base_tcp = float(attrs.get("base_tcp_speed_mm_s", C.BASE_TCP_SPEED_MM_S))
        self.hold_wait_s = float(attrs.get("hold_wait_s", 600))
        log = os.path.join(C.LOG_DIR, f"guarded-arm-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        try:
            self.c = ReflexController(ViamArmActuator(self.inner, gripper), log_path=log)
        except OSError:
            self.c = ReflexController(ViamArmActuator(self.inner, gripper))
        self.c.listeners.append(self._on_reflex_event)
        self._inflight = 0
        self._through_ok = True   # does the driver support MoveThroughJointPositions + MoveOptions?
        self._tasks = []
        if attrs.get("watchdog", True):
            self._tasks.append(asyncio.get_event_loop().create_task(HoldWatchdog(self.c, self.inner).run()))
        LOGGER.info(f"guarded-arm wrapping '{attrs['arm']}'")
        return self

    async def close(self):
        for t in self._tasks:
            t.cancel()

    def _on_reflex_event(self, event, state):
        # A speed change while a move is running: stop it, and _guarded() re-issues at the new speed.
        if event == "speed" and self._inflight:
            asyncio.get_event_loop().create_task(ViamArmActuator(self.inner).hard_stop())

    # ------------------------------------------------------------------ the gate
    async def _guarded(self, do_move):
        """Run do_move() under the reflex: wait while held, and if STOP / a nudge / a speed change
        interrupts it, wait for release and run it again with the new speed and offset."""
        while True:
            if not await self.c.wait_until_released(self.hold_wait_s):
                raise RuntimeError("reflex layer is holding the arm (say 'continue')")
            epoch = self.c.epoch
            self._inflight += 1
            try:
                result = await do_move()
            except Exception as e:
                if self.c.epoch != epoch:
                    continue           # interrupted by the reflex, not a real failure
                if "CANCELLED" in str(e):
                    # Someone else stopped the arm (Viam app, another client, the driver). Treat it as a
                    # STOP: hold, and carry on only after "continue". Never just keep going.
                    LOGGER.warning("arm move was cancelled outside the reflex layer; holding")
                    await self.c.stop(why="arm stopped outside the reflex layer", source="driver")
                    continue
                raise
            finally:
                self._inflight -= 1
            if self.c.epoch != epoch:
                continue
            return result

    # ------------------------------------------------------------------ motion
    async def move_to_position(self, pose: Pose, *, extra=None, timeout=None, **kwargs):
        async def go():
            x, y, z = self.c.apply_offset((pose.x, pose.y, pose.z))
            if not in_workspace((x, y, z)):
                raise ValueError(f"reflex layer: target x={x:.0f} y={y:.0f} z={z:.0f} is outside WORKSPACE_BOX")
            target = Pose(x=x, y=y, z=z, o_x=pose.o_x, o_y=pose.o_y, o_z=pose.o_z, theta=pose.theta)
            s = self.c.speed_scale
            if s >= 0.99:
                return await self.inner.move_to_position(target, extra=extra, timeout=timeout)
            # Slow: paced straight-line sub-steps at base_tcp * scale.
            cur = await self.inner.get_end_position()
            d = ((target.x - cur.x) ** 2 + (target.y - cur.y) ** 2 + (target.z - cur.z) ** 2) ** 0.5
            speed = self.base_tcp * s
            step = max(5.0, speed * 0.25)
            n = max(1, int(d // step) + 1)
            for i in range(1, n + 1):
                a = i / n
                p = Pose(x=cur.x + a * (target.x - cur.x), y=cur.y + a * (target.y - cur.y),
                         z=cur.z + a * (target.z - cur.z), o_x=target.o_x, o_y=target.o_y,
                         o_z=target.o_z, theta=target.theta)
                t0 = time.monotonic()
                await self.inner.move_to_position(p, extra=extra, timeout=timeout)
                await asyncio.sleep(max(0.0, (d / n) / speed - (time.monotonic() - t0)))
        return await self._guarded(go)

    async def _slow_joint_move(self, target: list[float], extra, timeout):
        cap = self.base_joint * self.c.speed_scale
        if self._through_ok:
            try:
                return await self.inner.move_through_joint_positions(
                    [JointPositions(values=target)], MoveOptions(max_vel_degs_per_sec=cap),
                    extra=extra, timeout=timeout)
            except NotImplementedError:
                self._through_ok = False
            except Exception as e:
                if "unimplemented" in str(e).lower() or "not implemented" in str(e).lower():
                    self._through_ok = False
                    LOGGER.warning("driver lacks MoveThroughJointPositions; using paced sub-steps")
                else:
                    raise
        cur = list((await self.inner.get_joint_positions()).values)
        d = max(abs(a - b) for a, b in zip(target, cur)) if cur else 0.0
        n = max(1, int(d // max(1.0, cap * 0.2)) + 1)
        for i in range(1, n + 1):
            a = i / n
            t0 = time.monotonic()
            await self.inner.move_to_joint_positions(
                JointPositions(values=[c + a * (t - c) for c, t in zip(cur, target)]), extra=extra, timeout=timeout)
            await asyncio.sleep(max(0.0, (d / n) / cap - (time.monotonic() - t0)))

    async def move_to_joint_positions(self, positions: JointPositions, *, extra=None, timeout=None, **kwargs):
        target = list(positions.values)

        async def go():
            if self.c.speed_scale >= 0.99:
                return await self.inner.move_to_joint_positions(positions, extra=extra, timeout=timeout)
            return await self._slow_joint_move(target, extra, timeout)
        return await self._guarded(go)

    async def move_through_joint_positions(self, positions: list[JointPositions], options: MoveOptions | None = None,
                                           *, extra=None, timeout=None, **kwargs):
        async def go():
            opts = MoveOptions()
            if options is not None:
                opts.CopyFrom(options)
            s = self.c.speed_scale
            if s < 0.99:
                cap = self.base_joint * s
                if opts.HasField("max_vel_degs_per_sec"):
                    cap = min(cap, opts.max_vel_degs_per_sec * s)
                opts.max_vel_degs_per_sec = cap
                del opts.max_vel_degs_per_sec_joints[:]
            # Re-issue from where we are: drop waypoints we already passed? Keep it simple: run all.
            return await self.inner.move_through_joint_positions(positions, opts, extra=extra, timeout=timeout)
        return await self._guarded(go)

    async def move_through_joint_positions_streamed(self, batches, *, extra=None, timeout=None, **kwargs):
        if not await self.c.wait_until_released(self.hold_wait_s):
            raise RuntimeError("reflex layer is holding the arm")
        s = self.c.speed_scale   # fixed for the stream; a STOP still cuts it via the raw arm

        async def stretched():
            async for batch in batches:
                out = []
                for p in batch:
                    cons = p.constraints
                    if cons is not None and s < 0.99:
                        cons = Arm.KinematicConstraints(
                            velocities=[v * s for v in cons.velocities],
                            accelerations=None if cons.accelerations is None else [a * s * s for a in cons.accelerations])
                    out.append(Arm.TrajectoryPoint(time=timedelta(seconds=p.time.total_seconds() / s),
                                                   positions=p.positions, constraints=cons))
                yield out
        async for upd in self.inner.move_through_joint_positions_streamed(stretched(), extra=extra, timeout=timeout):
            yield upd

    async def stop(self, *, extra=None, timeout=None, **kwargs):
        await self.inner.stop(extra=extra, timeout=timeout)

    # ------------------------------------------------------------------ pass-through
    async def get_end_position(self, *, extra=None, timeout=None, **kwargs) -> Pose:
        return await self.inner.get_end_position(extra=extra, timeout=timeout)

    async def get_joint_positions(self, *, extra=None, timeout=None, **kwargs) -> JointPositions:
        return await self.inner.get_joint_positions(extra=extra, timeout=timeout)

    async def is_moving(self) -> bool:
        return await self.inner.is_moving()

    async def get_kinematics(self, *, extra=None, timeout=None, **kwargs):
        return await self.inner.get_kinematics(extra=extra, timeout=timeout, **kwargs)

    async def get_3d_models(self, *, extra=None, timeout=None, **kwargs):
        return await self.inner.get_3d_models(extra=extra, timeout=timeout)

    async def get_geometries(self, *, extra=None, timeout=None, **kwargs):
        return await self.inner.get_geometries(extra=extra, timeout=timeout)

    async def set_manual_mode(self, manual_mode: bool, enabled_for: int = 0, *, extra=None, timeout=None, **kwargs):
        return await self.inner.set_manual_mode(manual_mode, enabled_for, extra=extra, timeout=timeout)

    async def get_manual_mode(self, *, extra=None, timeout=None, **kwargs) -> bool:
        return await self.inner.get_manual_mode(extra=extra, timeout=timeout)

    async def get_properties(self, *, extra=None, timeout=None, **kwargs):
        return await self.inner.get_properties(extra=extra, timeout=timeout)

    async def do_command(self, command: Mapping[str, Any], *, timeout=None, **kwargs) -> Mapping[str, Any]:
        if "reflex" in command:
            return await self.c.do_command(dict(command))
        return await self.inner.do_command(command, timeout=timeout)
