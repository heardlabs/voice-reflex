"""The reflex state machine. Pure logic: knows nothing about microphones, Viam or policies.

    intents ──► ReflexController ──► Actuator.hard_stop() / Actuator.nudge(delta)
                     ▲   │
                     │   └── gate for policy commands: held? speed_scale? pose offset?
                     │
     anything that wants to move the arm asks the controller first
     (the guarded-arm Viam component does this for every call)

Rules:
  * STOP always wins: it calls the actuator's hard stop before doing anything else,
    and the arm stays held until someone says "continue".
  * Speed changes never move the arm by themselves.
  * A nudge interrupts whatever the policy is doing, moves the tool by a small, capped
    Cartesian delta, then hands control back (or stays held if it was held).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Protocol

from . import config as C
from .intents import Intent


class Actuator(Protocol):
    async def hard_stop(self) -> None: ...
    async def nudge(self, delta_mm: tuple, speed_scale: float) -> str: ...
    async def rotate(self, deg: float, speed_scale: float) -> str: ...
    async def gripper(self, open_: bool) -> str: ...
    async def get_pose(self) -> dict: ...
    async def move_to_pose(self, pose: dict, speed_scale: float) -> str: ...


@dataclass
class ReflexState:
    held: bool = False
    speed_scale: float = 1.0
    offset_mm: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    last_nudge: tuple | None = None
    nudging: bool = False
    stops: int = 0
    poses: dict = field(default_factory=dict)   # name -> {"x","y","z","o_x","o_y","o_z","theta"}

    def as_dict(self):
        return {"held": self.held, "speed_scale": round(self.speed_scale, 3),
                "offset_mm": [round(v, 1) for v in self.offset_mm], "nudging": self.nudging,
                "stops": self.stops, "poses": sorted(self.poses)}


class ReflexController:
    def __init__(self, actuator: Actuator | None = None, log_path: str | None = None, verbose=True):
        self.actuator = actuator
        self.state = ReflexState()
        self._released = asyncio.Event()
        self._released.set()
        self._nudge_lock = asyncio.Lock()
        self.verbose = verbose
        self.epoch = 0               # bumped by anything that should interrupt an in-flight policy move
        self.listeners = []          # callables(event_name, state_dict), e.g. to forward to a module
        self._log_f = None
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            self._log_f = open(log_path, "a")
        self._load_poses()

    # ------------------------------------------------------------------ saved poses
    @staticmethod
    def poses_file():
        return C.POSES_FILE or os.path.join(C.LOG_DIR, "poses.json")

    def _load_poses(self):
        try:
            with open(self.poses_file()) as f:
                self.state.poses = dict(json.load(f))
        except (OSError, ValueError):
            pass

    def _save_poses(self):
        try:
            os.makedirs(os.path.dirname(self.poses_file()) or ".", exist_ok=True)
            with open(self.poses_file(), "w") as f:
                json.dump(self.state.poses, f, indent=1)
        except OSError as e:
            print(f"[reflex] could not save poses: {e}")

    # ------------------------------------------------------------------ logging
    def log(self, kind, **kw):
        rec = {"t": round(time.time(), 3), "kind": kind, **kw, "state": self.state.as_dict()}
        line = json.dumps(rec, default=repr)
        if self._log_f:
            self._log_f.write(line + "\n")
            self._log_f.flush()
        if self.verbose:
            extra = " ".join(f"{k}={v}" for k, v in kw.items())
            print(f"[reflex {time.strftime('%H:%M:%S')}] {kind} {extra}  "
                  f"held={self.state.held} speed={self.state.speed_scale:.2f} "
                  f"offset={[round(v) for v in self.state.offset_mm]}", flush=True)

    def _emit(self, event):
        for fn in self.listeners:
            try:
                fn(event, self.state.as_dict())
            except Exception as e:  # a broken listener must never block a stop
                print(f"[reflex] listener error: {e}")

    # ------------------------------------------------------------------ the gate (for policies / wrappers)
    @property
    def held(self) -> bool:
        return self.state.held or self.state.nudging

    @property
    def speed_scale(self) -> float:
        return self.state.speed_scale

    async def wait_until_released(self, timeout: float | None = None) -> bool:
        if not self.held:
            return True
        try:
            await asyncio.wait_for(self._released.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def apply_offset(self, xyz):
        if not C.BIAS_POSE_TARGETS:
            return tuple(xyz)
        return tuple(v + o for v, o in zip(xyz, self.state.offset_mm))

    def _set_held(self, held: bool):
        self.state.held = held
        if self.held:
            self._released.clear()
        else:
            self._released.set()

    # ------------------------------------------------------------------ commands
    async def stop(self, why="stop", source="voice"):
        """Hold first, then hard-stop. Never awaits anything slow before the stop call."""
        self._set_held(True)
        self.epoch += 1
        self.state.stops += 1
        t0 = time.perf_counter()
        if self.actuator:
            await self.actuator.hard_stop()
        self.log("STOP", why=why, source=source, stop_call_ms=round((time.perf_counter() - t0) * 1000, 1))
        self._emit("stop")

    def stop_threadsafe(self, loop: asyncio.AbstractEventLoop, why="key"):
        """For keyboard / signal handlers running outside the event loop."""
        asyncio.run_coroutine_threadsafe(self.stop(why=why, source="key"), loop)

    async def resume(self, source="voice"):
        self._set_held(False)
        self.log("RESUME", source=source)
        self._emit("resume")

    async def set_speed(self, scale: float, source="voice"):
        new = max(C.MIN_SPEED_SCALE, min(1.0, scale))
        changed = abs(new - self.state.speed_scale) > 1e-3
        if changed:
            self.epoch += 1          # in-flight moves get re-issued at the new speed
        self.state.speed_scale = new
        self.log("SPEED", scale=round(self.state.speed_scale, 2), source=source,
                 **({} if changed else {"note": "unchanged"}))
        if changed:                  # an unchanged speed must not interrupt the current move
            self._emit("speed")

    async def nudge(self, delta, source="voice", record=True):
        delta = tuple(float(d) for d in delta)
        mag = sum(d * d for d in delta) ** 0.5
        if mag > C.MAX_NUDGE_MM:
            delta = tuple(d * C.MAX_NUDGE_MM / mag for d in delta)
        async def move():
            result = await self.actuator.nudge(delta, self.state.speed_scale) if self.actuator else "no actuator"
            if C.BIAS_POSE_TARGETS:
                off = [o + d for o, d in zip(self.state.offset_mm, delta)]
                om = sum(v * v for v in off) ** 0.5
                if om > C.MAX_OFFSET_MM:
                    off = [v * C.MAX_OFFSET_MM / om for v in off]
                self.state.offset_mm = off
            if record:
                self.state.last_nudge = delta
            return result
        return await self._manual("NUDGE", move, source, delta=[round(d) for d in delta])

    async def _manual(self, kind, move, source, **logkw):
        """Run a spoken move: interrupt the policy, move, then hand back (or stay held if held)."""
        async with self._nudge_lock:
            self.epoch += 1
            self.state.nudging = True
            self._released.clear()
            try:
                if self.actuator:
                    await self.actuator.hard_stop()        # interrupt the policy's current motion
                result = await move()
            except Exception as e:
                result = f"{kind.lower()} failed: {e}"
            finally:
                self.state.nudging = False
                self._set_held(self.state.held)
        self.log(kind, **logkw, result=result, source=source)
        self._emit(kind.lower())
        return result

    async def rotate(self, deg, source="voice"):
        deg = max(-C.MAX_ROTATE_DEG, min(C.MAX_ROTATE_DEG, float(deg)))

        async def move():
            return await self.actuator.rotate(deg, self.state.speed_scale) if self.actuator else "no actuator"
        return await self._manual("ROTATE", move, source, deg=round(deg, 1))

    async def gripper(self, open_: bool, source="voice"):
        # The gripper doesn't move the arm, so it doesn't interrupt the policy.
        result = "no actuator"
        try:
            if self.actuator:
                result = await self.actuator.gripper(bool(open_))
        except Exception as e:
            result = f"gripper failed: {e}"
        self.log("GRIPPER", action="open" if open_ else "close", result=result, source=source)
        self._emit("gripper")
        return result

    async def save_pose(self, name, source="voice"):
        if not self.actuator:
            result = "no actuator"
        else:
            try:
                self.state.poses[str(name)] = await self.actuator.get_pose()
                self._save_poses()
                result = "saved"
            except Exception as e:
                result = f"save failed: {e}"
        self.log("SAVE_POSE", name=name, result=result, source=source)
        self._emit("save_pose")
        return result

    async def goto(self, name, source="voice"):
        pose = self.state.poses.get(str(name))
        if pose is None:
            self.log("GOTO", name=name, result=f"no pose called {name!r}; say 'remember this as {name}' first",
                     source=source)
            return "unknown pose"

        async def move():
            return await self.actuator.move_to_pose(pose, self.state.speed_scale) if self.actuator else "no actuator"
        return await self._manual("GOTO", move, source, name=name)

    def status_text(self) -> str:
        s = self.state
        parts = ["holding" if s.held else "running", f"at {round(s.speed_scale * 100)} percent speed"]
        if any(abs(v) > 0.5 for v in s.offset_mm):
            parts.append("offset " + " ".join(f"{a} {round(v)}" for a, v in zip("xyz", s.offset_mm)) + " millimeters")
        if s.poses:
            parts.append("poses " + ", ".join(sorted(s.poses)))
        return ", ".join(parts)

    async def status(self, source="voice"):
        text = self.status_text()
        self.log("STATUS", text=text, source=source)
        self._emit("status")
        return text

    async def undo(self, source="voice"):
        if not self.state.last_nudge:
            self.log("UNDO", result="nothing to undo")
            return "nothing to undo"
        inv = tuple(-d for d in self.state.last_nudge)
        result = await self.nudge(inv, source=source, record=False)
        self.state.last_nudge = None
        return result

    async def reset(self, source="voice"):
        self.state.offset_mm = [0.0, 0.0, 0.0]
        self.state.last_nudge = None
        self.log("RESET", source=source)
        self._emit("reset")

    async def handle(self, intents: list[Intent]):
        """Apply intents in a safe order: stop first, then speed, then motion, then resume."""
        order = {"stop": 0, "speed_set": 1, "speed_mul": 1, "reset": 2, "undo": 3, "nudge": 3, "rotate": 3,
                 "gripper": 3, "goto": 3, "save_pose": 3, "status": 3, "resume": 4}
        for it in sorted(intents, key=lambda i: order.get(i.kind, 9)):
            if it.kind == "stop":
                if not self.state.held:
                    await self.stop(why=it.text or "stop", source=it.source)
            elif it.kind == "resume":
                await self.resume(source=it.source)
            elif it.kind == "speed_set":
                await self.set_speed(it.value, source=it.source)
            elif it.kind == "speed_mul":
                await self.set_speed(self.state.speed_scale * it.value, source=it.source)
            elif it.kind == "nudge":
                await self.nudge(it.delta, source=it.source)
            elif it.kind == "undo":
                await self.undo(source=it.source)
            elif it.kind == "reset":
                await self.reset(source=it.source)
            elif it.kind == "rotate":
                await self.rotate(it.value, source=it.source)
            elif it.kind == "gripper":
                await self.gripper(bool(it.value), source=it.source)
            elif it.kind == "goto":
                await self.goto(it.extra.get("name"), source=it.source)
            elif it.kind == "save_pose":
                await self.save_pose(it.extra.get("name"), source=it.source)
            elif it.kind == "status":
                await self.status(source=it.source)

    async def handle_text(self, text: str, llm=None, source="voice") -> list[Intent]:
        """Finished utterance -> rules parser -> (optional) LLM fallback -> apply."""
        from .intents import parse

        intents = parse(text, self.state.last_nudge)
        if not intents and len(text.split()) <= C.MAX_COMMAND_WORDS and llm is not None:
            intents = await llm.interpret(text, self.state.last_nudge)
        for i in intents:
            i.source = i.source if i.source != "rules" else source
        if intents:
            self.log("HEARD", text=text, intents=intents)
            await self.handle(intents)
        else:
            self.log("IGNORED", text=text)
        return intents

    # ------------------------------------------------------------------ remote control (DoCommand payloads)
    async def do_command(self, cmd: dict) -> dict:
        """Same verbs whether they arrive from a listener process, the Viam app or a policy:
        {"reflex": "stop"|"resume"|"reset"|"undo"|"status"}, {"reflex": "speed", "scale": 0.3},
        {"reflex": "speed_mul", "factor": 0.5},
        {"reflex": "nudge", "delta_mm": [0, 30, 0]}, {"reflex": "say", "text": "left a bit"},
        {"reflex": "rotate", "deg": 20}, {"reflex": "gripper", "open": true},
        {"reflex": "save_pose", "name": "pick"}, {"reflex": "goto", "name": "pick"}"""
        verb = cmd.get("reflex")
        src = cmd.get("source", "remote")
        if verb == "stop":
            await self.stop(why=cmd.get("why", "remote"), source=src)
        elif verb == "resume":
            await self.resume(source=src)
        elif verb == "speed":
            await self.set_speed(float(cmd["scale"]), source=src)
        elif verb == "speed_mul":
            await self.set_speed(self.state.speed_scale * float(cmd["factor"]), source=src)
        elif verb == "nudge":
            return {"ok": True, "result": await self.nudge(cmd["delta_mm"], source=src), "state": self.state.as_dict()}
        elif verb == "undo":
            return {"ok": True, "result": await self.undo(source=src), "state": self.state.as_dict()}
        elif verb == "reset":
            await self.reset(source=src)
        elif verb == "say":
            await self.handle_text(cmd["text"], source=src)
        elif verb == "rotate":
            return {"ok": True, "result": await self.rotate(float(cmd["deg"]), source=src), "state": self.state.as_dict()}
        elif verb == "gripper":
            return {"ok": True, "result": await self.gripper(bool(cmd["open"]), source=src), "state": self.state.as_dict()}
        elif verb == "goto":
            return {"ok": True, "result": await self.goto(cmd["name"], source=src), "state": self.state.as_dict()}
        elif verb == "save_pose":
            return {"ok": True, "result": await self.save_pose(cmd["name"], source=src), "state": self.state.as_dict()}
        elif verb == "status":
            return {"ok": True, "text": self.status_text(), "state": self.state.as_dict()}
        elif verb == "sync":   # mirror state from a listener process without moving anything
            self.state.speed_scale = float(cmd.get("speed_scale", self.state.speed_scale))
            self.state.offset_mm = list(cmd.get("offset_mm", self.state.offset_mm))
            if "held" in cmd:
                self._set_held(bool(cmd["held"]))
        return {"ok": True, "state": self.state.as_dict()}
