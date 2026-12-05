"""Run the reflex layer.

  python reflex_run.py --list-devices          # find your microphone
  python reflex_run.py --dry                   # mic + speech only, no arm: check what it hears
  python reflex_run.py --demo                  # real arm: built-in back-and-forth motion to interrupt
  python reflex_run.py                         # real arm, sidecar mode (you drive it by hand) (works with any controller)
  GUARDED_ARM_NAME=guarded-arm python reflex_run.py   # real arm, through the guarded-arm module
  python reflex_run.py --fake                  # simulated arm + simulated policy, with your voice
  python reflex_run.py --fake --no-mic         # same, typing instead of talking

Keyboard, in every mode:  Enter = STOP,  c = continue,  anything else = treated as a spoken command.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reflex import config as C  # noqa: E402
from reflex.actuators import FakeActuator, FakeArm, HoldWatchdog, RemoteSink, ViamArmActuator  # noqa: E402
from reflex.core import ReflexController  # noqa: E402
from reflex.llm import make_llm  # noqa: E402


async def keyboard(sink, llm):
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if line == "":           # stdin closed (e.g. running under nohup): keep running on voice alone
            await asyncio.Event().wait()
        line = line.strip()
        if line == "":
            await sink.stop(why="Enter key", source="key")
        elif line.lower() in ("c", "continue", "go"):
            await sink.resume(source="key")
        elif line.lower() in ("q", "quit", "exit"):
            return
        else:
            await sink.handle_text(line, llm=llm, source="typed")


async def fake_policy(arm: FakeArm, c: ReflexController):
    """Stands in for any controller: shuttles between two points forever, asking the gate first.
    A real policy using the guarded-arm component gets exactly this behaviour without code changes."""
    waypoints = [(450.0, -150.0, 250.0), (450.0, 150.0, 250.0)]
    # Like the guarded-arm component: a speed change interrupts the current move so it is re-issued slower.
    c.listeners.append(lambda ev, st: ev == "speed" and asyncio.get_running_loop().create_task(arm.stop()))
    i = 0
    last_print = 0.0
    while True:
        await c.wait_until_released()
        goal = c.apply_offset(waypoints[i % 2])
        epoch = c.epoch
        done = await arm.move_to(goal, c.speed_scale)
        if done and c.epoch == epoch:
            i += 1
        if time.time() - last_print > 1.5:
            last_print = time.time()
            print(f"[fake-policy] tool at {[round(v) for v in arm.xyz]}  speed={c.speed_scale:.2f}", flush=True)
        await asyncio.sleep(0.05)


async def demo_policy(g, span_mm: float):
    """A stand-in 'policy' for arms that are only driven by hand: shuttles the tool left and right
    around where it starts, through the guarded wrapper (so hold, slow and corrections all apply).
    Starts HELD: say "continue" (or press c) to start it."""
    from viam.proto.common import Pose

    p0 = await g.inner.get_end_position()
    ends = [Pose(x=p0.x, y=p0.y + s * span_mm, z=p0.z, o_x=p0.o_x, o_y=p0.o_y, o_z=p0.o_z, theta=p0.theta)
            for s in (1, -1)]
    print(f"[demo] will shuttle y between {p0.y - span_mm:.0f} and {p0.y + span_mm:.0f} mm at "
          f"x={p0.x:.0f} z={p0.z:.0f}. HELD now: say 'continue' or press c to start.", flush=True)
    await g.c.stop(why="demo starts held", source="demo")
    i = 0
    while True:
        try:
            await g.move_to_position(ends[i % 2])  # blocks while held, re-issued after stop/nudge/speed change
        except Exception as e:                      # e.g. a joint limit or planning failure: hold, don't crash
            print(f"[demo] move failed: {e}. Holding; say 'continue' to retry.", flush=True)
            await g.c.stop(why=f"demo move failed: {e}", source="demo")
            continue
        i += 1
        p = await g.inner.get_end_position()
        print(f"[demo] reached x={p.x:.0f} y={p.y:.0f} z={p.z:.0f}  speed={g.c.speed_scale:.2f}", flush=True)
        await asyncio.sleep(0.3)


async def connect():
    from viam.components.arm import Arm
    from viam.robot.client import RobotClient

    if not (C.VIAM_ADDRESS and C.VIAM_API_KEY and C.VIAM_API_KEY_ID):
        raise SystemExit("Set VIAM_ADDRESS, VIAM_API_KEY, VIAM_API_KEY_ID in vars.env (machine page -> CONNECT -> Python SDK)")
    opts = RobotClient.Options.with_api_key(api_key=C.VIAM_API_KEY, api_key_id=C.VIAM_API_KEY_ID)
    machine = await RobotClient.at_address(C.VIAM_ADDRESS, opts)
    raw = Arm.from_robot(machine, C.ARM_NAME)
    guarded = Arm.from_robot(machine, C.GUARDED_ARM_NAME) if C.GUARDED_ARM_NAME else None
    return machine, raw, guarded


async def main(args):
    llm = make_llm(args.llm)
    tasks = []
    machine = None
    log = os.path.join(C.LOG_DIR, f"reflex-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")

    if args.fake:
        arm = FakeArm()
        sink = ReflexController(FakeActuator(arm), log_path=log)
        tasks.append(fake_policy(arm, sink))
        print("[mode] fake arm + fake policy")
    elif args.dry:
        sink = ReflexController(None, log_path=log)
        print("[mode] dry run: no arm, just shows what it would do")
    else:
        machine, raw, guarded = await connect()
        if args.demo:
            from reflex.guarded_arm import GuardedArm

            g = GuardedArm.wrap(raw)
            sink = g.c
            tasks.append(demo_policy(g, args.span))
            print(f"[mode] demo motion on '{C.ARM_NAME}' with the full reflex (stop, slow, nudge, offset)")
        elif guarded is not None:
            sink = RemoteSink(guarded, raw_arm=raw, llm=llm)
            print(f"[mode] guarded-arm module '{C.GUARDED_ARM_NAME}' (stop also goes straight to '{C.ARM_NAME}')")
        else:
            sink = ReflexController(ViamArmActuator(raw), log_path=log)
            tasks.append(HoldWatchdog(sink, raw).run())
            print(f"[mode] sidecar on '{C.ARM_NAME}': stop/hold + nudges. Route your policy through the "
                  "guarded-arm module to also get slow-down and offset corrections.")

    if not args.no_mic:
        from reflex.audio import Mic
        from reflex.listener import VoiceListener

        listener = VoiceListener(sink, llm=llm, barge_in=args.barge_in)
        mic = Mic(asyncio.get_running_loop(), args.mic or C.MIC_DEVICE).start()
        tasks.append(listener.run(mic))
    tasks.append(keyboard(sink, llm))
    print("Keys: Enter = STOP, c = continue, q = quit, or type a command like 'left 2 cm'.", flush=True)
    running = [asyncio.ensure_future(t) for t in tasks]
    try:
        done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            t.result()           # surface crashes
    finally:
        for t in running:
            t.cancel()
        if machine:
            await machine.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="simulated arm and policy")
    ap.add_argument("--demo", action="store_true",
                    help="real arm: run a built-in left/right shuttle motion to interrupt (starts held)")
    ap.add_argument("--span", type=float, default=100.0, help="--demo: shuttle +/- this many mm in y")
    ap.add_argument("--dry", action="store_true", help="no arm at all; print what would happen")
    ap.add_argument("--no-mic", action="store_true", help="keyboard only")
    ap.add_argument("--mic", help="input device index or name substring (default MIC_DEVICE)")
    ap.add_argument("--llm", choices=["none", "http", "command", "anthropic", "api", "claude-cli"],
                    help="override LLM_BACKEND")
    ap.add_argument("--barge-in", choices=["keyword", "yield"], default=C.BARGE_IN)
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()
    if a.list_devices:
        from reflex.audio import list_devices

        list_devices()
        sys.exit(0)
    try:
        asyncio.run(main(a))
    except KeyboardInterrupt:
        print("\nbye")
