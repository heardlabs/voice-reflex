# voice-reflex

A local, policy-agnostic voice reflex for any Viam arm. Whatever is driving the arm (a learned policy,
a script, teleop), you can say **"stop"**, **"slower"**, **"left a bit"** or **"continue"** and the arm
reacts, without that controller knowing anything about voice.

```
 microphone ─► VAD ─┬─► small Whisper on partial audio ─► stop keyword ───────────► STOP (no LLM, ever)
                    └─► Whisper per utterance ─► rules parser ─► (optional LLM rewrite) ─► slow / nudge / resume
                                                                   │
 policy / script / teleop ─► guarded-arm ─► gate ──────────────────┴─► your arm driver
                                        held? speed? offset?
```

**Stop never waits for an LLM.** It is a keyword match on partial transcripts and calls `arm.stop()` on
the arm driver directly. While held, a watchdog re-stops the arm if anything else tries to move it.

Works with any arm that implements the Viam arm API, any microphone the OS can see, any Viam
`audio_out` speaker, and (optionally) any LLM. Everything runs offline by default.

## Viam module

Registry module **`heard:voice-reflex`**, with two models:

| Model | API | What it does |
|---|---|---|
| `heard:voice-reflex:guarded-arm` | `rdk:component:arm` | Wraps your arm. Holds, slows and offsets motion on reflex commands. |
| `heard:voice-reflex:listener` | `rdk:service:generic` | Listens on a microphone and sends stop / slow / correct commands. |

Add the module from the registry, then:

```json
"components": [
  { "name": "guarded-arm", "api": "rdk:component:arm", "model": "heard:voice-reflex:guarded-arm",
    "attributes": { "arm": "my-arm" } }
],
"services": [
  { "name": "voice-listener", "api": "rdk:service:generic", "model": "heard:voice-reflex:listener",
    "attributes": { "arm": "my-arm", "guarded_arm": "guarded-arm" } }
]
```

Point your policy, script or teleop at `guarded-arm` instead of `my-arm`. Leave out `guarded_arm` on the
listener (and the guarded-arm component) to run in **sidecar mode**: stop, hold and nudges are applied to
the raw arm, with no change to whatever drives it.

| | Sidecar | Guarded arm |
|---|---|---|
| Changes to your controller | none | use a different component name |
| Stop / hold / continue | yes | yes, and an interrupted move is re-issued on "continue" |
| Nudges ("left a bit") | yes (moves the tool) | yes, and the offset is added to every later Cartesian target |
| Slow down | no | yes: joint velocity cap, time-stretched trajectories, paced Cartesian steps |

### Attributes

**guarded-arm**

| Attribute | Default | |
|---|---|---|
| `arm` | required | the arm driver to wrap |
| `gripper` | none | gripper component for "open the gripper" / "grab it" |
| `base_joint_speed_deg_s`, `base_tcp_speed_mm_s` | 60, 150 | what 100% speed means |
| `hold_wait_s` | 600 | how long a move waits while held before it errors |
| `watchdog` | true | re-stop the arm if anything moves it while held |

**listener**

| Attribute | Default | |
|---|---|---|
| `arm` | required | the arm driver; stop always goes straight to it |
| `guarded_arm` | none | route slow-down, corrections and poses through it |
| `gripper` | none | sidecar mode only (otherwise set it on guarded-arm) |
| `speaker` | none | an `audio_out` component for talk-back ("Stopped.", "Left 3 centimeters."). The mic is muted while it talks; a barge-in louder than its own voice still gets through, so stop always works |
| `tts_engine` | auto | `piper` (`pip install piper-tts` and a voice at `piper_voice`), `espeak` (`espeak-ng` installed), or `none` |
| `mic_device` | system default | substring of the input device name, or its index |
| `listen` | true | set false to drive it only through DoCommand |
| `max_command_words` | 6 | longer sentences are treated as conversation: only a stop word counts |
| `command_prefix` | none | wake word required for every command except stop |
| `aliases` | none | your own phrases, e.g. `"cut=>stop;park=>go home"` |
| `direction_map` | `left=+y,right=-y,forward=+x,back=-x,up=+z,down=-z` | spoken direction to base-frame axis |
| `workspace_box` | none | `"xmin,xmax,ymin,ymax,zmin,zmax"` in mm, base frame |
| `nudge_mm`, `max_nudge_mm`, `max_offset_mm` | 30, 150, 200 | correction sizes and caps |
| `whisper_model`, `spotter_whisper_model` | base.en, tiny.en | speech models |
| `llm_backend` | none | optional free-form corrections, see below (never used for stop) |

Every knob in `reflex/config.py` is accepted in snake_case on either model, and a misspelled attribute is
rejected. Requirements: Linux (amd64/arm64) or macOS, Python 3.10+, PortAudio (`libportaudio2`) for the
mic, and network on first start to fetch packages and speech models.

### DoCommand

On `guarded-arm`: `{"reflex": "stop" | "resume" | "status" | "undo" | "reset"}`,
`{"reflex": "speed", "scale": 0.3}`, `{"reflex": "nudge", "delta_mm": [0, 30, 0]}`,
`{"reflex": "rotate", "deg": 20}`, `{"reflex": "gripper", "open": true}`,
`{"reflex": "save_pose" | "goto", "name": "pick"}`, `{"reflex": "say", "text": "left a bit"}`.

On the listener: `{"status": true}` (mode, listener health, mic level, stop latency, arm state, talk-back),
`{"say": "left a bit"}`, and the same `{"reflex": ...}` verbs.

## What you can say

| Say | Does |
|---|---|
| stop, wait, hold on, freeze, whoa, pause, don't move | hard stop and hold |
| continue, go on, keep going, carry on, go ahead | release the hold |
| slower, slow down, careful, gently / faster, speed up | ×0.5 / ×2 speed |
| a bit slower, much slower (and faster) | ×0.7 / ×0.25 speed |
| half speed, 30 percent, normal speed | set speed |
| left / right / forward / back / up / down (+ "a bit", "a tiny bit", "a lot", "2 cm", "5 millimeters") | move the tool by that much (capped) |
| "up and to the left", "too far left" (= go right), "more" (repeat last) | combined / inverted / repeated nudges |
| undo / reset corrections | undo the last nudge / clear the offset |
| rotate left 20 degrees, turn the wrist clockwise, a quarter turn | turn the last joint (capped at 90°; `rotate_sign` flips it) |
| open the gripper, let go, release / close, grab it | gripper |
| remember this as pick / go to pick, go home | save the current pose by name / move back to it |
| what are you doing?, status | reports hold state, speed, offset and saved poses |

Spoken moves (nudges, rotation, "go to") work while stopped and leave the arm stopped. Anything else is
ignored, unless you turn on the optional LLM.

## Safety

- Stop is a keyword match on partial audio, sent straight to the arm driver. No LLM, no network
  round trip to a model, no parser in the way. Stop words win over everything else in the same sentence.
- While held, a watchdog re-stops the arm if anything else moves it.
- Long sentences (over `max_command_words`) can only stop the arm, so nearby conversation can't move or
  release it. `command_prefix` adds a wake word for everything except stop.
- Every correction is capped (`max_nudge_mm`, `max_offset_mm`, `max_rotate_deg`), and `workspace_box`
  clamps spoken moves and refuses guarded Cartesian targets outside it.

This is a convenience layer, not a safety-rated stop. Keep your hardware e-stop in reach.

## Optional LLM corrections

An LLM can rewrite free-form speech ("a smidge toward the mug") into the commands above. It never drives
the arm directly: its output goes back through the same parser and caps, and it can't stop or resume.

| `llm_backend` | Settings |
|---|---|
| `none` (default) | rules only, offline |
| `http` | any OpenAI-compatible chat endpoint (hosted API, Ollama, vLLM, LM Studio, llama.cpp server): `llm_url`, `llm_model`, `llm_api_key` if needed |
| `command` | any CLI that reads the prompt on stdin and prints the answer: `llm_command`, e.g. `"ollama run llama3.2"` |
| `anthropic` | the Anthropic API (`pip install anthropic`, `ANTHROPIC_API_KEY`) |
| `claude-cli` | the `claude` CLI on the same machine, signed in once |

Keep API keys in environment variables or your machine's secrets, not in shared config.

## Running outside viam-server

`reflex_run.py` runs the same listener as a standalone process on any machine that can reach the robot
through the Viam SDK (the robot's own computer or a laptop):

```bash
git clone https://github.com/heardlabs/voice-reflex.git && cd voice-reflex
./setup.sh                          # venv, dependencies, speech models
cp vars.env.example vars.env        # fill in VIAM_ADDRESS, VIAM_API_KEY, VIAM_API_KEY_ID, ARM_NAME
set -a; source vars.env; set +a; . .venv/bin/activate

python reflex_run.py --list-devices # pick a mic; MIC_DEVICE matches by name substring or index
python reflex_run.py --dry          # no arm: say "stop", "left a bit", "slower" and watch the log
python reflex_run.py --fake         # simulated arm
python reflex_run.py                # real arm, sidecar mode (GUARDED_ARM_NAME set = guarded mode)
python reflex_run.py --demo --span 100   # shuttles the tool ±100 mm through the reflex; starts held
```

Over the network, stop adds the round trip to the robot on top of speech detection; the log's
`stop_call_ms` shows it. Don't run `reflex_run.py` and the listener service on the same mic at once, or
both will act on what they hear. Logs (one JSON line per event, with timings) go to `~/reflex-logs/`
(`REFLEX_LOG_DIR`).

## Tuning

If "left" moves the wrong way, change `direction_map` for your arm's base frame. Other useful knobs:
`slow_factor`, `min_speed_scale`, `speech_start_ms`, `partial_every_ms`, `barge_in` (`keyword`, or
`yield` to pause on any speech and resume if it wasn't a command). See `reflex/config.py` for all of them.

## Extending

- **Other speech models.** `reflex/listener.py` needs only two callables: a fast transcriber for partials
  (stop spotting) and a full transcriber per utterance. You can also call `sink.stop()` /
  `sink.handle_text()` from your own audio stack.
- **Other actuators.** `reflex/core.py` drives anything with the small actuator interface in
  `reflex/actuators.py` (`hard_stop`, `nudge`, `rotate`, `gripper`, `get_pose`, `move_to_pose`).

## Layout

| Path | What |
|---|---|
| `reflex/core.py` | state machine (held, speed scale, offset) and the gate a controller passes through |
| `reflex/intents.py` | stop spotter and offline rules grammar |
| `reflex/llm.py` | optional LLM rewrite backends |
| `reflex/audio.py`, `reflex/listener.py` | mic capture, VAD, fast and full speech paths |
| `reflex/talk.py` | optional talk-back: TTS, narrator, echo guard |
| `reflex/actuators.py` | Viam arm actuator, hold watchdog, remote sink, simulated arm |
| `reflex/guarded_arm.py`, `reflex/voice_service.py`, `main.py` | the two module models |
| `meta.json`, `run.sh`, `build.sh` | registry packaging |
| `reflex_run.py` | standalone runner |

## Tests

```bash
python -m pytest     # offline: parser, controller, both module models against a simulated arm, listener, talk-back
```

## License

Apache-2.0
