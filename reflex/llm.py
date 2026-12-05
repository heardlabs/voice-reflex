"""Optional: free-form corrections ("a smidge towards the mug", "you're overshooting, ease off").

The LLM never drives the arm. It only rewrites what the user said into the same small canonical
grammar the offline rules parser understands, and the rules parser (with all its caps) does the rest.
STOP never goes through here.

Backends (LLM_BACKEND). Any model that can follow a short system prompt works:
  none        default. Unmatched utterances are ignored.
  http        any OpenAI-compatible chat endpoint: a hosted API, Ollama, vLLM, LM Studio, llama.cpp
              server... Set LLM_URL (e.g. http://localhost:11434/v1), LLM_MODEL, and LLM_API_KEY if needed.
  command     any command line that reads the prompt on stdin and prints the answer, e.g.
              LLM_COMMAND="ollama run llama3.2" or "llm -m my-model".
  anthropic   the Anthropic API via the `anthropic` package (ANTHROPIC_API_KEY). Alias: api.
  claude-cli  `claude -p` (Claude Code) on this machine, signed in once with `claude login`.
"""
from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import urllib.request

from . import config as C
from .intents import Intent, parse

SYSTEM = """You translate spoken corrections for a robot arm into a tiny command language.
Reply with ONLY one line containing one or more of these commands separated by " ; ", or the single word none:
  stop | continue | slower | faster | speed N percent | left N mm | right N mm | forward N mm | back N mm | up N mm | down N mm | undo | reset corrections
  | rotate left N degrees | rotate right N degrees | open gripper | close gripper | go to NAME | remember this as NAME
Directions are from the speaker's point of view: forward = away from the speaker, back = toward the speaker.
Keep every distance between 5 and 150 mm. "a bit" is about 30 mm, "a tiny bit" about 10 mm, "a lot" about 80 mm.
If the speech is not an instruction to the robot, reply none."""


def _canonical_to_intents(line: str, last_nudge) -> list[Intent]:
    line = line.strip().splitlines()[0] if line.strip() else "none"
    if line.lower().startswith("none"):
        return []
    out = []
    for part in line.split(";"):
        for it in parse(part, last_nudge, require_prefix=False):
            it.source = "llm"
            if it.kind != "stop":          # the LLM is not allowed to stop or resume the arm; voice/keys do that
                out.append(it)
    return [i for i in out if i.kind != "resume"]


class ClaudeCLI:
    def __init__(self, model=None):
        self.bin = shutil.which("claude")
        if not self.bin:
            raise RuntimeError("`claude` CLI not found. Install Claude Code, then run `claude login` once.")
        self.model = model or C.LLM_MODEL or "opus"

    async def _ask(self, text: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            self.bin, "-p", "--model", self.model, "--effort", "low", "--tools", "",
            "--system-prompt", SYSTEM, "--output-format", "text", f"Spoken: {text}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), C.LLM_TIMEOUT_S)
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError("claude CLI timed out")
        if proc.returncode != 0:
            raise RuntimeError(err.decode()[-300:])
        return out.decode().strip()

    async def interpret(self, text, last_nudge=None) -> list[Intent]:
        try:
            line = await self._ask(text)
        except Exception as e:
            print(f"[llm] claude-cli failed: {e}")
            return []
        print(f"[llm] {text!r} -> {line!r}")
        return _canonical_to_intents(line, last_nudge)


class ClaudeAPI:
    def __init__(self, model=None):
        import anthropic

        self.client = anthropic.AsyncAnthropic()
        self.model = model or C.LLM_MODEL or "claude-opus-5-5"

    async def interpret(self, text, last_nudge=None) -> list[Intent]:
        try:
            resp = await asyncio.wait_for(self.client.messages.create(
                model=self.model, max_tokens=1024, system=SYSTEM,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": f"Spoken: {text}"}]), C.LLM_TIMEOUT_S)
        except Exception as e:
            print(f"[llm] api call failed: {e}")
            return []
        if resp.stop_reason == "refusal":
            return []
        line = "".join(b.text for b in resp.content if b.type == "text").strip()
        print(f"[llm] {text!r} -> {line!r}")
        return _canonical_to_intents(line, last_nudge)


class _Base:
    label = "llm"

    async def _ask(self, text: str) -> str:
        raise NotImplementedError

    async def interpret(self, text, last_nudge=None) -> list[Intent]:
        try:
            line = await asyncio.wait_for(self._ask(text), C.LLM_TIMEOUT_S)
        except Exception as e:
            print(f"[llm] {self.label} failed: {e!r}")
            return []
        print(f"[llm] {text!r} -> {line!r}")
        return _canonical_to_intents(line, last_nudge)


class HttpLLM(_Base):
    """OpenAI-compatible POST {LLM_URL}/chat/completions."""
    label = "http"

    def __init__(self):
        if not C.LLM_URL:
            raise RuntimeError("set LLM_URL, e.g. http://localhost:11434/v1")
        if not C.LLM_MODEL:
            raise RuntimeError("set LLM_MODEL")
        self.url = C.LLM_URL.rstrip("/") + "/chat/completions"

    def _post(self, text):
        body = json.dumps({"model": C.LLM_MODEL, "temperature": 0, "max_tokens": 64, "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Spoken: {text}"}]}).encode()
        headers = {"Content-Type": "application/json"}
        if C.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {C.LLM_API_KEY}"
        req = urllib.request.Request(self.url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=C.LLM_TIMEOUT_S) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()

    async def _ask(self, text):
        return await asyncio.get_running_loop().run_in_executor(None, self._post, text)


class CommandLLM(_Base):
    """Runs LLM_COMMAND with the system prompt and the utterance on stdin."""
    label = "command"

    def __init__(self):
        if not C.LLM_COMMAND:
            raise RuntimeError('set LLM_COMMAND, e.g. "ollama run llama3.2"')
        self.argv = shlex.split(C.LLM_COMMAND)
        if not shutil.which(self.argv[0]):
            raise RuntimeError(f"{self.argv[0]!r} not found")

    async def _ask(self, text):
        proc = await asyncio.create_subprocess_exec(
            *self.argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await proc.communicate(f"{SYSTEM}\n\nSpoken: {text}\n".encode())
        except asyncio.CancelledError:
            proc.kill()
            raise
        if proc.returncode != 0:
            raise RuntimeError(err.decode()[-300:])
        lines = [ln.strip() for ln in out.decode().splitlines() if ln.strip()]
        return lines[-1] if lines else "none"


def make_llm(name=None):
    name = name or C.LLM_BACKEND
    if name in ("", "none"):
        return None
    try:
        return {"http": HttpLLM, "command": CommandLLM, "anthropic": ClaudeAPI, "api": ClaudeAPI,
                "claude-cli": ClaudeCLI}[name]()
    except Exception as e:
        print(f"[llm] {name} unavailable ({e}); continuing with rules only")
        return None
