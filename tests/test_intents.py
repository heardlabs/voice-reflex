import pytest

from reflex.intents import parse, spot_stop
from reflex.llm import _canonical_to_intents


def kinds(text, last=None):
    return [i.kind for i in parse(text, last)]


def delta(text, last=None):
    return next(i.delta for i in parse(text, last) if i.kind == "nudge")


@pytest.mark.parametrize("t", ["stop", "Stop!", "STOP STOP", "wait", "hold on a sec", "whoa", "freeze",
                               "no no no", "okay sto- stop", "please stop now", "don't move"])
def test_stop_spotted(t):
    assert spot_stop(t)


@pytest.mark.parametrize("t", ["", "pick up the cup", "nonstop", "stopwatch", "don't stop", "keep going"])
def test_not_stop(t):
    assert not spot_stop(t)


def test_resume_and_speed():
    assert kinds("continue") == ["resume"]
    assert kinds("okay go ahead") == ["resume"]
    assert kinds("slow down") == ["speed_mul"]          # not a "down" nudge
    assert kinds("speed up") == ["speed_mul"]           # not an "up" nudge
    assert kinds("hold up") == ["stop"]                 # not an "up" nudge
    assert parse("half speed")[0].value == 0.5
    assert parse("go 30 percent")[0].value == 0.3
    assert kinds("normal speed") == ["speed_set"]
    assert kinds("careful") == ["speed_mul"]


def test_nudges():
    assert delta("left a bit") == (0, 30, 0)
    assert delta("move right 2 cm") == (0, -20, 0)
    assert delta("up five millimeters") == (0, 0, 5)
    assert delta("a tiny bit forward") == (15, 0, 0)
    assert delta("up and to the left") == (0, 30, 30)
    assert delta("you're too far left") == (0, -30, 0)   # too far left -> go right
    assert delta("down 50 cm") == (0, 0, -150)           # capped at MAX_NUDGE_MM
    assert delta("more", last=(0, 30, 0)) == (0, 30, 0)
    assert kinds("more") == []                           # nothing to repeat


def test_combined_and_misc():
    assert kinds("stop, left a bit") == ["stop", "nudge"]
    assert kinds("undo that") == ["undo"]
    assert kinds("go back to where you were") == ["undo"]
    assert kinds("reset corrections") == ["reset"]
    assert kinds("what a nice robot") == []


def test_llm_output_is_bounded():
    assert [i.kind for i in _canonical_to_intents("left 20 mm ; slower", None)] == ["nudge", "speed_mul"]
    assert _canonical_to_intents("none", None) == []
    # the LLM may not stop or resume the arm; only voice keywords and keys can
    assert _canonical_to_intents("stop ; continue", None) == []
    assert all(i.source == "llm" for i in _canonical_to_intents("up 10 mm", None))


def test_common_mishearings():
    # Whisper heard "up two centimeters" as "Up to the centimeter."
    assert delta("Up to the centimeter.") == (0, 0, 20)
    assert delta("up a centimeter") == (0, 0, 10)
    # "Right, stop" (said "nice, stop") must only stop, not also move right
    assert kinds("Right, stop.") == ["stop"]
    assert kinds("stop, left a bit") == ["stop", "nudge"]
    assert delta("stop, left a bit") == (0, 30, 0)
    assert kinds("slow down, stop") == ["stop", "speed_mul"]


def test_chatter_guard():
    """Real transcripts of people talking near the mic."""
    kinds = lambda s: [i.kind for i in parse(s)]
    # "Stop moving" misheard as "I start moving" must not release the arm
    assert kinds("I start moving.") == []
    # stop and continue in one breath: stop wins
    assert kinds("I added stop and continue.") == ["stop"]
    # bystander chatter doesn't nudge
    assert kinds("Can you go down, hit the table?") == []
    assert kinds("You're not gonna do this, no, no, no, no, no, no, no, no.") == ["stop"]
    # real commands still work
    assert kinds("Let's continue.") == ["resume"]
    assert kinds("Continue.") == ["resume"]
    assert kinds("Up, two centimeters.") == ["nudge"]
    assert kinds("Up to a centimeter.") == ["nudge"]
    assert kinds("Right 20 centimeter.") == ["nudge"]
    assert kinds("Move down.") == ["nudge"]
    assert kinds("And slow, and slow, slow.") == ["speed_mul"]
    assert kinds("Up, up, up.") == ["nudge"]
