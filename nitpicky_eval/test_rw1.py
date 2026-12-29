"""The meaning, style and grammar checks for rewrites, on cases whose answer is known.

uv run --no-sync python -m nitpicky_eval.test_rw1
"""
from pathlib import Path
from unittest import skipUnless

from nitpicky_eval import rw1

SRC = "The meeting starts in the evening, so we can drive there after work."


@skipUnless(Path(rw1.NLI).exists(), f"{rw1.NLI} is not on this machine")
def test_meaning():
    kept, changed, dropped = rw1.meaning(
        [SRC] * 3,
        ["The meeting begins in the evening, which means we can drive over after work.",
         "The meeting starts in the morning, so we can drive there after work.",  # the case today's checks miss
         "The meeting starts in the evening."])  # half the information is gone: entailed one way only
    assert kept > rw1.MEANING_MIN > changed, (kept, changed)
    assert dropped < rw1.MEANING_MIN, dropped


@skipUnless(Path(rw1.STYLE).exists(), f"{rw1.STYLE} is not on this machine")
def test_style():
    casual = "honestly the movie was kinda boring, i almost fell asleep lol"
    same_voice, formal = rw1.style([casual] * 2, ["tbh the film was pretty dull, i nearly dozed off lol",
                                                  "The film was rather tedious; I very nearly fell asleep during it."])
    assert same_voice > formal, (same_voice, formal)


def test_grammar_added():
    added, fixed, clean = rw1.grammar_added(["She goes home every day. It is late.", "She go home every day.", "We left early."],
                                            ["She go home every day. It is late.", "She goes home every day.", "We went early."])
    assert added > 0 and fixed < 0 and clean == 0, (added, fixed, clean)


def test_usable():
    good = {"meaning": 0.9, "style": 0.9, "grammar_added": 0}
    src, out = SRC, "The meeting begins in the evening, which means we can drive over after work."
    assert rw1.usable(src, out, good)
    assert not rw1.usable(src, out + "<end_of-turn>", good)  # a chat-template tag left in the text
    assert not rw1.usable(src, out, {**good, "meaning": 0.4})
    assert not rw1.usable(src, out, {**good, "style": 0.7})
    assert not rw1.usable(src, out, {**good, "grammar_added": 1})
    assert not rw1.usable(src, SRC, good)  # rewrite.py's checks still apply: this one didn't rewrite


def test_student_prompt_matches_training():
    """The test machine's GGUF runs must ask exactly what the student was trained on (training/run_state.py, TASK=rewrite)."""
    from nitpicky_model.edits import PROMPTS
    from training.run_state import REWRITE_PROMPT
    from nitpicky_eval.rewrite import MODELS
    assert PROMPTS["voice-rewrite"] == REWRITE_PROMPT
    assert MODELS["nitpicky-rewriter-1.7b"]["format"] == "voice-rewrite"


def test_retry_choice():
    """RW5 S2: the retry is shown only if it passes the checks the extension can run; otherwise the first try stays."""
    from nitpicky_eval.rewrite import chosen
    src = "The meeting starts in the evening, so we can drive there after work."
    copy = src  # nearly unchanged: fails
    good = "The meeting begins in the evening, which means we can drive over once work is done."
    lost_not = "The meeting doesn't start in the evening, so we can't drive there after work."
    assert chosen(src, copy, good) == good
    assert chosen(src, copy, lost_not) == copy  # the retry fails too (negation changed): the first try stays


def test_stricter_checks():
    """A rewrite may not ADD the thread's AI words, hedges, or semicolons and colons.
    What the writer already wrote is never held against the rewrite."""
    from nitpicky_eval.rewrite import added_style_tells, passes
    src = "We tested the new engine on Monday. It was faster than the old one, and the team was happy with it."
    ok = "We tried the new engine on Monday. It ran faster than the old one, and the team liked it."
    assert added_style_tells(src, ok) == [] and passes(src, ok)
    for bad, kind in [("We tested the new engine on Monday. Notably, it was faster than the old one, and the team was happy.", "notably"),
                      ("We tested the new engine on Monday. It was perhaps faster than the old one, and the team was happy.", "perhaps"),
                      ("We tested the new engine on Monday; it was faster than the old one, and the team was happy with it.", ";"),
                      ("We tested the new engine on Monday. The result: it was faster than the old one, and the team was happy.", ":")]:
        assert kind in added_style_tells(src, bad) and not passes(src, bad), (kind, added_style_tells(src, bad))
    own = "Notably, the engine was faster; perhaps the team was happy."  # the writer's own words and punctuation
    assert added_style_tells(own, "Notably, the engine ran faster; perhaps the team was pleased.") == []
    assert added_style_tells("The match starts at 11:57 today.", "The match begins at 11:57 today.") == []  # a kept time isn't an added colon


def test_clean_reply():
    """RW7: Gemma 4 writes an empty thinking header even with thinking off; Qwen writes <think> blocks. Neither is the answer."""
    from nitpicky_eval.baselines import clean_reply
    assert clean_reply("<|channel>thought" + chr(10) + "<channel|>The answer.") == "The answer."
    assert clean_reply("<think>hmm</think>The answer.") == "The answer."
    assert clean_reply("A plain <b>answer</b>.") == "A plain <b>answer</b>."


def test_sentences():
    assert rw1.sentences("Dr. Smith came. He left! Did he? Yes.") == ["Dr. Smith came.", "He left!", "Did he?", "Yes."]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_rw1: ALL CHECKS PASSED")
