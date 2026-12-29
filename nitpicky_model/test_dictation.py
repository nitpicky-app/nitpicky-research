"""Clean-up B, the Python reference. Run: uv run --no-sync python -m nitpicky_model.test_dictation (pytest isn't installed; the file also runs under it)"""
import json
from pathlib import Path

from nitpicky_model.dictation import GRAMMAR_KINDS, clean

SET = Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "dictation-cleanup.jsonl"


def load():
    return [json.loads(line) for line in SET.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_rules():
    b = lambda t: clean(t, "b")
    assert b("um so I think uh we should go") == "So I think we should go"
    assert b("I I think the the plan works") == "I think the plan works"
    assert b("that that is fine") == "that that is fine"
    assert b("very very good") == "very very good"
    assert b("meet on Tuesday, no, Wednesday") == "Meet on Wednesday"
    assert b("call me at five, I mean six") == "Call me at six"
    assert b("I said no, Tuesday works") == "I said no, Tuesday works"
    assert b("This is wrong. Scratch that. This is right.") == "This is right."


def test_non_ascii_text_keeps_its_places():
    assert clean("um meet José on Tuesday, no, Wednesday", "b") == "Meet José on Wednesday"
    assert clean("José said uh I I agree", "b") == "José said I agree"


def test_level_a_returns_the_input():
    for t in ("um so I I think uh we should go", "meet on Tuesday, no, Wednesday", "lower case stays"):
        assert clean(t, "a") == t


def test_set_shape():
    rows = load()
    assert len(rows) == 200
    assert sum(r["expected"] == r["text"] and r["kind"] == "unchanged" for r in rows) == 50
    assert all(set(r) == {"id", "text", "expected", "kind"} for r in rows)


def test_set_bars():
    rows = load()
    changed = [r for r in rows if r["kind"] != "unchanged"]
    same = [r for r in rows if r["kind"] == "unchanged"]
    ok = sum(clean(r["text"], "b") == r["expected"] for r in changed)
    kept = sum(clean(r["text"], "b") == r["text"] for r in same)
    print(f"expected exact {ok}/{len(changed)}, unchanged {kept}/{len(same)}")
    assert len(changed) == 150 and len(same) == 50
    assert ok >= 135, [(r["text"], clean(r["text"], "b")) for r in changed if clean(r["text"], "b") != r["expected"]]
    assert kept == 50, [r["text"] for r in same if clean(r["text"], "b") != r["text"]]


def test_grammar_kinds_are_real_rule_ids():
    rules = {r["id"] for r in json.loads((SET.parents[2] / "extension/public/rules.json").read_text(encoding="utf-8"))}
    assert len(GRAMMAR_KINDS) == 5 and set(GRAMMAR_KINDS) <= rules
    assert not {"cap1", "run-ons", "split-stops", "long-sentences", "formal-tone", "ai-words", "word-swaps"} & set(GRAMMAR_KINDS)


def test_grammar_applies_only_accepted_kinds():
    seen = []

    def grammar(text):
        seen.append(text)
        return [
            {"start": text.lower().index("teh"), "end": text.lower().index("teh") + 3, "replacement": "The", "rule": "spelling"},
            {"start": text.index("big"), "end": text.index("big") + 3, "replacement": "substantial", "rule": "word-swaps"},
            {"start": text.index("also"), "end": text.index("also") + 4, "replacement": "furthermore", "rule": "ai-words"},
            {"start": 0, "end": 1, "replacement": "X", "rule": None},
        ]

    out = clean("um teh big plan is also fine", "b", grammar)
    assert out == "The big plan is also fine"
    assert seen == ["Teh big plan is also fine"]  # it reads the cleaned text
    assert clean("um teh big plan", "a", grammar) == "um teh big plan"  # level a never calls it


def test_grammar_none_means_no_grammar():
    assert clean("teh plan", "b") == "teh plan"  # nothing to clean: left exactly as said (the capital is added only to text that changed)
    assert clean("teh plan um", "b") == "Teh plan"


def test_live_tidy_drops_only_fillers_and_listed_repeats():
    from nitpicky_model.dictation import live_tidy

    assert live_tidy("um so I think uh we should go") == "so I think we should go"  # no capital, no other clean-up
    assert live_tidy("I I think the the plan works") == "I think the plan works"
    assert live_tidy("I think, um, we should") == "I think, we should"
    assert live_tidy("that that is fine") == "that that is fine"
    assert live_tidy("very very good") == "very very good"
    assert live_tidy("meet on Tuesday, no, Wednesday") == "meet on Tuesday, no, Wednesday"  # self-corrections wait for the release
    assert live_tidy("scratch that") == "scratch that"
    assert live_tidy("so I think um") == "so I think"  # a filler at the end goes: a later pass only adds


# Speech models punctuate what they hear: commas inside a stutter, commas or a stop around "no", "sorry", "I mean". B reads those too.
SPEECH_CHANGES = {
    "I, I think we should go": "I think we should go",
    "We, we are almost done.": "We are almost done.",
    "I need a, a pencil.": "I need a pencil.",
    "Please put the, the keys in the drawer.": "Please put the keys in the drawer.",
    "I, I, I really need a break.": "I really need a break.",
    "That is the end of, of the story.": "That is the end of the story.",
    "Meet on Tuesday, no Wednesday.": "Meet on Wednesday.",
    "Meet on Tuesday, no, Wednesday.": "Meet on Wednesday.",
    "The deadline is in March, sorry April.": "The deadline is in April.",
    "He lives in Spain, no Portugal.": "He lives in Portugal.",
    "I'll take the train, no the bus.": "I'll take the bus.",
    "Please book the room for Monday. Sorry, Wednesday.": "Please book the room for Wednesday.",
    "The package is under the desk. No, the table.": "The package is under the table.",
    "I'll see you tomorrow. I mean Friday.": "I'll see you Friday.",
    "I, I will send it to John. No, Michael.": "I will send it to Michael.",
    "This is wrong, scratch that, this is right.": "This is right.",
    "I'll be late, scratch that, I'll be on time.": "I'll be on time.",
    "We will launch in May. Scratch that. We will launch in June.": "We will launch in June.",
}
# Where the punctuation is the writer's own, or the words could mean something else: left exactly as said.
SPEECH_KEPT = [
    "Can you, you hear me?",  # "you, you" stays: "Thank you, you were great"
    "Thank you, you were great.",
    "I like it, it works.",
    "She was too weary to do more than she just had to, to keep living.",  # "to, to" stays: the comma is the writer's
    "That, that's fine.",
    "What it is, is a mess.",
    "I, I mean, it's fine.",
    "You and I, I mean it.",
    "No, I mean it.",
    "Sorry, I mean no harm by it.",
    "I said no, Tuesday works.",
    "The answer is no. Wednesday doesn't work either.",
    "Pick Tuesday, no Wednesday works for me.",
    "I like dogs, no cats.",  # nouns without a determiner: "no cats" is a quantity
    "Tell Mark no, Peter will do it.",
    "Buy milk no oats.",
    "I spoke with Anna. Sorry, Peter, I can't help.",
    "I called Anna. No, Peter did not answer.",
    "Take the report. No, the summary is fine.",
    "The pasta was very, very good.",
    # Words that carry meaning, and a name after a stop is not a correction
    "I told you you were right.",
    "Did I tell you you look great?",
    "What it is is a mess.",
    "Come in in a minute.",
    "Come in, in a minute.",
    "Log in, in the top right corner.",
    "Thanks, Anna. Sorry Ben.",
    "I can't make dinner with Lisa. Sorry Tom.",
    "The party starts at eight. No one.",
    "Plan A, a cheaper one.",
]


def test_speech_punctuation_is_read():
    for text, want in SPEECH_CHANGES.items():
        assert clean(text, "b") == want, (text, clean(text, "b"))


def test_speech_punctuation_that_stays():
    for text in SPEECH_KEPT:
        assert clean(text, "b") == text, (text, clean(text, "b"))


def test_live_tidy_reads_comma_repeats():
    from nitpicky_model.dictation import live_tidy

    assert live_tidy("I, I think we should go") == "I think we should go"
    assert live_tidy("put the, the keys in the drawer") == "put the keys in the drawer"
    for t in ("Thank you, you were great", "I, I mean, it's fine", "I like it, it works", "meet on Tuesday, no Wednesday"):
        assert live_tidy(t) == t, t


def main():
    import sys

    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("ok", name)
            except Exception as error:  # an assertion or a missing module: both are a failed test
                print(f"FAIL {name}: {type(error).__name__}: {str(error)[:600]}")
                failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
