"""The dismissal key. Python's side of the three-way pin: the fixture (shared/fixtures/memory-keys.json) is what
memory_key.py gives, a neighbouring word within 3 changes the key, one 4 away does not, case and spacing don't count, and another sentence is another key.

uv run --no-sync python -m nitpicky_model.test_memory_key        (the JS half is extension/tests/engine/test-memory.js, the Rust half is memory.rs's tests)
"""
import json

from nitpicky_model import memory_key as m


def test_fixture_is_what_python_gives():
    assert json.loads(m.FIXTURE.read_text(encoding="utf-8")) == m.cases(), "run: python -m nitpicky_model.memory_key"


def test_keys_follow_the_context():
    t = "I saw teh cat on the mat today."
    key = lambda text: m.ignore_key(text, text.index("teh"), text.index("teh") + 3, "the")
    assert len(key(t)) == 40 and key(t) == key(t)
    assert key(t) != key("He saw teh cat on the mat today.")        # the word 2 before
    assert key(t) != key("I saw teh cat on a mat today.")         # the word 3 after
    assert key(t) == key("I saw teh cat on the rug today.")        # the 4th word after: outside
    assert key("oh so then I saw teh cat on the mat today.") == key("and so then I saw teh cat on the mat today.")   # the 4th word before: outside
    assert key("so then I saw teh cat on the mat today.") != key("so now I saw teh cat on the mat today.")
    assert key(t) != key("I saw teh cat on.")               # the context ends sooner
    assert key(t.upper().replace("TEH", "teh")) == key(t) and key("I  saw\tteh   cat on the mat today.") == key(t)
    assert m.ignore_key(t, 6, 9, "the") != m.ignore_key(t, 6, 9, "that")


def test_the_context_text():
    assert m.context("I saw teh cat on the mat today.", 6, 9) == "I saw teh cat on the"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
