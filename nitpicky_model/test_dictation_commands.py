"""Voice commands and email layout (Layer 1), the Python reference's tests. Run: uv run --no-sync python -m nitpicky_model.test_dictation_commands
(pytest isn't installed; the file also runs under it). The set is shared/fixtures/dictation-commands.jsonl; test_dictation_parity.py holds JS and Rust equal on it."""
import json
from pathlib import Path

from nitpicky_model.dictation import clean, commands, dictate, finish, layout

SET = Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "dictation-commands.jsonl"


def load():
    return [json.loads(line) for line in SET.read_text(encoding="utf-8").splitlines() if line.strip()]


def case(row):
    """The inputs of a row with their defaults, as the parity runners read them."""
    return dict(text=row["text"], prev=row.get("prev", ""), before=row.get("before", ""), layout_on=row.get("layout", False), dialect=row.get("dialect", "us"))


def run(row):
    c = case(row)
    return dictate(c["text"], "b", prev=c["prev"], before=c["before"], layout_on=c["layout_on"], dialect=c["dialect"])


def test_titles_never_end_a_sentence_and_follow_the_dialect():
    assert clean("I saw Mr Smith yesterday.", "b") == "I saw Mr. Smith yesterday."
    assert clean("I saw Mr. Smith yesterday.", "b", dialect="uk") == "I saw Mr Smith yesterday."
    assert clean("I saw Dr Smith yesterday.", "b", dialect="au") == "I saw Dr Smith yesterday."
    assert clean("I saw Dr Smith yesterday.", "b", dialect="ca") == "I saw Dr. Smith yesterday."
    assert clean("Mr. um smith will join.", "b") == "Mr. smith will join."  # no capital after a title
    assert clean("I saw Mr Smith yesterday.", "a") == "I saw Mr Smith yesterday."  # A stays raw


def test_a_lone_scratch_that_is_kept_for_the_command_layer():
    assert clean("Scratch that. Let's meet at one.", "b") == "Scratch that. Let's meet at one."
    assert clean("This is wrong. Scratch that. This is right.", "b") == "This is right."


def test_actually_before_scratch_that_is_not_taken_with_it_and_a_counted_phrase_self_corrects():
    assert clean("I'll send it today. Actually scratch that, I'll send it tomorrow morning.", "b") == "I'll send it tomorrow morning."
    assert clean("I'll send it today. Okay, please scratch that. Fine.", "b") == "Fine."
    assert clean("I'll be ten minutes late, sorry, fifteen minutes late.", "b") == "I'll be fifteen minutes late."
    assert clean("I'll be ten minutes late, sorry, I forgot to say.", "b") == "I'll be ten minutes late, sorry, I forgot to say."


def test_scratch_that_is_a_command_only_as_a_sentence_or_clause_of_its_own():
    for t in ("I think we should scratch that idea.", "I'd scratch that off the list.", "Scratch that idea, it won't work.", "We wanted to scratch that."):
        assert clean(t, "b") == t, t
    assert clean("I'll send it today, scratch that, tomorrow.", "b") == "Tomorrow."
    assert clean("The box is red scratch that the box is blue.", "b") == "The box is blue."
    assert clean("Dinner is at six. Scratch that dinner is at seven.", "b") == "Dinner is at seven."


def test_command_whole_sentence_only():
    for t in ("Tell him to delete that file.", "I started a new paragraph.", "Can you delete that?", "Delete the old file."):
        r = commands(t, "Earlier text.")
        assert (r["text"], r["prev"], r["notes"], r["undo"]) == (t, "Earlier text.", [], False), t


def test_command_acts_on_this_dictation_first_then_the_previous_one():
    r = commands("I love you all. Delete everything after love. See you soon.", "")
    assert (r["text"], r["notes"]) == ("I love. See you soon.", ["Deleted 'you all'"])
    r = commands("Delete everything after love.", "I love you all.")
    assert (r["text"], r["prev"]) == ("", "I love.")
    r = commands("Delete tomorrow.", "Meet me tomorrow. Bring a pen tomorrow.")
    assert r["prev"] == "Meet me tomorrow. Bring a pen."  # the last one
    r = commands("I love it. Delete everything after love.", "We love you all. Love is great.")
    assert (r["text"], r["prev"]) == ("I love.", "We love you all. Love is great.")  # found in this dictation: the earlier one stays


def test_command_not_found_changes_nothing_and_says_so():
    r = commands("Delete everything after love.", "Nothing here.")
    assert (r["text"], r["prev"], r["notes"], r["undone"]) == ("", "Nothing here.", ["Couldn't find 'love'"], None)
    r = commands("I like cats. Replace birds with fish.", "")
    assert (r["text"], r["notes"]) == ("I like cats. Replace birds with fish.", [])  # the plain-text ruling


def test_quotes_are_cut_at_27_characters():
    r = commands("Delete that.", "This is a very long sentence that goes on and on.")
    assert r["notes"] == ["Deleted 'This is a very long sentenc…'"]


def test_undo_in_the_same_dictation_cancels_the_last_command():
    assert commands("I love you all. Delete that. Undo.", "")["text"] == "I love you all."
    r = commands("A. B. Delete that. Delete that. Undo that.", "")
    assert r["text"] == "A."
    r = commands("Undo.", "Hello.")
    assert (r["undo"], r["text"], r["prev"]) == (True, "", "Hello.")


def test_undone_is_the_dictation_without_its_last_changing_command():
    r = commands("I love you all. Delete everything after love. See you soon.", "")
    assert r["undone"] == {"text": "I love you all. See you soon.", "prev": ""}
    r = commands("Delete that.", "Hello there.")
    assert (r["prev"], r["undone"]) == ("", {"text": "", "prev": "Hello there."})
    assert commands("Just a sentence.", "Hello.")["undone"] is None


def test_level_a_has_no_commands_and_no_layout():
    r = finish("Delete that.", "a", prev="Hello.", before="", layout_on=True)
    assert (r["text"], r["prev"], r["notes"], r["undone"]) == ("Delete that.", "Hello.", [], None)
    assert finish("Hi John how are you", "a", layout_on=True)["text"] == "Hi John how are you"


def test_layout_greeting_only_when_nothing_is_before_the_caret():
    assert layout("Hi John how are you", "", True)["text"] == "Hi John,\n\nHow are you"
    assert layout("Hi John how are you", "Subject", True)["text"] == "Hi John how are you"
    assert layout("Hi John how are you", "", False)["text"] == "Hi John how are you"
    assert layout("Hi John how are you", "", True)["notes"] == ["Laid out as an email"]
    assert layout("Hi John how are you", "", False)["notes"] == []


def test_layout_sign_off():
    assert layout("See you then. Thanks, Anna.", "x", True)["text"] == "See you then.\n\nThanks,\nAnna"
    assert layout("See you then. Thanks for the help.", "x", True)["text"] == "See you then. Thanks for the help."
    assert layout("Thanks Anna.", "", True)["text"] == "Thanks Anna."  # nothing before it: a whole reply
    assert layout("Looking forward to it. Best.", "x", True)["text"] == "Looking forward to it. Best."


def test_finish_gives_undone_for_a_layout_change():
    r = finish("Hi John how are you", "b", layout_on=True)
    assert r["notes"] == ["Laid out as an email"] and r["undone"] == {"text": "Hi John how are you", "prev": ""}


def test_set_shape():
    rows = load()
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("command", "layout", "title", "nocommand")}
    assert len(rows) >= 120 and kinds["nocommand"] >= 40 and sum(kinds.values()) == len(rows), kinds
    assert len({r["id"] for r in rows}) == len(rows)


def test_set_bars_commands():
    """The bars: every must-not-trigger row comes back unchanged, and at least 95% of the other rows are exact (text, previous text, notes, undo)."""
    rows = load()
    wrong, same, kept, changed, exact = [], 0, 0, 0, 0
    for r in rows:
        got = run(r)
        want_prev = r.get("expected_prev", r.get("prev", ""))
        ok = got["text"] == r["expected"] and got["prev"] == want_prev and got["undo"] == r.get("undo", False) and ("notes" not in r or got["notes"] == r["notes"])
        if r["kind"] == "nocommand":
            same += 1
            kept += ok and not got["notes"] and got["undone"] is None
        else:
            changed += 1
            exact += ok
        if not ok:
            wrong.append((r["id"], r["text"], got["text"], got["prev"], got["notes"]))
    print(f"commands exact {exact}/{changed}, must-not-trigger unchanged {kept}/{same}")
    assert kept == same, wrong
    assert exact >= 0.95 * changed, wrong


def main():
    import sys

    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("ok", name)
            except Exception as error:  # an assertion or a missing name: both are a failed test
                print(f"FAIL {name}: {type(error).__name__}: {str(error)[:900]}")
                failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
