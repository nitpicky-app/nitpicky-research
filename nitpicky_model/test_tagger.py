"""Checks on the tagger's edit mapping and the vote, with no model loaded. Run: uv run --extra models python -m nitpicky_model.test_tagger"""
from nitpicky_eval.ensemble import vote
from nitpicky_model.edits import apply_edits
from nitpicky_model.tagger import apply_labels, edits_between, join


def words(text):
    out, at = [], 0
    for w in text.split(" "):
        out.append((w, at, at + len(w)))
        at += len(w) + 1
    return out


def fix(source, final):
    return apply_edits(source, sorted(edits_between(source, words(source), final), key=lambda e: e["start"]))


def main():
    assert join(["I", "do", "n't", "know", ",", "(", "really", ")", "."]) == "I don't know, (really)."
    # Replacements, an inserted comma, a deletion: untouched text keeps its exact spelling, even "dragon-slayer".
    s = "She go to the the dragon-slayer so fast"
    assert fix(s, ["She", "goes", "to", "the", "dragon-slayer", ",", "so", "fast"]) == "She goes to the dragon-slayer, so fast"
    assert fix("hello world", ["Hello", "world"]) == "Hello world"
    assert fix("so it goes", ["So", ",", "it", "goes"]) == "So, it goes"
    assert fix("a long term plan", ["a", "long", "-", "term", "plan"]) == "a long-term plan"  # not "long - term"
    # A run-on split: "we" becomes ". We", and the full stop attaches to "idea".
    assert fix("a great idea we should go", ["a", "great", "idea", ".", "We", "should", "go"]) == "a great idea. We should go"
    # A change that starts on an attached token ("'s", "n't") keeps the space a spaced word needs: not "childrenwere", "donot".
    clitic = lambda source, ws, final: apply_edits(source, edits_between(source, ws, final))
    assert clitic("The children's are here", [("The", 0, 3), ("children", 4, 12), ("'s", 12, 14), ("are", 15, 18), ("here", 19, 23)],
                  ["The", "children", "were", "here"]) == "The children were here"
    assert clitic("I don't know", [("I", 0, 1), ("do", 2, 4), ("n't", 4, 7), ("know", 8, 12)], ["I", "do", "not", "know"]) == "I do not know"
    assert clitic("they's here", [("they", 0, 4), ("'s", 4, 6), ("here", 7, 11)], ["they", "'re", "here"]) == "they're here"
    tokens = [("$START", None), ("i", 0), ("has", 1), ("a", 2), ("dog", 3)]
    labels = ["$KEEP", "$TRANSFORM_CASE_CAPITAL", "$REPLACE_have", "$DELETE", "$APPEND_s"]
    out = [t for t, _ in apply_labels(tokens, labels, lambda t, label: t.capitalize())]
    assert out == ["$START", "I", "have", "dog", "s"], out
    # A word just added is not written a second time over the next one: "rely on the", never "rely on on".
    out = [t for t, _ in apply_labels([("rely", 0), ("the", 1), ("parents", 2)], ["$APPEND_on", "$REPLACE_on", "$KEEP"], None)]
    assert out == ["rely", "on", "the", "parents"], out
    # The vote keeps an edit only when enough outputs make it, and leaves the source's own spacing alone.
    src = "She go  to school."
    assert vote(src, ["She goes  to school.", "She goes  to school.", "She go  to the school."]) == "She goes  to school."
    assert vote(src, ["She goes  to school.", "She go  to the school."]) == src
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
