"""uv run python -m nitpicky_model.test_edits"""
import json
from pathlib import Path

from training.train import EXAMPLES_PER_STEP, encode, memory_settings, pad

from .edits import apply_edits, decode, edit_lines, parse_edit_lines, span_edits, suggestions, without_hyphen_joins

MEANING = json.loads((Path(__file__).resolve().parents[1] / "shared" / "fixtures" / "meaning_guard_cases.json").read_text(encoding="utf-8"))

PAIRS = [
    ("She go home.", "She goes home."),
    ("I saw the the cat.", "I saw the cat."),
    ("However it rained.", "However, it rained."),
    ("cat sat", "The cat sat"),
    ("went to the store", "go into a shop"),
    ("Its a dog and its a cat.", "It's a dog and it's a cat."),
    ("a  b", "a b"),
    ("the cat and the dog", "the cat and a dog"),
    ("Same text.", "Same text."),
    ("foo.bar baz", "foo.bar, baz"),
    ("2012 mobile usage", "In 2012, mobile usage"),  # REALEC dev: two insertions widened over one word are one edit
]


def main():
    for src, hyp in PAIRS:
        edits = span_edits(src, hyp)
        assert apply_edits(src, edits) == hyp, (src, hyp, edits)
        assert all(e["end"] > e["start"] for e in edits), edits  # the UI needs something to underline
        assert all(a["end"] <= b["start"] for a, b in zip(edits, edits[1:])), edits  # never overlapping (provenance.rs panicked)
        lines = edit_lines(src, hyp)
        assert decode(src, lines, "edits") == hyp, (src, hyp, lines)

    assert span_edits("Same.", "Same.") == [] and edit_lines("Same.", "Same.") == ""
    # The 12B model's hyphen filter: joins of open compounds dropped, every other edit kept.
    assert without_hyphen_joins("the wood pigeon sang", "the wood-pigeon sang") == "the wood pigeon sang"
    assert without_hyphen_joins("the wood pigeon sang and she go home", "the wood-pigeon sang and she goes home") == \
        "the wood pigeon sang and she goes home"
    # Side-by-side changes are one edit (span_edits), so a join next to a real fix is kept whole, as L1b was scored.
    assert without_hyphen_joins("the wood pigeon sing", "the wood-pigeon sings") == "the wood-pigeon sings"
    assert without_hyphen_joins("a long-term plan", "a long term plan") == "a long term plan"  # removing a hyphen is not a join
    assert without_hyphen_joins("She go home.", "She goes home.") == "She goes home."
    # Side by side words are one suggestion; words apart are two.
    assert len(span_edits("went to the store", "go into a shop")) == 1
    assert len(span_edits("She go to the shops and he go home.", "She goes to the shops and he goes home.")) == 2
    # Widened to the word that fixes the position, not the first match.
    assert edit_lines("the cat and the dog", "the cat and a dog") == "and the\tand a"

    reasons = lambda a, b: [e["reason"] for e in span_edits(a, b)]
    assert reasons("she left.", "She left.") == ["Capitalization"]
    assert reasons("However it rained.", "However, it rained.") == ["Punctuation"]
    assert reasons("Thanks alot.", "Thanks a lot.") == reasons("We cook to gether.", "We cook together.") == ["Spelling or word form"]  # one word or two: not punctuation
    assert reasons("I saw cat.", "I saw the cat.") == ["Missing word"]
    assert reasons("Long day.", "A long day.") == ["Missing word"]  # the capital moved, but it's the same word
    assert reasons("She go home.", "She goes home.") == ["Spelling or word form"]
    assert reasons("I live at Paris.", "I live in Paris.") == ["Word choice"]

    # Unusable output never changes the text.
    for bad in ("no tab here", "nowhere\tin this sentence", "a\tb\tc", "\tmissing old"):
        assert parse_edit_lines("She go home.", bad) is None, bad
        assert decode("She go home.", bad, "edits") == "She go home."
    assert decode("She go home.", "", "edits") == "She go home."
    assert decode("She go home.", " She goes home. ", "rewrite") == "She goes home."

    # Voice filters.
    assert [e["replacement"] for e in suggestions("She go home.", "She goes home.")] == ["goes"]
    assert suggestions("We use this tool.", "We leverage this tool.") == []
    for src, hyp, end, want in (("Me and Priya has been late.", "Priya and I have been late.", 16, "Priya and I have"), ("Me and him went out.", "He and I went out.", 10, "He and I")):
        assert [(e["start"], e["end"], e["replacement"]) for e in suggestions(src, hyp, [(0, end, "phrases")])] == [(0, end, want)], "two words that changed places are one fix"
    assert len(suggestions("Him and me was late.", "He and I were late.", [(0, 14, "phrases")])) == 2
    assert [(e["start"], e["end"], e["replacement"], e["reason"]) for e in suggestions("I don't know where is he.", "I don't know where he is.")] == [(13, 24, "where he is", "Word order")]
    assert suggestions("I don't know.", "I do not know.") == []
    assert suggestions("I'm gonna go.", "I'm going to go.") == []
    assert suggestions("I dont know.", "I don't know.")  # a real fix keeps its contraction
    # A misspelled sound-alike isn't formalizing: "you're" for "your" is fixed, "you're" to "you are" still isn't.
    assert [e["replacement"] for e in suggestions("Bring you're umbrella.", "Bring your umbrella.")] == ["your"]
    assert suggestions("They're house is big.", "Their house is big.") and suggestions("We're you there?", "Were you there?")
    assert suggestions("You're late.", "You are late.") == []
    # An agreement fix keeps the contraction ("don't" -> "doesn't" is still one): not formalizing.
    assert [e["replacement"] for e in suggestions("She don't like the new office.", "She doesn't like the new office.")] == ["doesn't"]
    assert suggestions("He don't know the answer.", "He didn't know the answer.") == []  # a tense change is no agreement fix
    assert [e["replacement"] for e in suggestions("A pet friendly hotel.", "A pet-friendly hotel.")] == ["pet-friendly"]  # not a word swap
    assert [e["replacement"] for e in suggestions("The diningroom is big.", "The dining room is big.", [(4, 14, "spelling")])] == ["dining room"]
    assert suggestions("I like the blue car.", "I like the red car.") == []
    # Fixes stay; rewording the writer doesn't.
    for src, hyp in (("Yet she was jollier than ever.", "Yet she was happier than ever."), ("It was on the theatres.", "It was on the stage."),
                     ("He paid 3 dollars.", "He paid 4 dollars."), ("The very old dog sat.", "The old dog sat."), ("We saw it.", "We saw it today.")):
        assert suggestions(src, hyp) == [], (src, hyp)
    for src, hyp in (("I live at Paris.", "I live in Paris."), ("I go there yesterday.", "I went there yesterday."), ("I made a photo.", "I took a photo."),
                     ("We discussed about it.", "We discussed it."), ("It has a big affect.", "It has a big effect."), ("I saw cat.", "I saw the cat."),
                     ("I need alot of informations.", "I need a lot of information.")):
        assert suggestions(src, hyp), (src, hyp)
    long = "the quick brown fox jumps over a lazy dog every day"
    assert suggestions(long, "a fast brown animal leaps above one tired hound each morning") == []  # over the cap
    assert suggestions("It go.", "It goes.")  # short sentences can still take a fix
    assert len(suggestions("I recieved teh letter on monday.", "I received the letter on Monday.")) == 2  # typos aren't a rewrite
    # The tagger rejoins words with single spaces: the writer's tabs, space runs, NBSPs and line breaks are never suggestions...
    for src in ("2\tGitHub Typo Corpus\tLarge collection", "She  went home.", "She went\u00a0home.", "She went \t home.", "She went\nhome."):
        assert suggestions(src, " ".join(src.split())) == [], src
    # ...and a fix next to them keeps them.
    view = lambda src, hyp: [(src[e["start"]:e["end"]], e["replacement"]) for e in suggestions(src, hyp)]
    assert view("2\tGithub\tlarge collection", "2 GitHub Large collection") == [("Github\tlarge", "GitHub\tLarge")]
    assert view("She  go\thome.", "She goes home.") == [("go", "goes")]
    assert view("I saw\tcat.", "I saw the cat.") == [("saw\t", "saw\tthe ")]
    # The change cap counts the words' changes, not the writer's spacing: a short tab-separated row keeps its one fix...
    assert view("1\t2\t3\t4\t5\t6\t7\t8\tShe go home.", "1 2 3 4 5 6 7 8 She goes home.") == [("go", "goes")]
    # ...and words that change past the cap are still dropped, tabs or not.
    for sep in (" ", "\t"):
        assert suggestions(sep.join("Teh kat sitt onn teh matt".split()), "The cat sat on the mat") == [], sep
    # A space dropped before a comma is punctuation, never "capitalization".
    assert [e["reason"] for e in suggestions("Hello , world.", "Hello, world.")] == ["Punctuation"]
    # So is a space added after one, or moved around it; a real case change stays capitalization.
    for src, hyp in (("Hello,world.", "Hello, world."), ("x\t,y", "x, y")):
        assert [e["reason"] for e in suggestions(src, hyp)] == ["Punctuation"], src
    assert [e["reason"] for e in suggestions("Then i went.", "Then I went.")] == ["Capitalization"]

    # The meaning guard: the shared cases, also run in JavaScript and Rust.
    for c in MEANING["cases"]:
        assert apply_edits(c["src"], suggestions(c["src"], c["hyp"], [tuple(o) for o in c.get("owners", ())])) == c["want"], c

    # A T4 keeps its settings, a roomier card takes the whole step at once, and every card sees the same examples a step.
    assert memory_settings("0.6b", 15)["per_device_train_batch_size"] == 8 and memory_settings("1.7b", 15)["per_device_train_batch_size"] == 4
    assert memory_settings("0.6b", 24)["per_device_train_batch_size"] == EXAMPLES_PER_STEP and memory_settings("1.7b", 24)["gradient_checkpointing"]
    assert all(EXAMPLES_PER_STEP % memory_settings(size, gb)["per_device_train_batch_size"] == 0 for size in ("0.6b", "1.7b") for gb in (15, 24))

    rows = [encode(FakeTok(), {"prompt": "ab", "completion": "c"}), encode(FakeTok(), {"prompt": "a", "completion": ""})]
    assert rows[0] == {"input_ids": [97, 98, 99, 0], "labels": [-100, -100, 99, 0]}
    assert rows[1] == {"input_ids": [97, 0], "labels": [-100, 0]}  # no change still has to learn to stop
    assert pad(rows, 7) == {"input_ids": [[97, 98, 99, 0], [97, 0, 7, 7]], "labels": [[-100, -100, 99, 0], [-100, 0, -100, -100]],
                            "attention_mask": [[1, 1, 1, 1], [1, 1, 0, 0]]}
    print("ALL CHECKS PASSED")


class FakeTok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


if __name__ == "__main__":
    main()
