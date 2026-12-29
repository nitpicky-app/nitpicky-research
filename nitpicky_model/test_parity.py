"""The extension's JavaScript must choose the same edits as edits.py. uv run python -m nitpicky_model.test_parity [--rust]

--rust checks the native engine (desktop/engine's edits.rs, through the test CLI's `edits` subcommand) instead of the JavaScript,
and its sentence splitting against the JavaScript's sentencesOf. NITPICKY_DATA_ROOT names the checkout whose git-ignored runs/
hold the saved outputs (a worktree has none); it defaults to the current folder.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.voice import _tells
from training.gates import problems

from . import rust_engine
from .edits import GRAMMAR_WORDS, apply_edits, span_edits, suggestions
from .test_edits import PAIRS

EXTRA = [
    ("We use this tool.", "We leverage this tool."), ("I don't know.", "I do not know."), ("I'm gonna go.", "I'm going to go."),
    ("I dont know.", "I don't know."), ("she left.", "She left."), ("I saw cat.", "I saw the cat."), ("I live at Paris.", "I live in Paris."),
    ("It go.", "It goes now."), ("Café crème, naïve.", "Café crème, naive."), ("Well—maybe 😀 not", "Well, maybe 😀 not."), ("Hello there.", ""),
    ("the quick brown fox jumps over a lazy dog every day", "a fast brown animal leaps above one tired hound each morning"),
    # the writer's spacing (tabs, space runs, NBSPs, line breaks) is never a suggestion, and a fix next to it keeps it
    ("2\tGitHub Typo Corpus\tLarge collection", "2 GitHub Typo Corpus Large collection"), ("She  went\u00a0home.", "She went home."),
    ("She went \t home.\u2028Yes", "She went home. Yes"), ("2\tGithub\tlarge collection", "2 GitHub Large collection"),
    ("She  go\thome.", "She goes home."), ("I saw\tcat.", "I saw the cat."), ("Hello , world.", "Hello, world."),
    # the change cap counts the words' changes, not the spacing; words past it are still dropped
    ("1\t2\t3\t4\t5\t6\t7\t8\tShe go home.", "1 2 3 4 5 6 7 8 She goes home."), ("Teh\tkat\tsitt\tonn\tteh\tmatt", "The cat sat on the mat"),
    # a spacing fix around punctuation is punctuation; a real case change is capitalization
    ("Hello,world.", "Hello, world."), ("x\t,y", "x, y"), ("Then i went.", "Then I went."),
    # the meaning guard's shared cases (fixtures/meaning_guard_cases.json)
    *[(c["src"], c["hyp"]) for c in json.loads((Path(__file__).resolve().parents[1] / "shared" / "fixtures" / "meaning_guard_cases.json").read_text(encoding="utf-8"))["cases"]],
]
GATE_CASES = [
    ("Sam Lee paid 1,300 dollars in Paris.", "Sam Lee handed over 1300 dollars in Paris."), ("He paid 3 dollars.", "He handed over 4 dollars."),
    ("He paid 3 dollars.", "He handed over 3 or 4 dollars."), ("We met Sam's friend Jo at noon.", "We met a friend at noon today."),
    ('He said "stop now" and left.', 'He said "halt now" and went.'), ("One short line of text.", "Tiny."), ("One line of text here.", "One line\nof text here."),
    # a dropped year may become "the following year" when the year before it stays; nothing else about numbers changes
    ("He lost in 2006 and won in 2007 for the club.", "He lost in 2006 and won the following year for the club."),
    ("He lost in 2006 and won in 2007 for the club.", "He lost in 2006 and won later for the club."),
    ("He won the cup in 2007 for the club.", "He won the cup the following year for the club."),
    ("In 2006, 2007 and 2008 he won the cup.", "In 2006 he won the cup, the next year too."),
    ("In 2006 and 2007 he won the cup for the club.", "In 2006 he won the cup for the club a year later."),
    ("It was a good day for us.", "这是我们美好的一天。"), ("It works.", ""), ("Nothing here changes at all.", "Nothing here changes at all."),
    # starts halfway through a quote: the narration may change, the next whole quote may not
    ('We are leaving now," he said to them all. "The bus is here already." Then he got up.', 'We are leaving now," he told them all. "The bus is here already." Then he got up.'),
    ('We are leaving now," he said to them all. "The bus is here already." Then he got up.', 'We are leaving now," he said to them all. "The bus has come already." Then he got up.'),
    ('A 6" pipe and a 8" pipe lay near the door.', 'A 6" pipe and an 8" pipe were by the door.'), ("He said (“it is late”) and went home.", "He said (“it was late”) and went home."),
]
GATE_KINDS = {"Numbers changed": "numbers_lost", "Numbers added": "numbers_added", "Names that": "names_missing", "A quotation": "quote_changed",
              "The length": "length", "The line": "layout", "Part of it": "script", "The model didn't": "empty"}
# sentencesOf's hard cases, [text, breaks] -> parts as [text, start, tooLong], positions in characters.
LONG_RUN = "aaaaaaaaa " * 130  # 1,300 characters with no stop
SENTENCE_CASES = [
    (("Mr. Smith arrived. He left!", []), [["Mr. Smith arrived.", 0, False], ["He left!", 19, False]]),
    (("It works.Then it broke.", []), [["It works.", 0, False], ["Then it broke.", 9, False]]),
    (("One line\nTwo line.", []), [["One line", 0, False], ["Two line.", 9, False]]),
    ((LONG_RUN, []), [[LONG_RUN.strip(), 0, True]]),
    (("Café 😀 naïve. Next one.", []), [["Café 😀 naïve.", 0, False], ["Next one.", 14, False]]),
    (("Title here Next part. Done", [10]), [["Title here", 0, False], ["Next part.", 11, False], ["Done", 22, False]]),
]
# A lone quote mark after a sentence's end belongs to that sentence (held to the JavaScript, Python and Rust cuts).
QUOTE_CASES = [
    (('He said "go. "', []), [['He said "go. "', 0, False]]),
    (('"We left," she says. "', []), [['"We left," she says. "', 0, False]]),
    (('She left. "Go home," he said. "', []), [["She left.", 0, False], ['"Go home," he said. "', 10, False]]),
    (("thumb?Did it", []), [["thumb?", 0, False], ["Did it", 6, False]]),
    (('Hi. "', [4]), [["Hi.", 0, False]]),
    (('Café 😀 naïve. "', []), [['Café 😀 naïve. "', 0, False]]),
]
SCRIPT = """
const fs = require("fs");
for (const f of ["ai-tells.js", "rules.js", "rules-new.js", "llm-engine.js", "writing-tools.js"]) require(process.argv[2] + "/" + f);
const { spanEdits, suggestions, sentencesOf, tells, grammarWords } = globalThis.NitpickyLLM;
const view = (src, edits) => edits.map((e) => [src.slice(e.start, e.end), e.replacement, e.reason]);
// JavaScript counts positions in UTF-16 units and Rust in characters; breaks come in characters, parts go out in characters.
const chars = (t, i) => Array.from(t.slice(0, i)).length, units = (t, c) => Array.from(t).slice(0, c).join("").length;
const pairs = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const texts = JSON.parse(fs.readFileSync(process.argv[6], "utf8"));
fs.writeFileSync(process.argv[4], JSON.stringify({
  tells, grammarWords: [...grammarWords], gates: JSON.parse(process.argv[5]).map(([a, b]) => globalThis.NitpickyTools.humanizeProblems(a, b)),
  results: pairs.map(([s, h]) => ({ spans: view(s, spanEdits(s, h)), kept: view(s, suggestions(s, h)) })),
  sentences: texts.map(([t, breaks]) => sentencesOf(t, breaks.map((b) => units(t, b))).map((p) => ({ ...p, start: chars(t, p.start) }))),
}));
"""


def main():
    rust = "--rust" in sys.argv
    name = "Rust" if rust else "JS"
    pairs = PAIRS + EXTRA
    root = Path(os.environ.get("NITPICKY_DATA_ROOT", "."))
    runs = sorted(root.glob("runs/nitpicky-rewrite-*.txt")) + sorted(root.glob("runs/coedit-large.*.txt"))
    for hyp in (h for h in runs if ".filtered" not in h.name and ".input" not in h.name):
        src = hyp.with_suffix(".input.txt")
        if src.exists():
            pairs += list(zip(src.read_text(encoding="utf-8").splitlines(), hyp.read_text(encoding="utf-8").splitlines(), strict=True))
    print(f"{len(pairs)} pairs, {len(pairs) - len(PAIRS) - len(EXTRA)} of them from {root.resolve() / 'runs'}")
    assert len(pairs) > len(PAIRS) + len(EXTRA), "no rewrites under runs/: set NITPICKY_DATA_ROOT to the main checkout"
    cases = SENTENCE_CASES + QUOTE_CASES
    texts = [[s, []] for s, _ in pairs] + [list(case) for case, _ in cases]

    view = lambda s, edits: [[s[e["start"]:e["end"]], e["replacement"], e["reason"]] for e in edits]
    expected = [{"spans": view(s, span_edits(s, h)), "kept": view(s, suggestions(s, h))} for s, h in pairs]
    with tempfile.TemporaryDirectory() as tmp:
        given, answers, js_answers, sentence_texts = (Path(tmp, f) for f in ("pairs.json", "answers.json", "js.json", "texts.json"))
        given.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
        sentence_texts.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        script = Path(tmp, "run.js")
        script.write_text(SCRIPT, encoding="utf-8")
        node = ["node", str(script), str(Path("extension/public").resolve()), str(given), str(js_answers), json.dumps(GATE_CASES), str(sentence_texts)]
        subprocess.run(node, check=True)  # the Rust run is held to the JavaScript's sentencesOf, which Python has no copy of
        if rust:
            rust_engine.run("edits", str(given), json.dumps(GATE_CASES), str(answers), str(sentence_texts))
        else:
            answers = js_answers
        got = json.loads(answers.read_text(encoding="utf-8"))
        js = json.loads(js_answers.read_text(encoding="utf-8"))
        js_sentences = js["sentences"]

    for key in ("tells", "grammarWords", "gates"):  # word for word and in order, the gate messages included
        assert got[key] == js[key], (key, got[key], js[key])

    as_rows = lambda parts: [[p["text"], p["start"], p["tooLong"]] for p in parts]
    for (text, _), parts in zip(texts, got["sentences"]):
        assert all(list(text)[p["start"]:p["start"] + len(p["text"])] == list(p["text"]) for p in parts), (text, parts)
    for (case, want), parts in zip(cases, got["sentences"][len(pairs):]):
        assert as_rows(parts) == want, (case, as_rows(parts), want)
    split_wrong = [(t, j, g) for (t, _), j, g in zip(texts, js_sentences, got["sentences"]) if j != g]
    for t, j, g in split_wrong[:8]:
        print(repr(t[:120]), "\n  js  :", as_rows(j), f"\n  {name.lower():4}:", as_rows(g))
    print(f"sentence splitting: {len(texts) - len(split_wrong)} of {len(texts)} texts identical")
    if not rust:  # Python's cut (everyday_diagnose.sentences: every tier's) is the JavaScript's, positions in characters
        from nitpicky_eval.everyday_diagnose import sentences
        no_breaks = [t for t, b in texts if not b]
        python_cut = sentences(no_breaks)
        js_cut = [[(p["start"], p["text"]) for p in parts] for (t, b), parts in zip(texts, js_sentences) if not b]
        python_wrong = [(t, j, g) for t, j, g in zip(no_breaks, js_cut, python_cut) if j != g]
        for t, j, g in python_wrong[:8]:
            print(repr(t[:120]), "\n  js    :", j, "\n  python:", g)
        print(f"python cut: {len(no_breaks) - len(python_wrong)} of {len(no_breaks)} texts identical to the JavaScript's")
        assert not python_wrong, f"{len(python_wrong)} of {len(no_breaks)} texts cut differently in Python"

    for (a, b), messages in zip(GATE_CASES, got["gates"]):
        kinds = [kind for message in messages for start, kind in GATE_KINDS.items() if message.startswith(start)]
        assert kinds == problems(a, b), (a, b, messages, problems(a, b))
    assert sorted(got["tells"]) == sorted(_tells), "extension/ai-tells.js is out of step with shared/ai_tells.txt"
    assert sorted(got["grammarWords"]) == sorted(GRAMMAR_WORDS), "the grammar word lists differ"
    wrong = [(p, e, g) for p, e, g in zip(pairs, expected, got["results"]) if e != g]
    for p, e, g in wrong[:5]:
        print(p, "\n  python:", e, f"\n  {name.lower():6}:", g)
    assert not wrong, f"{len(wrong)} of {len(pairs)} pairs differ"
    assert not split_wrong, f"{len(split_wrong)} of {len(texts)} texts split differently"
    assert all(apply_edits(s, span_edits(s, h)) == h for s, h in pairs)
    print(f"{len(pairs)} pairs match")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
