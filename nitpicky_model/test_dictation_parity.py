"""The same clean-up in every engine. Each engine maps a list of texts to a list of cleaned texts (level b, no grammar).
Python is the reference; JS runs through node; Rust runs the engine-cli op `cleanup <in.json> <out.json>` (build it first: cargo build --release -p nitpicky-engine-cli from desktop/).
    uv run --no-sync python -m nitpicky_model.test_dictation_parity"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_model.dictation import clean, dictate, live_tidy
from nitpicky_model.rust_engine import CLI

ROOT = Path(__file__).resolve().parent.parent
SET = ROOT / "shared" / "fixtures" / "dictation-cleanup.jsonl"
COMMANDS = ROOT / "shared" / "fixtures" / "dictation-commands.jsonl"


def run_python(texts):
    return [clean(t, "b") for t in texts]


def run_python_live(texts):
    return [live_tidy(t) for t in texts]


def run_cli(cmd):
    """An engine that is a command taking `<in.json> <out.json>` (a list of texts in, a list of cleaned texts out)."""
    def run(texts):
        with tempfile.TemporaryDirectory() as d:
            i, o = Path(d, "in.json"), Path(d, "out.json")
            i.write_text(json.dumps(texts), encoding="utf-8")
            subprocess.run([*cmd, str(i), str(o)], check=True, cwd=ROOT)
            return json.loads(o.read_text(encoding="utf-8"))
    return run


ENGINES = {
    "python": run_python,
    "js": run_cli(["node", "extension/tests/engine/test-dictation-cleanup.js", "--cleanup"]),
    "rust": run_cli([str(CLI), "cleanup"]),
}
# live_tidy (words typed while speaking: fillers and listed repeats only), on the same sentences
LIVE_ENGINES = {
    "python": run_python_live,
    "js": run_cli(["node", "extension/tests/engine/test-dictation-cleanup.js", "--livetidy"]),
    "rust": run_cli([str(CLI), "livetidy"]),
}


def case_of(row):
    """A row of dictation-commands.jsonl with its defaults: what every engine runs."""
    return {"text": row["text"], "prev": row.get("prev", ""), "before": row.get("before", ""), "layout": row.get("layout", False), "dialect": row.get("dialect", "us")}


def run_python_dictate(cases):
    return [dictate(c["text"], "b", prev=c["prev"], before=c["before"], layout_on=c["layout"], dialect=c["dialect"]) for c in cases]


# Cases outside the set, for equality only: non-ASCII and non-BMP text must keep its places in every engine (Rust counts bytes, JS UTF-16 units, Python characters).
EXTRA_DICTATE = [
    {"text": "I love 😀 you all. Delete everything after love. See you soon.", "prev": "", "before": "", "layout": False, "dialect": "us"},
    {"text": "Replace café with bar.", "prev": "Meet me at the 😀 café ’s door. Then café again.", "before": "", "layout": False, "dialect": "us"},
    {"text": "Delete the last word.", "prev": "Ça va très bien, merci 😀", "before": "", "layout": False, "dialect": "us"},
    {"text": "Delete that.", "prev": "Zoë’s idea. José’s plan 😀.", "before": "", "layout": False, "dialect": "uk"},
    {"text": "Hi José how are you. Thanks, Zoë.", "prev": "", "before": "", "layout": True, "dialect": "us"},
    {"text": "Dear Dr. Müller, I am writing about 😀. Best regards Åsa.", "prev": "", "before": "", "layout": True, "dialect": "au"},
    {"text": "Delete everything after don’t.", "prev": "Please don’t go, we need you.", "before": "", "layout": False, "dialect": "us"},
    {"text": "New line. Ünder the tree. New paragraph. élan.", "prev": "", "before": "😀\n", "layout": False, "dialect": "us"},
]
# clean-up b then the voice-command and email-layout layer, on dictation-commands.jsonl: the whole result ({text, prev, notes, undo, undone}) must be equal
DICTATE_ENGINES = {
    "python": run_python_dictate,
    "js": run_cli(["node", "extension/tests/engine/test-dictation-cleanup.js", "--dictate"]),
    "rust": run_cli([str(CLI), "dictate"]),
}
# Sentences outside the set, run through every engine: non-ASCII text must keep its places (Rust counts bytes, JS UTF-16 units, Python characters).
EXTRA = {
    "um meet José on Tuesday, no, Wednesday": "Meet José on Wednesday",
    "Meet José on Tuesday, no, Wednesday": "Meet José on Wednesday",
    "José said uh I I agree": "José said I agree",
    "call Zoë, sorry, Zoé about the the café": "Call Zoë, sorry, Zoé about the café",
}
# Speech-model punctuation (Speech-punct): the same forms as test_dictation.py's SPEECH_CHANGES and SPEECH_KEPT, with José and Zoë in them so the places are tested too.
from nitpicky_model.test_dictation import SPEECH_CHANGES, SPEECH_KEPT  # noqa: E402

EXTRA.update(SPEECH_CHANGES)
EXTRA.update({t: t for t in SPEECH_KEPT})
EXTRA.update({
    "José, José, was here, I, I think.": "José, José, was here, I think.",
    "Meet José on Tuesday, no Wednesday.": "Meet José on Wednesday.",
    "Zoë said it for the, the café. Sorry, Zoé.": "Zoë said it for the café. Sorry, Zoé.",
    "Meet José on Monday. No, Tuesday.": "Meet José on Tuesday.",
})


def main():
    rows = [json.loads(line) for line in SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r["text"] for r in rows] + list(EXTRA)
    ref = ENGINES["python"](texts)
    bad = 0
    for name, run in ENGINES.items():
        if name == "python":
            continue
        got = run(texts)
        diffs = [(t, a, b) for t, a, b in zip(texts, ref, got) if a != b]
        print(f"{name}: {len(texts) - len(diffs)}/{len(texts)} identical to python")
        for t, a, b in diffs[:10]:
            print(f"  {t!r}\n    python {a!r}\n    {name} {b!r}")
        bad += len(diffs)
    live_ref = LIVE_ENGINES["python"](texts)
    for name, run in LIVE_ENGINES.items():
        if name == "python":
            continue
        got = run(texts)
        diffs = [(t, a, b) for t, a, b in zip(texts, live_ref, got) if a != b]
        print(f"{name} live_tidy: {len(texts) - len(diffs)}/{len(texts)} identical to python")
        for t, a, b in diffs[:10]:
            print(f"  {t!r}\n    python {a!r}\n    {name} {b!r}")
        bad += len(diffs)
    cases = [case_of(json.loads(line)) for line in COMMANDS.read_text(encoding="utf-8").splitlines() if line.strip()] + EXTRA_DICTATE
    dict_ref = DICTATE_ENGINES["python"](cases)
    for name, run in DICTATE_ENGINES.items():
        if name == "python":
            continue
        got = run(cases)
        diffs = [(c, a, b) for c, a, b in zip(cases, dict_ref, got) if a != b]
        print(f"{name} commands: {len(cases) - len(diffs)}/{len(cases)} identical to python")
        for c, a, b in diffs[:10]:
            print(f"  {c!r}\n    python {a!r}\n    {name} {b!r}")
        bad += len(diffs)
    bad += sum(o != want for o, want in zip(ref[len(rows):], EXTRA.values()))
    ref = ref[:len(rows)]
    exact = sum(o == r["expected"] for o, r in zip(ref, rows) if r["kind"] != "unchanged")
    kept = sum(o == r["text"] for o, r in zip(ref, rows) if r["kind"] == "unchanged")
    print(f"python: expected exact {exact}/150, unchanged {kept}/50")
    return 1 if bad or exact < 135 or kept != 50 else 0


if __name__ == "__main__":
    sys.exit(main())
