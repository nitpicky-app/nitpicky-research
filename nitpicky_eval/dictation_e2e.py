"""The 200 Kokoro clips (make_dictation_clips.py) through the desktop engine's CLI (`transcribe`, the same Rust
speech code the app runs, 4 threads) and then the clean-up (`cleanup`, level b without the grammar model, the same Rust code), scored against the sentences'
`expected` text. Writes runs/dictation-e2e.json.

    uv run --no-sync python -m nitpicky_eval.dictation_e2e [model-id ...]      # default: every model folder in data/onnx/speech/ the app can load

Run it with the computer otherwise idle: the seconds are timings. Build first: cargo build --release -p nitpicky-engine-cli (from desktop/).
Numbers: `wer` is word errors against what was said, fillers included (a speech model that leaves an "um" out counts here); `werNoFillers` leaves the
fillers out of the reference. `exact` is clean-up output equal to `expected` as written (the spec's bar, 85%); `plain` is equal after lowercasing and without
punctuation. `unchanged` is how many of the sentences that must not change came out as they went in.
Speech-punct: the clips are split by manifest position into a build half (odd, 0-based: the rules were built looking at these) and a check half (even:
looked at only for counts and causes, once, after the rules were frozen). `halves` holds both with the strict exact, exact ignoring a final "." the expected text lacks
(`exactIgnoringFinalStop`, secondary: the speech models write the stop and the spec takes punctuation from them), unchanged kept, WER and causes.
`before` is the same summary for the run this one replaced.
The reference was unsound: 110 of the 200 expected texts lack a final mark, but the spec takes punctuation from the speech model. So there is a
second reference, eval_sets/dictation-e2e-expected.jsonl, written BLIND (from the expected text alone, no transcript seen): `final_mark` adds the mark a writer would type
("?" when the sentence opens with a question word or an inverted auxiliary, else "."; no sentence in the set is an exclamation by form, so never "!"). The set itself is
unchanged. `python -m nitpicky_eval.dictation_e2e --write-reference` writes the file. The run then reports four numbers, apart from each other, per half:
  (a) `wer`: the speech model's word errors (nothing to do with clean-up);
  (b) `recall`: of the changed-kind clips the speech model heard right (its words equal what was said, fillers and repeats folded), how many the clean-up turned into the
      expected text, ignoring the final mark on both;
  (c) `falseChanges`: of the must-not-change clips, how many the clean-up changed from what the speech model heard (cleaned != heard), whoever misheard;
  (d) `exactCorrected`: strict equality of the cleaned text with the corrected reference (`exact` is still against the set's own expected text).
`reviewBefore` keeps the numbers of the run this one replaced.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.dictation_bakeoff import errors
from nitpicky_model.rust_engine import CLI

ROOT = Path(__file__).resolve().parent.parent
SET = ROOT / "shared" / "fixtures" / "dictation-cleanup.jsonl"
REFERENCE = ROOT / "eval_sets" / "dictation-e2e-expected.jsonl"
CLIPS = ROOT / "data" / "dictation-clips" / "e2e200"
MODELS = ROOT / "data" / "onnx" / "speech"
OUT = ROOT / "runs" / "dictation-e2e.json"
BAR = 0.85  # the spec: at least this share of the clips exact, end to end
FILLERS = {"um", "uh", "er", "erm", "hmm", "mm"}
# Models the desktop's speech engine can load (speech.rs picks the architecture from the files in the folder).
DEFAULT_MODELS = ["cohere-nano", "parakeet-tdt-v3"]


QUESTION_WORDS = set("can could is are do does did will would should shall may might have has had who what when where why how which whose whom".split())


def final_mark(expected):
    """`expected` with the final mark a writer would type, decided from the text alone: it keeps one that has a . ! or ?; else "?" when its first word is a question word
    or an inverted auxiliary (Can you hear me, Is the door locked), else "." (none of the 200 sentences is an exclamation by form)."""
    if re.search(r"[.!?][\"')\]]*$", expected):
        return expected
    first = re.sub(r"[^a-z']", "", expected.split()[0].lower()) if expected.split() else ""
    return expected + ("?" if first in QUESTION_WORDS else ".")


def write_reference():
    rows = [json.loads(line) for line in SET.read_text(encoding="utf8").splitlines() if line.strip()]
    with REFERENCE.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "kind": r["kind"], "setExpected": r["expected"], "expected": final_mark(r["expected"])}, ensure_ascii=False) + "\n")
    print(f"wrote {REFERENCE}: {sum(final_mark(r['expected']) != r['expected'] for r in rows)} of {len(rows)} got a final mark")


def reference():
    """id -> the corrected expected text."""
    return {r["id"]: r["expected"] for r in map(json.loads, REFERENCE.read_text(encoding="utf8").splitlines()) if r}


def plain(text):
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split())


def collapsed(text):
    """The words of `text` without fillers ("hum" is how the models write a spoken "hmm") and with repeats of a word folded into one."""
    out = []
    for w in plain(text).split():
        if w not in FILLERS | {"hum"} and (not out or out[-1] != w):
            out.append(w)
    return out


def why_not_exact(row):
    """Why a clip didn't come out exact: only punctuation or case (the speech model punctuated it; the expected text is written without), the speech model
    misheard a word, or it heard right and the clean-up missed."""
    if plain(row["cleaned"]) == plain(row["expected"]):
        return "punctuation only"
    return "speech model misheard" if collapsed(row["heard"]) != collapsed(row["said"]) else "clean-up missed"


def without_final_stop(cleaned, expected):
    """`cleaned` without ONE final "." when the expected text has no final . ! ? (the speech model writes the stop; the written set does not)."""
    return cleaned[:-1].rstrip() if cleaned.endswith(".") and not re.search(r"[.!?]$", expected) else cleaned


def without_mark(text):
    return re.sub(r"[.!?][\"')\]]*$", "", text).rstrip()


def heard_right(row):
    """The speech model's words are what was said (fillers, repeats, case and punctuation folded)."""
    return collapsed(row["heard"]) == collapsed(row["said"])


def four_numbers(part):
    """(a) the speech model's WER, (b) clean-up recall on clips heard right ignoring the final mark, (c) false changes on the must-not-change clips, (d) strict exact against
    the corrected reference, for the rows in `part`."""
    ew = [errors(r["said"], r["heard"]) for r in part]
    changed = [r for r in part if r["kind"] != "unchanged"]
    right = [r for r in changed if heard_right(r)]
    same = [r for r in part if r["kind"] == "unchanged"]
    return {
        "clips": len(part),
        "wer": round(sum(e for e, _ in ew) / sum(n for _, n in ew), 4),
        "recall": [sum(without_mark(r["cleaned"]) == without_mark(r["expected"]) for r in right), len(right), len(changed)],  # [made right, heard right, changed-kind clips]
        "falseChanges": [sum(r["cleaned"] != r["heard"] for r in same), len(same)],
        "exactCorrected": [sum(r["cleaned"] == r["expectedCorrected"] for r in part), len(part)],
    }


def grammar_effect(rows):
    """What the grammar step (the Standard model's spelling, punctuation, capital, agreement and verb-form fixes applied to the clean-up B text, as the app does) did on
    `rows`, each with `cleaned` (clean-up B alone) and `grammared` (B then the grammar step): the same four numbers on `grammared`, and how many clips the step changed,
    how many it made exact against the corrected reference (`helped`) and how many it stopped being exact (`hurt`)."""
    after = four_numbers([{**r, "cleaned": r["grammared"]} for r in rows])
    before = four_numbers(rows)
    same = [r for r in rows if r["kind"] == "unchanged"]
    return {
        "clips": len(rows),
        "changed": sum(r["grammared"] != r["cleaned"] for r in rows),
        "helped": sum(r["cleaned"] != r["expectedCorrected"] and r["grammared"] == r["expectedCorrected"] for r in rows),
        "hurt": sum(r["cleaned"] == r["expectedCorrected"] and r["grammared"] != r["expectedCorrected"] for r in rows),
        "wer": after["wer"],
        "recall": after["recall"],
        "recallBefore": before["recall"],
        "falseChanges": after["falseChanges"],
        "falseChangesByCleanup": [sum(r["cleaned"] != r["heard"] for r in same), len(same)],
        "exactCorrected": after["exactCorrected"],
        "exactCorrectedBefore": before["exactCorrected"],
    }


def halves(rows):
    """Counts for the build half (odd 0-based positions) and the check half (even): strict exact, exact ignoring the final stop, unchanged kept, WER, causes."""
    out = {}
    for name, odd in (("build", True), ("check", False)):
        part = [r for i, r in enumerate(rows) if (i % 2 == 1) == odd]
        causes = {}
        for r in part:
            if r["cleaned"] != r["expected"]:
                causes[why_not_exact(r)] = causes.get(why_not_exact(r), 0) + 1
        loose = [r for r in part if without_final_stop(r["cleaned"], r["expected"]) != r["expected"]]
        loose_causes = {}
        for r in loose:
            loose_causes[why_not_exact(r)] = loose_causes.get(why_not_exact(r), 0) + 1
        ew = [errors(r["said"], r["heard"]) for r in part]
        same = [r for r in part if r["kind"] == "unchanged"]
        out[name] = {
            "clips": len(part),
            "exact": sum(r["cleaned"] == r["expected"] for r in part),
            "exactIgnoringFinalStop": len(part) - len(loose),
            "unchangedKept": [sum(r["cleaned"] == r["expected"] for r in same), len(same)],
            "reviewed": four_numbers(part),
            "wer": round(sum(e for e, _ in ew) / sum(n for _, n in ew), 4),
            "notExact": dict(sorted(causes.items())),
            "notExactIgnoringFinalStop": dict(sorted(loose_causes.items())),
        }
    return out


def run(*args, env=None):
    subprocess.run([str(CLI), *map(str, args)], check=True, cwd=ROOT, env={**os.environ, **(env or {})})


def score(model):
    manifest = json.loads((CLIPS / "manifest.json").read_text(encoding="utf8"))
    with tempfile.TemporaryDirectory() as d:
        wavs, heard, cleaned = Path(d, "wavs.json"), Path(d, "heard.json"), Path(d, "cleaned.json")
        wavs.write_text(json.dumps([str(CLIPS / m["wav"]) for m in manifest]))
        run("transcribe", MODELS / model, wavs, heard, env={"NITPICKY_STEP_SECONDS": "1"})
        got = json.loads(heard.read_text(encoding="utf8"))
        texts = [g["text"] for g in got]
        wavs.write_text(json.dumps(texts))
        run("cleanup", wavs, cleaned)
        clean = json.loads(cleaned.read_text(encoding="utf8"))
    ew = [errors(m["text"], t) for m, t in zip(manifest, texts)]
    ef = [errors(" ".join(w for w in m["text"].split() if re.sub(r"\W", "", w.lower()) not in FILLERS), t) for m, t in zip(manifest, texts)]
    unchanged = [i for i, m in enumerate(manifest) if m["kind"] == "unchanged"]
    exact = sum(c == m["expected"] for c, m in zip(clean, manifest))
    ref = reference()
    rows = [
        {"id": m["id"], "kind": m["kind"], "voice": m["voice"], "said": m["text"], "heard": t, "cleaned": c, "expected": m["expected"], "expectedCorrected": ref[m["id"]], "exact": c == m["expected"]}
        for m, t, c in zip(manifest, texts, clean)
    ]
    audio, seconds = sum(g["audio"] for g in got), sum(g["seconds"] for g in got)
    causes = {}
    for r in rows:
        if not r["exact"]:
            causes[why_not_exact(r)] = causes.get(why_not_exact(r), 0) + 1
    by_kind = {}
    for m, c in zip(manifest, clean):
        k = by_kind.setdefault(m["kind"], [0, 0])
        k[0] += c == m["expected"]
        k[1] += 1
    return {
        "model": model, "clips": len(manifest),
        "wer": round(sum(e for e, _ in ew) / sum(n for _, n in ew), 4),
        "werNoFillers": round(sum(e for e, _ in ef) / sum(n for _, n in ef), 4),
        "exact": exact, "exactShare": round(exact / len(manifest), 4),
        "plain": sum(plain(c) == plain(m["expected"]) for c, m in zip(clean, manifest)),
        "notExact": dict(sorted(causes.items())),
        "unchanged": [sum(clean[i] == manifest[i]["expected"] for i in unchanged), len(unchanged)],
        "byKind": {k: f"{a}/{b}" for k, (a, b) in sorted(by_kind.items())},
        "secondsPer10s": round(seconds / audio * 10, 3), "audioSeconds": round(audio, 1),
        "bar": BAR, "meetsBar": exact / len(manifest) >= BAR,
        "halves": halves(rows),
        "reviewed": four_numbers(rows),
        "rows": rows,
    }


def main(models):
    old = json.loads(OUT.read_text(encoding="utf8")) if OUT.exists() else {}
    before = old.get("before") or {r["model"]: halves(r["rows"]) for r in old.get("results", [])}  # the run being replaced, summarised the same way (kept across re-runs)
    results = [score(m) for m in (models or DEFAULT_MODELS)]
    OUT.parent.mkdir(exist_ok=True)
    # the run being replaced, without its rows, kept across re-runs (once: a second re-run keeps the first's)
    review_before = old.get("reviewBefore") or {r["model"]: {k: v for k, v in r.items() if k != "rows"} for r in old.get("results", [])}
    OUT.write_text(json.dumps({"before": before, "reviewBefore": review_before, "results": results}, indent=1, ensure_ascii=False), encoding="utf8")
    for r in results:
        print(f"{r['model']}: WER {r['wer']:.2%} ({r['werNoFillers']:.2%} without fillers), exact {r['exact']}/{r['clips']} ({r['exactShare']:.1%}), "
              f"plain {r['plain']}, not exact because {r['notExact']}, unchanged {r['unchanged'][0]}/{r['unchanged'][1]}, {r['secondsPer10s']} s per 10 s, bar {'met' if r['meetsBar'] else 'NOT met'}")
        print("  by kind:", r["byKind"])
        for name, h in r["halves"].items():
            f = h["reviewed"]
            print(f"  {name} half, four numbers: (a) speech-model WER {f['wer']:.2%}; (b) clean-up recall on clips heard right, ignoring the final mark {f['recall'][0]}/{f['recall'][1]} "
                  f"(of {f['recall'][2]} changed-kind clips); (c) false changes on the must-not-change clips {f['falseChanges'][0]}/{f['falseChanges'][1]}; (d) strict exact against the corrected reference {f['exactCorrected'][0]}/{f['exactCorrected'][1]}")
            print(f"  {name} half: exact {h['exact']}/{h['clips']}, ignoring final stop {h['exactIgnoringFinalStop']}, unchanged kept {h['unchangedKept'][0]}/{h['unchangedKept'][1]}, "
                  f"WER {h['wer']:.2%}, not exact {h['notExact']}, still not exact ignoring the final stop {h['notExactIgnoringFinalStop']}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-reference"]:
        write_reference()
    else:
        main(sys.argv[1:])
