"""E2-rewrite: the extension's rewrite checks must give the same answer as nitpicky_eval.rewrite.passes on every saved rewrite.

uv run --no-sync python -m nitpicky_model.test_rewrite_parity [--rust]

--rust checks the native engine (desktop/engine-cli's rewrite-checks, built by nitpicky_model.rust_engine) instead of the JavaScript.
NITPICKY_DATA_ROOT=<a checkout with runs/ and data/>: read the saved rewrites there (both are git-ignored, so a git worktree has
none); the code under test still comes from this checkout.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.rewrite import DEV_SET, HEDGES, TEST_SET, _EXTRA_TELLS, chosen, passes
from nitpicky_model import rust_engine

from .edits import PROMPTS

EXTENSION = Path(__file__).resolve().parent.parent / "extension" / "public"

HAND = [("He may go in May, the following year after 2006, for ten days.", "He may go in 2007, on May, for 10 days."),
        ("About 5 per cent of twenty-five thousand said so.", "About 5% of 25,000 claimed it, according to him."), ("The 2nd of a dozen can't win.", "The second of 12 cannot win."),
        ("It was half done and they were tired.", "It is 50% done and they are tired in the next year."),
        ("The match starts at 11:57 today.", "The match begins at 11:57 today, on time."),
        ('He said “stop now” and left.', 'He said “halt now” and went off.'),
        ("We tested it on Monday.", "We tested it on Monday; it worked."), ("It works.", "It works."),
        ("He did not go.", "He went there."),
        ("I can't go to the party tonight.", "I cannot go to the party this evening."), ("I can't go to the party tonight.", "I can go to the party this evening."),
        ("I won't go to the party tonight.", "I will not go to the party this evening."), ("I can't go to the party tonight.", "I can not go to the party this evening."), ("I saw it.", "Notably, I saw it then.")]

SCRIPT = """
const fs = require("fs");
for (const f of ["ai-tells.js", "rules.js", "rules-new.js", "llm-engine.js", "writing-tools.js"]) require(process.argv[2] + "/" + f);
const T = globalThis.NitpickyTools;
const given = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const long = given.long;
const parts = T.rewritePassages(long);
fs.writeFileSync(process.argv[4], JSON.stringify({
  passes: given.pairs.map(([a, b]) => T.rewritePasses(a, b)),
  problems: given.pairs.map(([a, b]) => T.rewriteProblems(a, b)),
  chosen: given.triples.map(([s, f, r]) => T.rewriteChosen(s, f, r)),
  prompt: T.REWRITE_PROMPT("x"), first: T.rewriteRequest("x"), retry: T.rewriteRequest("x", true),
  promptMid: T.REWRITE_PROMPT("x", "mid"), midRequest: T.rewriteRequest("x", false, "mid"),
  chrf: given.chrf.map(([a, b]) => T.chrf(a, b)),
  mbr: given.mbr.map(([s, cands]) => T.mbrPick(s, cands, cands.map((c) => T.rewritePasses(s, c)))),
  slips: given.pairs.map(([a, b]) => T.slipFlags(a, b)),
  violation: given.pairs.map(([a, b]) => { const v = T.firstViolation(a, b.trim()), t = b.trim(); return v && v.map((i) => Array.from(t.slice(0, i)).length); }),
  tells: globalThis.NITPICKY_REWRITE_TELLS, hedges: globalThis.NITPICKY_HEDGES,
  parts, rejoined: parts.chunks.map((c, i) => c + (parts.seps[i] || "")).join(""),
}));
"""


def runs():
    """(original, output) for every saved rewrite of the test set and of the dev passages."""
    test = [json.loads(l)["text"] for l in TEST_SET.read_text(encoding="utf-8").splitlines()]
    dev = [r["text"] for r in map(json.loads, DEV_SET.read_text(encoding="utf-8").splitlines()) if r.get("split") == "dev"]
    pairs = []
    for path in sorted(Path("runs").glob("*.rewrite.progress.jsonl")) + sorted(Path("runs").glob("*.rewrite.final.jsonl")):
        srcs = dev if ".dev." in path.name else test
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            if r["i"] < len(srcs):
                pairs.append((srcs[r["i"]], r["out"]))
    triples = []
    for tries in Path("runs").glob("nitpicky-rewriter-1.7b-retry1*.rewrite.try1.jsonl"):
        srcs = dev if ".dev." in tries.name else test
        first = {r["i"]: r["out"] for r in map(json.loads, Path(str(tries).replace(".try1.", ".progress.")).read_text(encoding="utf-8").splitlines())}
        triples += [(srcs[r["i"]], first[r["i"]], r["out"]) for r in map(json.loads, tries.read_text(encoding="utf-8").splitlines())]
    return pairs, triples


def check_decoding(js, pairs, mbr):
    """The decoding pieces (A-mid's prompt) against nitpicky_eval.rv and training/run_state.py."""
    from nitpicky_eval import rv
    from training import run_state
    os.environ["TASK"] = "rewrite"
    assert js["promptMid"] == run_state.prompt("x", amount="mid"), "A-mid's prompt differs from the trained one"
    assert js["prompt"] == run_state.prompt("x")
    assert js["midRequest"] == {"prompt": js["promptMid"], "n_predict": 64, "stop": ["\n"], "temperature": 0, "top_k": 1, "repeat_penalty": 1.0}
    off = [(a, b, x, rv.chrf(a, b)) for (a, b), x in zip(pairs[:300], js["chrf"]) if abs(x - rv.chrf(a, b)) > 1e-9]
    assert not off, off[:3]
    wrong = [s for (s, cands), got in zip(mbr, js["mbr"]) if got != rv.mbr_pick(s, cands)]
    assert not wrong, f"{len(wrong)} of {len(mbr)} MBR picks differ"
    off = [(a, b, x, rv.slip_flags(a, b)) for (a, b), x in zip(pairs, js["slips"]) if x != rv.slip_flags(a, b)]
    assert not off and len(js["slips"]) == len(pairs), (len(off), off[:3])
    differ = [(a, b, v, rv.first_violation(a, b.strip())) for (a, b), v in zip(pairs, js["violation"])
              if (None if v is None else tuple(v)) != rv.first_violation(a, b.strip())]
    assert not differ, differ[:3]


def main():
    rust = "--rust" in sys.argv
    if os.environ.get("NITPICKY_DATA_ROOT"):
        os.chdir(os.environ["NITPICKY_DATA_ROOT"])  # runs/, TEST_SET and DEV_SET are read relative to the working folder
    pairs, triples = runs()
    pairs += HAND
    long = " ".join(json.loads(l)["text"] for l in TEST_SET.read_text(encoding="utf-8").splitlines()[:4])  # ~250 words
    with tempfile.TemporaryDirectory() as tmp:
        given, answers, script = Path(tmp, "given.json"), Path(tmp, "answers.json"), Path(tmp, "run.js")
        mbr = [[s, [f, r, s]] for s, f, r in triples[:150]]
        given.write_text(json.dumps({"pairs": pairs, "triples": triples, "long": long, "chrf": pairs[:300], "mbr": mbr}, ensure_ascii=False), encoding="utf-8")
        script.write_text(SCRIPT, encoding="utf-8")
        subprocess.run(["node", str(script), str(EXTENSION), str(given), str(answers)], check=True)
        got = json.loads(answers.read_text(encoding="utf-8"))
        check_decoding(got, pairs, mbr)
        if rust:  # the JS stays the reference for the messages, which Python doesn't word the same way
            js = got
            rust_engine.run("rewrite-checks", str(given), str(answers))
            got = json.loads(answers.read_text(encoding="utf-8"))
            differ = [(a, b, x, y) for (a, b), x, y in zip(pairs, js["problems"], got["problems"]) if x != y]
            for a, b, x, y in differ[:5]:
                print("js", x, "rust", y, "\n  ", a[:120], "\n  ", b[:120])
            assert not differ and len(got["problems"]) == len(pairs), f"{len(differ)} of {len(pairs)} problem lists differ from the JS"
            assert all(abs(x - y) < 1e-9 for x, y in zip(got["chrf"], js["chrf"])) and len(got["chrf"]) == len(js["chrf"]), "chrF differs"
            exact = {k: v for k, v in js.items() if k != "chrf"}
            assert {k: got[k] for k in exact} == exact, [k for k in exact if got.get(k) != exact[k]]  # also checks the Rust violations and MBR picks against the JS's
            check_decoding(got, pairs, mbr)  # and the Rust ones against Python

    wrong = [(a, b, g) for (a, b), g in zip(pairs, got["passes"]) if g != passes(a, b)]
    for a, b, g in wrong[:5]:
        print("python", passes(a, b), "js", g, "\n  ", a[:120], "\n  ", b[:120])
    assert not wrong, f"{len(wrong)} of {len(pairs)} pairs differ"
    assert all(bool(p) != ok for p, ok in zip(got["problems"], got["passes"])), "rewriteProblems must be empty exactly when it passes"
    assert got["chosen"] == [chosen(*t) for t in triples]
    assert got["prompt"] == PROMPTS["voice-rewrite"].format("x")
    assert got["first"] == {"prompt": got["prompt"], "n_predict": 64, "stop": ["\n"], "temperature": 0, "top_k": 1, "repeat_penalty": 1.0}
    assert got["retry"] == {"prompt": got["prompt"], "n_predict": 64, "stop": ["\n"], "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 14}
    assert sorted(got["tells"]) == sorted(_EXTRA_TELLS) and got["hedges"] == HEDGES
    assert got["rejoined"] == long and len(got["parts"]["chunks"]) >= 3
    assert all(len(c.split()) <= 120 for c in got["parts"]["chunks"]), [len(c.split()) for c in got["parts"]["chunks"]]
    print(f"{len(pairs)} pairs and {len(triples)} retries match")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
