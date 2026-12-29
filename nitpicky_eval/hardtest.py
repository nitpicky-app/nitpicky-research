"""The hard test (real-examples/data.json, 132 items written for us: 82 with errors, 50 correct; points per difficulty, easy
misses cost most), scored with real-examples/score.py. Systems: the browser model alone, the full browser tier
(as the extension would run it: quote guard on) and Grammarly's GECToR. Paragraph items are split into sentences, as the extension
does, and joined again. Outputs: runs/hardtest.<system>.txt.

uv run --extra models python -m nitpicky_eval.hardtest
uv run --extra models python -m nitpicky_eval.hardtest v2   (blind: data2.json with score2.py --summary; prints totals only, and the
    coder never opens the test file or the outputs)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

DATA = Path("real-examples/data.json")
SPLIT = re.compile(r"(?<=[.?!])\s+(?=[A-Z\"])")


def main(version=""):
    global DATA
    scorer, extra, tag = "real-examples/score.py", [], ""
    if version == "v2":
        DATA, scorer, extra, tag = Path("real-examples/data2.json"), "real-examples/score2.py", ["--summary"], "-v2"
    from nitpicky_model.tagger import Tagger

    from .easy_merge import COMMA_PATH, merge, sound_edits
    from .github_typo import gector
    from .switch import outputs
    items = json.loads(DATA.read_text(encoding="utf-8"))["items"]
    parts = [SPLIT.split(it["text"]) for it in items]
    flat = [s for p in parts for s in p]
    st, verbs = {"keep_confidence": 0.0, "min_error_prob": 0.6}, "data/gector/verb-form-vocab.txt"
    base = outputs(Tagger("data/job-gector/out/debertabase-g8-best", verbs), flat, st)
    easy = outputs(Tagger("data/job-gector/out/debertabase-g8-easybig-best", verbs, max_length=128), flat, st)
    comma = outputs(Tagger(COMMA_PATH, verbs), flat, st)
    sound = sound_edits(f"hardtest{tag}", flat)
    systems = {"browser-model": base,
               "full-tier": [merge(s, b, e, True, True, c, quote_guard=True, sound=h) for s, b, e, c, h in zip(flat, base, easy, comma, sound)],
               "gector": gector(flat), "gector-2024": gector(flat, "gector-2024")}
    for name, outs in systems.items():
        joined, k = [], 0
        for p in parts:
            joined.append(" ".join(outs[k:k + len(p)]))
            k += len(p)
        path = Path(f"runs/hardtest{tag}.{name}.txt")
        path.write_text("\n".join(joined) + "\n", encoding="utf-8", newline="\n")
        print(f"===== {name}", flush=True)
        subprocess.run([sys.executable, "-I", scorer, str(DATA), str(path), *extra], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
