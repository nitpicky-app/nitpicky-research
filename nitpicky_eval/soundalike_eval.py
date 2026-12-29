"""Does the sound-alike head earn its place? Three versions of the browser tier, on the tuning sets, CoNLL, BEA dev,
fiction, casual, the easy test and the GitHub typo test:
  tier:        the current full tier
  + head:      the head's edits added first, where nothing else edits
  head only:   the head does sound-alikes; the easy model keeps only its run-on splits (the step toward dropping that model)
Head edits are cached in runs/soundalike.<set>.json.

uv run --extra models python -m nitpicky_eval.soundalike_eval
"""
import json
import re
import tempfile
from pathlib import Path

from .__main__ import read_lines
from .baselines import BENCHMARKS
from .easy_merge import BASE, COMMA, EASY, merge
from .grammar import read_m2, score
from .sweep import m2_block
from .voice import only_added_commas

from nitpicky_model.soundalike import CACHE_TAG, HEAD_DIR

HEAD = []
THRESHOLDS = {}  # set -> threshold; filled by main() from --thresholds


def head_edits(name, texts):
    """The head's edits for texts at THRESHOLDS; its raw candidates are cached in runs/soundalike-cands.<name>.json."""
    path = Path(f"runs/soundalike-cands{CACHE_TAG}.{name}.json")
    cands = None
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["texts"] == texts:
            cands = cached["cands"]
    if cands is None:
        if not HEAD:
            from nitpicky_model.soundalike import SoundAlike
            HEAD.append(SoundAlike())
        cands = HEAD[0].candidates(texts)
        path.write_text(json.dumps({"texts": texts, "cands": cands}), encoding="utf-8")
    return [[{k: c[k] for k in ("start", "end", "replacement")} for c in cs if c["p"] >= THRESHOLDS.get(c["set"], 1.01)] for cs in cands]


def runon_only(old, new):
    return bool(re.search(r"[.;!?] [A-Z]", new)) and not re.search(r"[.;!?] [A-Z]", old)


def versions(texts, base, easy, comma, sound):
    return {"tier": [merge(t, b, e, True, True, c) for t, b, e, c in zip(texts, base, easy, comma)],
            "+ head": [merge(t, b, e, True, True, c, sound=h) for t, b, e, c, h in zip(texts, base, easy, comma, sound)],
            "head only": [merge(t, b, e, True, True, c, sound=h, easy_kinds=runon_only) for t, b, e, c, h in zip(texts, base, easy, comma, sound)]}


def main(thresholds=None):
    THRESHOLDS.clear()
    THRESHOLDS.update({int(k): v for k, v in (thresholds or json.loads((Path(HEAD_DIR) / "head.json").read_text(encoding="utf-8"))["thresholds"]).items()})
    norm = lambda s: " ".join(s.split())
    beyond = lambda s, o: norm(o) != norm(s) and not only_added_commas(s.split(), o.split())
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        inputs = read_lines(Path(f"runs/{BASE}.{bench}.filtered.input.txt"))
        outs = versions(inputs, *(read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (BASE, EASY, COMMA)), head_edits(bench, inputs))
        line = f"{bench:<14}"
        for name, o in outs.items():
            if bench in ("voice", "casual"):
                line += f" | {name}: {sum(beyond(s, x) for s, x in zip(inputs, o)) / len(inputs):.1%} changed"
                continue
            ref = BENCHMARKS[bench]
            srcs, clean = read_m2(ref)
            with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
                f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, o)) + "\n\n")
            touched = sum(c and beyond(r, x) for c, x, r in zip(clean, o, inputs)) / max(sum(clean), 1)
            line += f" | {name}: {score(f.name, ref)['f0.5']:.4f} ({touched:.1%})"
        print(line, flush=True)
    # The GitHub typo test (independent) and the old easy test, from cached model outputs.
    from .github_typo import PROSE, tally
    rows = [json.loads(line) for line in PROSE.read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    c = json.loads(Path("runs/github-typo.taggers.json").read_text(encoding="utf-8"))
    for name, o in versions(texts, c["base"], c["easy"], c["comma"], head_edits("github-typo", texts)).items():
        k = tally(rows, o)
        a = k["ALL"]
        print(f"GitHub {name:<10} fixed {a['fixed'] / a['n']:.1%}  wrong {a['wrong'] / a['n']:.1%}  false alarms {a['alarm'] / a['n']:.1%}  "
              f"sound-alike {k['sound-alike']['fixed']}/{k['sound-alike']['n']}  word {k['word']['fixed']}/{k['word']['n']}", flush=True)
    easy_rows = [json.loads(line) for line in Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in easy_rows] + [r["right"] for r in easy_rows]
    cache = Path("runs/easy.taggers.json")
    if not cache.exists():
        from nitpicky_model.tagger import Tagger

        from .easy_merge import COMMA_PATH
        from .switch import outputs
        st, verbs = {"keep_confidence": 0.0, "min_error_prob": 0.6}, "data/gector/verb-form-vocab.txt"
        cache.write_text(json.dumps({"base": outputs(Tagger("data/job-gector/out/debertabase-g8-best", verbs), texts, st),
                                     "easy": outputs(Tagger("data/job-gector/out/debertabase-g8-easybig-best", verbs, max_length=128), texts, st),
                                     "comma": outputs(Tagger(COMMA_PATH, verbs), texts, st)}), encoding="utf-8")
    c = json.loads(cache.read_text(encoding="utf-8"))
    for name, o in versions(texts, c["base"], c["easy"], c["comma"], head_edits("easy", texts)).items():
        n = len(easy_rows)
        fixed = [norm(w) == norm(r["right"]) for w, r in zip(o[:n], easy_rows)]
        alarms = sum(norm(x) != norm(r["right"]) for x, r in zip(o[n:], easy_rows))
        sound = sum(f for f, r in zip(fixed, easy_rows) if r["kind"].startswith("sound"))
        print(f"easy   {name:<10} fixed {sum(fixed)}/{n}, false alarms {alarms}, sound-alikes {sound}/22", flush=True)


if __name__ == "__main__":
    main()
