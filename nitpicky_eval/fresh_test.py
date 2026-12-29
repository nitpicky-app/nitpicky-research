"""Fresh independent test: real human fixes from sources no model here was trained or tuned on.
  Stack Exchange: 8 sites never used (data/stackexchange-test: bicycles, boardgames, chess, gaming, mechanics, sports, woodworking,
    writers), edits by someone other than the writer or whose comment says it fixes the writing.
  Wikipedia newcomer copyedits, 2024-09 to 2025-05 (data/wikiedits-multigec, lang-uk WikiEdits-MultiGEC, English).
Each pair is a sentence (or two, for a split run-on) before and after, 1-3 words changed (nitpicky_data.wiked.usable); the fixed
sentence is the correct twin. Scored like the GitHub typo test (fixed / partly / wrong / missed / false alarms), per kind, for the
browser model, the full browser tier (as the extension runs it) and Grammarly's GECToR. Model outputs cached in runs/fresh.taggers.json.

uv run --extra models python -m nitpicky_eval.fresh_test build   -> data/fresh-test.jsonl
uv run --extra models python -m nitpicky_eval.fresh_test         -> scores
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

OUT = Path("data/fresh-test.jsonl")
PER_SOURCE = 1500


def kind(src, tgt):
    from .github_typo import kind as base_kind
    if len(re.findall(r"[.?!](?:\s|$)", tgt)) > len(re.findall(r"[.?!](?:\s|$)", src)) and re.search(r"[.?!] [A-Z]", tgt):
        return "run-on"
    k = base_kind(src, tgt)
    if k == "punctuation" and tgt.count(",") > src.count(","):
        return "comma"
    return k


def build():
    from nitpicky_data.open_set import key, test_sentences
    from nitpicky_data.rewrite_set import SENTENCE_BREAK
    from nitpicky_data.stackedits import site_pairs
    from nitpicky_data.wiked import usable
    held, seen, rng = test_sentences(), set(), random.Random(71)
    se = []
    for path in sorted(Path("data/stackexchange-test").glob("*.PostHistory.xml")):
        found = [r for r in site_pairs(path, held, seen) if r["by_other"] or r["says_fix"]]
        se += found
        print(path.name, len(found), flush=True)
    rng.shuffle(se)
    per_doc, se_rows = Counter(), []
    for r in se:
        if per_doc[r["doc"]] < 1:
            per_doc[r["doc"]] += 1
            se_rows.append({"wrong": r["input"], "right": r["target"], "source": r["source"], "doc": r["doc"]})
    wiki = []
    for n, line in enumerate(Path("data/wikiedits-multigec/english.jsonl").read_text(encoding="utf-8").splitlines()):
        r = json.loads(line)
        a, b = SENTENCE_BREAK.split(" ".join(r["text"].split())), SENTENCE_BREAK.split(" ".join(r["correction"].split()))
        from difflib import SequenceMatcher
        for t, x1, x2, y1, y2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if t == "replace" and x2 - x1 <= 2 and y2 - y1 <= 2:
                src, tgt = " ".join(a[x1:x2]), " ".join(b[y1:y2])
                if src != tgt and key(src) not in held and key(src) not in seen and usable(src, tgt):
                    seen.add(key(src))
                    wiki.append({"wrong": src, "right": tgt, "source": "wikipedia-copyedit-2025", "doc": f"wikiedits-{n}"})
                    break  # one pair per article
    rng.shuffle(wiki)
    rows = se_rows[:PER_SOURCE] + wiki[:PER_SOURCE]
    for r in rows:
        r["kind"] = kind(r["wrong"], r["right"])
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(se_rows)} Stack Exchange and {len(wiki)} Wikipedia pairs usable; kept {len(rows)}: {Counter(r['kind'] for r in rows)}")


def main():
    from nitpicky_model.tagger import Tagger

    from .easy_merge import COMMA_PATH, merge, sound_edits
    from .github_typo import gector, tally
    from .switch import outputs
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    cache_path = Path("runs/fresh.taggers.json")
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    st, verbs = {"keep_confidence": 0.0, "min_error_prob": 0.6}, "data/gector/verb-form-vocab.txt"
    makers = {"base": lambda: outputs(Tagger("data/job-gector/out/debertabase-g8-best", verbs), texts, st),
              "easy": lambda: outputs(Tagger("data/job-gector/out/debertabase-g8-easybig-best", verbs, max_length=128), texts, st),
              "comma": lambda: outputs(Tagger(COMMA_PATH, verbs), texts, st), "gector": lambda: gector(texts), "gector2024": lambda: gector(texts, "gector-2024")}
    for name, make in makers.items():
        if len(cache.get(name, [])) != len(texts):
            cache[name] = make()
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    sound = sound_edits("fresh", texts)
    systems = {"browser model": cache["base"],
               "full browser tier": [merge(t, b, e, True, True, c, quote_guard=True, sound=h)
                                     for t, b, e, c, h in zip(texts, cache["base"], cache["easy"], cache["comma"], sound)],
               "Grammarly GECToR": cache["gector"], "GECToR-2024": cache["gector2024"]}
    for source in ("all", "stackexchange", "wikipedia"):
        idx = [k for k, r in enumerate(rows) if source == "all" or r["source"].startswith(source)]
        sub = [rows[k] for k in idx]
        print(f"=== {source}: {len(sub)} pairs", flush=True)
        for name, outs in systems.items():
            o = [outs[k] for k in idx] + [outs[len(rows) + k] for k in idx]
            k_ = tally(sub, o)
            a = k_["ALL"]
            kinds = " | ".join(f"{kk} {k_[kk]['fixed']}/{k_[kk]['n']}" for kk, _ in Counter(r["kind"] for r in sub).most_common())
            print(f"  {name:<18} fixed {a['fixed'] / a['n']:.1%}  partly {a['partly'] / a['n']:.1%}  wrong {a['wrong'] / a['n']:.1%}  "
                  f"missed {a['missed'] / a['n']:.1%}  false alarms {a['alarm'] / a['n']:.1%}\n     {kinds}", flush=True)


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else main()
