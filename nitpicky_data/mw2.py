"""The 12B's missing-word and real-word fixes as extra rows in SE2's recipe (Standard's main tagger).

The 12B probe corrected 75,000 pool sentences for B1 (data/job-llm/out-b1). B1b's lesson: take only its edits of reliable types.
Each of its span edits is typed by ERRANT through B1b's code path (g15b.extra_edits with no base edits); a sentence is kept if any
edit's every type is in TYPES (R:OTHER only when one token becomes one token), and its target is the source plus ONLY those edits.

edits I N  shard I of N of the 12B's changed sentences -> data/mw2/edits.I.jsonl (resumable: a finished shard is skipped)
build N    select, cap, tag (Grammarly preprocess), insert at random places into SE2's human file -> data/job-mw2
           (private dataset your-name/nitpicky-mw2-data; SE2's folder otherwise unchanged)
uv run --extra models python -m nitpicky_data.mw2 test
"""
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

OUT = Path("data/mw2")
JOB = Path("data/job-mw2")
LLM = "data/job-llm/out-b1/gemma-4-12B-export.outputs.jsonl"
POOL = "data/job-llm/b1-pool.jsonl"
CAP = 40_000
MISSING = {"M:DET", "M:PREP", "M:PRON", "M:VERB", "M:VERB:TENSE", "M:VERB:FORM", "M:CONJ", "M:PART", "M:ADV", "M:ADJ", "M:NOUN", "M:OTHER"}
REALWORD = {"R:PREP", "R:PRON", "R:DET", "R:VERB:TENSE", "R:VERB:FORM", "R:VERB:SVA", "R:OTHER"}
TYPES = MISSING | REALWORD


def allowed(edits):
    """edits {(start, end, correction): type} of ONE span edit: kept if every type is in TYPES, R:OTHER only one token -> one."""
    return bool(edits) and all(t in TYPES and (t != "R:OTHER" or (b - a == 1 and len(c.split()) == 1)) for (a, b, c), t in edits.items())


def typed(raw, out):
    """The 12B's span edits on raw, each with its ERRANT edits (B1b's path: g15b.extra_edits against no base edits)."""
    from nitpicky_eval import g15b
    from nitpicky_eval.grammar import annotator
    src = " ".join(t.text for t in annotator().parse(raw, True))
    return g15b.extra_edits(src, raw, raw, " ".join(out.split()) or raw)


def edits(shard, nshards):
    shard, nshards = int(shard), int(nshards)
    dest = OUT / f"edits.{shard}.jsonl"
    if dest.exists():
        print(f"{dest}: done already")
        return
    pool = {r["i"]: r for r in map(json.loads, open(POOL, encoding="utf-8"))}
    outs = [r for r in map(json.loads, open(LLM, encoding="utf-8")) if r["benchmark"] == "pool"]
    changed = [r for r in outs if " ".join(r["out"].split()) and " ".join(r["out"].split()) != " ".join(pool[r["i"]]["text"].split())]
    rows = []
    for r in changed[shard::nshards]:
        raw = pool[r["i"]]["text"]
        rows.append({"i": r["i"], "source": pool[r["i"]]["source"], "input": raw,
                     "edits": [[e, [[list(k), t] for k, t in ed.items()]] for e, ed in typed(raw, r["out"])]})
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(dest)
    print(f"{dest}: {len(rows)} changed sentences")


def select(row, base):
    """(target, kept types, added types) for one typed row. base = G7's target for the same sentence (its row in SE2's vote labels).
    Kept: the 12B's allowed span edits, minus word moves (an insertion of a word that one of its dropped edits deletes). B1b's
    merge: the target is G7's target plus the kept edits that touch none of G7's edits; a kept edit G7 already makes counts as
    agreed. The row is kept if at least one kept edit is in its target (agreed or added)."""
    from nitpicky_model.edits import apply_edits, span_edits
    raw = row["input"]
    ed = [(e, {tuple(k): t for k, t in x}) for e, x in row["edits"]]
    deleted = {raw[e["start"]:e["end"]].strip().lower() for e, x in ed if not allowed(x) and any(t.startswith("U:") for t in x.values())}
    keep = [(e, x) for e, x in ed if allowed(x) and not (any(t.startswith("M:") for t in x.values()) and any(c.lower() in deleted for _, _, c in x))]
    taken = span_edits(raw, base)
    touches = lambda e: [t for t in taken if e["start"] < t["end"] and t["start"] < e["end"] or e["start"] == t["start"]]
    added = [(e, x) for e, x in keep if not touches(e)]
    agreed = [(e, x) for e, x in keep if any((t["start"], t["end"], t["replacement"]) == (e["start"], e["end"], e["replacement"]) for t in touches(e))]
    if not added and not agreed:
        return None, [], []
    target = " ".join(apply_edits(raw, sorted(taken + [e for e, _ in added], key=lambda e: e["start"])).split())
    return target, [t for _, x in added + agreed for t in x.values()], [t for _, x in added for t in x.values()]


def build(nshards):
    from nitpicky_eval.grammar import annotator

    from . import eg1
    rows = [json.loads(l) for i in range(int(nshards)) for l in (OUT / f"edits.{i}.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = {r["i"] for r in rows}
    g7 = {r["i"]: r["target"] for r in map(json.loads, open("data/job-se2/labels.jsonl", encoding="utf-8")) if r["i"] in ids}
    all_types = Counter(t for r in rows for _, ed in r["edits"] for _, t in ed)
    picked = []
    for r in rows:
        target, types, added = select(r, g7[r["i"]])
        if target:
            picked.append({"i": r["i"], "source": r["source"], "input": r["input"], "target": target, "types": types, "added": added,
                           "other_12b_edits": sum(not allowed({tuple(k): t for k, t in ed}) for _, ed in r["edits"])})
    found = len(picked)
    picked.sort(key=lambda r: r["i"])
    random.Random(1129).shuffle(picked)
    picked = picked[:CAP]
    kinds = Counter(t for r in picked for t in r["types"])
    report = {"changed_sentences_typed": len(rows), "found": found, "kept_rows": len(picked), "cap": CAP,
              "types_kept": dict(kinds.most_common()),
              "missing_word_edits": sum(n for t, n in kinds.items() if t in MISSING),
              "real_word_edits": sum(n for t, n in kinds.items() if t in REALWORD),
              "rows_with_other_12b_edits_dropped": sum(r["other_12b_edits"] > 0 for r in picked),
              "added_types": dict(Counter(t for r in picked for t in r["added"]).most_common()),
              "rows_with_an_added_edit": sum(bool(r["added"]) for r in picked),
              "rows_equal_to_g7_target": sum(r["target"] == " ".join(g7[r["i"]].split()) for r in picked),
              "by_source": dict(Counter(r["source"] for r in picked).most_common()),
              "all_12b_types_top": dict(all_types.most_common(30))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    eg1.OUT = OUT  # eg1.tag_parallel writes its parts under eg1.OUT
    tagged = eg1.tag_parallel(picked, annotator().nlp)
    into_se2(tagged, OUT, JOB, "mw2", report)


def into_se2(tagged, out, launch, name, report):
    """Each tagged row goes in at a random place in SE2's human file (SE2's own order kept; job_student.mix shuffles everything
    anyway) -> `launch` = SE2's folder with <name>.train.tagged in place of se2.train.tagged (dataset your-name/nitpicky-<name>-data)."""
    se2 = Path("data/job-se2/se2.train.tagged").read_text(encoding="utf-8").splitlines()
    rng = random.Random(30)
    slots = sorted(rng.randrange(len(se2) + 1) for _ in tagged)
    rng.shuffle(tagged)
    human, j = [], 0
    for k, line in enumerate(se2 + [None]):
        while j < len(slots) and slots[j] == k:
            human.append(tagged[j])
            j += 1
        if line is not None:
            human.append(line)
    assert len(human) == len(se2) + len(tagged) and j == len(tagged)
    report |= {"tagged": len(tagged), "tagged_all_keep": sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in tagged),
               "se2_human_rows": len(se2), "human_rows": len(human), "total_with_vote_labels": len(human) + 350_000}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    shutil.rmtree(launch, ignore_errors=True)
    shutil.copytree("data/job-se2", launch, ignore=shutil.ignore_patterns("se2.train.tagged", "dataset-metadata.json"))
    (launch / f"{name}.train.tagged").write_text("\n".join(human) + "\n", encoding="utf-8")
    (launch / "dataset-metadata.json").write_text(json.dumps({"title": f"nitpicky-{name}-data", "id": f"your-name/nitpicky-{name}-data",
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(f"{launch}: ready")


def test():
    assert allowed({(3, 3, "of"): "M:PREP"}) and allowed({(2, 3, "has"): "R:VERB:SVA"})
    assert allowed({(2, 3, "other"): "R:OTHER"}) and not allowed({(2, 4, "a b"): "R:OTHER"})
    assert not allowed({(3, 3, ","): "M:PUNCT"}) and not allowed({(3, 3, "of"): "M:PREP", (5, 6, "x"): "R:SPELL"}) and not allowed({})
    raw = "I enjoy all them and he have went home ."
    got = typed(raw, "I love all of them and he has gone home .")
    row = {"input": raw, "edits": [[e, [[list(k), t] for k, t in ed.items()]] for e, ed in got]}
    target, types, added = select(row, raw)  # G7 changed nothing: source + allowed edits; R:VERB (enjoy -> love) dropped
    assert target == "I enjoy all of them and he has gone home .", target
    assert types == added == ["M:PREP", "R:VERB:SVA", "R:VERB:FORM"], types
    # G7 has 'of' (agreed) and 'gone', which touches the 12B's one span 'have went' -> 'has gone', so that span is dropped whole
    target, types, added = select(row, "I enjoy all of them and he have gone home .")
    assert (target, types, added) == ("I enjoy all of them and he have gone home .", ["M:PREP"], []), (target, types, added)
    target, _, _ = select(row, "I enjoy all of them and he had gone home .")  # G7's 'had' wins over the 12B's touching 'has gone'
    assert target == "I enjoy all of them and he had gone home .", target
    moved = typed("If I even could go.", "If I could even go.")
    assert select({"input": "If I even could go.", "edits": [[e, [[list(k), t] for k, t in ed.items()]] for e, ed in moved]},
                  "If I even could go.")[0] is None, moved  # a word move is never half-applied
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    {"edits": edits, "build": build, "test": test}[sys.argv[1]](*sys.argv[2:])
