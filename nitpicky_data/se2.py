"""Standard's main tagger retrained (the G8 recipe from scratch) with real fixes from 48 more Stack Exchange sites.

Human pairs = web3h (74,809, as shipped) + SE-more pairs (data/stackexchange-more/stack-edits-more.jsonl, nitpicky_data.stackedits) that
someone other than the writer made AND whose edit comment names a writing fix (STRICT: typo, grammar, spelling, punctuation, capitals,
proofreading, copyediting; G8c's note: "filtered harder ... before another try"), plus sentences the same copyedits left
untouched (the corpus's own unchanged share), sampled so the SE rows are as error-dense as web3h (47.6% unchanged).

Dedupe on the letters-and-digits key against every evaluated set (wi24.protected: BEA dev/test, W&I 2019 train, CoNLL, CWEB, GMEG,
everyday dev + heldout.json, kinds dev/test by keys in memory, fiction/casual style sets), plus casual-real dev/test (in memory, never
printed), the fresh test and splice style files, and every sentence ever posted on the 8 reserved test sites (data/stackexchange-test,
keys hashed into data/se2/test-site-keys.txt). Test-set texts are never printed or written; only counts are.

uv run --no-sync python -m nitpicky_data.se2 testkeys <site...>    # hashed sentence keys of reserved test sites (sliced by site)
uv run --no-sync python -m nitpicky_data.se2 unchanged <site...>   # untouched sentences of the chosen copyedits -> data/se2/unchanged/
uv run --extra models python -m nitpicky_data.se2 build            # dedupe, sample, tag -> data/job-se2 (private dataset)
uv run --no-sync python -m nitpicky_data.se2 selftest
"""
import hashlib
import json
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from nitpicky_eval.everyday import key

from .rewrite_set import SENTENCE_BREAK
from .stackedits import BODY, prose

SE = Path("data/stackexchange-more")
PAIRS = SE / "stack-edits-more.jsonl"
TEST_SITES = Path("data/stackexchange-test")
OUT = Path("data/se2")
JOB = Path("data/job-se2")
STRICT = re.compile(r"typo|grammar|spelling|spelt|punctuat|capitali[sz]|proofread|copy ?edit", re.I)
WEB3H_UNCHANGED = 35_572 / 74_809  # web3h.train.tagged's all-$KEEP share
PER_DOC = 2  # untouched sentences taken per post at most


def h(k):
    return hashlib.sha256(k.encode()).hexdigest()[:20]


def sentences(markdown):
    return [s for para in prose(markdown) for s in SENTENCE_BREAK.split(para)]


def plain(s):
    """An untouched sentence worth a $KEEP row: the pairs' length range (8-50 words), ASCII prose, a capital start and an end mark."""
    return s.isascii() and 8 <= len(s.split()) <= 50 and s[:1].isupper() and s[-1:] in ".?!" and "http" not in s and "  " not in s


def chosen(rows):
    return [r for r in rows if r["by_other"] and STRICT.search(r["comment"])]


def testkeys(*sites):
    """Hashed keys of every sentence of every body revision on the reserved test sites, merged into data/se2/test-site-keys.txt."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "test-site-keys.txt"
    have = set(path.read_text(encoding="utf-8").split()) if path.exists() else set()
    for site in sites:
        got = set()
        for _, row in ET.iterparse(TEST_SITES / f"{site}.PostHistory.xml"):
            if row.tag == "row" and row.get("PostHistoryTypeId") in BODY and row.get("Text"):
                got |= {h(k) for s in sentences(row.get("Text")) if len(k := key(s)) >= 15}
            row.clear()
        have |= got
        print(f"{site}: {len(got)} sentence keys", flush=True)
    path.write_text("\n".join(sorted(have)) + "\n", encoding="utf-8")


def unchanged(*sites):
    """For each chosen copyedit (by someone else, STRICT comment, at least one kept pair): sentences of the edited version that the
    previous version already had, word for word. -> data/se2/unchanged/<site>.jsonl"""
    picks = defaultdict(set)  # doc -> comments of its chosen edits
    for r in chosen(json.loads(l) for l in PAIRS.read_text(encoding="utf-8").splitlines()):
        picks[r["doc"]].add(r["comment"])
    (OUT / "unchanged").mkdir(parents=True, exist_ok=True)
    for site in sites:
        last, owner, out = {}, {}, []
        for _, row in ET.iterparse(SE / site / f"{site}.PostHistory.xml"):
            if row.tag == "row" and row.get("PostHistoryTypeId") in BODY and row.get("Text"):
                doc, text = f"se-{site}-{row.get('PostId')}", row.get("Text")
                if doc in picks:
                    if row.get("PostHistoryTypeId") == "2":
                        owner[doc] = row.get("UserId")
                    if doc in last and row.get("UserId") != owner.get(doc) and (row.get("Comment") or "")[:120] in picks[doc]:
                        before = set(sentences(last[doc]))
                        out += [{"doc": doc, "text": s} for s in dict.fromkeys(sentences(text)) if s in before and plain(s)]
                    last[doc] = text
            row.clear()
        (OUT / "unchanged" / f"{site}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        print(f"{site}: {len(out)} untouched sentences in {len({r['doc'] for r in out})} posts", flush=True)


def protected():
    """wi24's sets + casual-real (both halves), the fresh test and the splice style files; texts stay in memory, never printed."""
    from .wi24 import jsonl, protected as base
    keys = base()
    keys["casual-real"] = {k for half in ("dev", "test") for t in jsonl(f"data/casual_real/{half}.jsonl", ("text",))
                           for k in {key(t)} | {key(s) for s in re.split(r"(?<=[.?!])\s+", t)}} - {""}
    keys["se-test-sets"] = {key(t) for t in jsonl("data/fresh-test.jsonl", ("wrong", "right"))} | {
        key(l) for p in ("data/splice/fresh-fiction.txt", "data/splice/fresh-casual.txt") for l in Path(p).read_text(encoding="utf-8").splitlines()}
    keys["se-test-sets"].discard("")
    return keys


def dedupe(pairs, keeps, keys, test_site):
    """(pairs, unchanged rows, counts): a pair goes if its input or target matches a protected set or a test-site sentence; an untouched
    sentence the same way, or if it is any pair's input or target, or already taken."""
    hits = Counter()

    def hit(*texts):
        names = [n for n, ks in keys.items() if any(key(t) in ks for t in texts)]
        names += ["test-sites"] if any(h(key(t)) in test_site for t in texts) else []
        hits.update(names)
        return bool(names)

    pairs = [r for r in pairs if not hit(r["input"], r["target"])]
    seen = {key(t) for r in pairs for t in (r["input"], r["target"])}
    out = []
    for r in keeps:
        k = key(r["text"])
        if k not in seen and not hit(r["text"]):
            seen.add(k)
            out.append(r)
    return pairs, out, dict(hits)


def sample(keeps, want, rng):
    """`want` untouched sentences, at most PER_DOC from a post, picked at random."""
    rng.shuffle(keeps)
    per, out = Counter(), []
    for r in keeps:
        if per[r["doc"]] < PER_DOC and len(out) < want:
            per[r["doc"]] += 1
            out.append(r)
    return out


def build():
    from nitpicky_eval.grammar import annotator

    from . import gector_stage
    keys = protected()
    test_site = set((OUT / "test-site-keys.txt").read_text(encoding="utf-8").split())
    assert len(test_site) > 100_000, "run testkeys for all 8 reserved sites first"
    rows = [json.loads(l) for l in PAIRS.read_text(encoding="utf-8").splitlines()]
    picked = chosen(rows)
    sites = sorted({r["source"].split("-", 1)[1] for r in picked})
    missing = [s for s in sites if not (OUT / "unchanged" / f"{s}.jsonl").exists()]
    assert not missing, f"run unchanged for {missing}"
    keeps = [json.loads(l) for s in sites for l in (OUT / "unchanged" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
    pairs, keeps_ok, hits = dedupe(picked, keeps, keys, test_site)
    want = round(len(pairs) * WEB3H_UNCHANGED / (1 - WEB3H_UNCHANGED))
    rng = random.Random(13)
    taken = sample(keeps_ok, want, rng)
    se = [{"input": r["input"], "target": r["target"]} for r in pairs] + [{"input": r["text"], "target": r["text"]} for r in taken]
    report = {"se_more_pairs": len(rows), "chosen_pairs": len(picked), "untouched_pool": len(keeps), "protected_hits": hits,
              "pairs_kept": len(pairs), "untouched_kept_pool": len(keeps_ok), "untouched_wanted": want, "untouched_taken": len(taken),
              "se_rows": len(se), "se_unchanged_share": round(len(taken) / len(se), 4),
              "protected_keys": {n: len(k) for n, k in keys.items()} | {"test-sites": len(test_site)}}
    assert len(taken) == want, report
    # Grammarly's converter on the SE rows only; web3h's shipped tagged rows are reused as they are, then the two are shuffled together.
    gector_stage.OUT = OUT
    gector_stage.tag(se, "se-rows", annotator().nlp)
    se_tagged = (OUT / "se-rows.tagged").read_text(encoding="utf-8").splitlines()
    web3h = Path("data/job-b1b/web3h.train.tagged").read_text(encoding="utf-8").splitlines()
    human = web3h + se_tagged
    random.Random(24).shuffle(human)
    report |= {"se_tagged": len(se_tagged), "se_tagged_all_keep": sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in se_tagged),
               "human_rows": len(human)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    # folder: B1b's data folder (code, tuning sets, inputs, web3h) with G7's labels back and the new human file. PRIVATE dataset.
    shutil.rmtree(JOB, ignore_errors=True)
    shutil.copytree("data/job-b1b", JOB, ignore=shutil.ignore_patterns("labels.jsonl", "dataset-metadata.json"))
    for name in ("gector_train.py", "remote_gector.py"):
        shutil.copy(f"training/{name}", JOB / name)
    shutil.copy("data/job-llm/labels.jsonl", JOB / "labels.jsonl")  # G7's 350,000 vote labels, as G8 trained on
    (JOB / "se2.train.tagged").write_text("\n".join(human) + "\n", encoding="utf-8")
    (JOB / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky-se2-data", "id": "your-name/nitpicky-se2-data",
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(f"{JOB}: ready (se2.train.tagged {len(human)} rows)")


def selftest():
    rows = [{"by_other": True, "comment": "fixed typo"}, {"by_other": True, "comment": "added detail"},
            {"by_other": False, "comment": "grammar"}, {"by_other": True, "comment": "Capitalization, punctuation"}]
    assert chosen(rows) == [rows[0], rows[3]]
    assert plain("This is a plain sentence with enough words in it.") and not plain("Too short here.") and not plain("lower case start of a long enough sentence here.")
    keys = {"bench": {key("The cat sat on the mat today, quietly.")}}
    pairs = [{"input": "The cat sat on the mat today , quietly.", "target": "x"}, {"input": "Keep this pair here.", "target": "Keep this pair here!"}]
    keeps = [{"doc": "d", "text": "Keep this pair here!"}, {"doc": "d", "text": "A sentence from a test site."}, {"doc": "d", "text": "Fine one."},
             {"doc": "e", "text": "Fine one."}]
    p, k, hits = dedupe(pairs, keeps, keys, {h(key("A sentence from a test site."))})
    assert p == pairs[1:] and k == [keeps[2]] and hits == {"bench": 1, "test-sites": 1}, (p, k, hits)
    many = [{"doc": "a", "text": str(i)} for i in range(5)] + [{"doc": "b", "text": "b"}]
    assert len(sample(many, 10, random.Random(0))) == PER_DOC + 1
    print("selftest OK")


if __name__ == "__main__":
    {"testkeys": testkeys, "unchanged": unchanged, "build": build, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
