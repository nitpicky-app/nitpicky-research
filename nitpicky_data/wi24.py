"""Write & Improve Corpus 2024 v2 train pairs for one last tagger stage.

Cambridge's approval covers a private model only: nothing built from this corpus is published or shipped; uploaded copies are private.
The corpus text is never printed (its terms: avoid leaking it to LLMs); only counts are.

uv run --no-sync python -m nitpicky_data.wi24 extract   # the final-versions train + dev sentence files -> data/wi2024/ (gitignored)
uv run --no-sync python -m nitpicky_data.wi24 build     # dedupe -> data/wi2024/train.jsonl, overlap.json; folder data/job-wi24
uv run --no-sync python -m nitpicky_data.wi24 selftest

Dedupe (letters-and-digits key, everyday.key): a train sentence goes if its text or correction matches any protected sentence; a whole
essay goes if one of its sentences with a key of MIN_ESSAY_KEY+ characters matches (short stock lines like "Dear Sir," drop alone).
The W&I 2024 test split is never extracted; its dev split is only an informational report (never tuned on).
"""
import json
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from nitpicky_eval.everyday import key

ZIP = Path("DATASETS/write-and-improve-corpus-2024-v2.zip")
OUT = Path("data/wi2024")
STEM = "user-prompt-final-versions/en-writeandimprove2024-final-versions"
JOB = Path("data/job-wi24")
MIN_ESSAY_KEY = 25  # about five words


def extract():
    names = [f"{STEM}-{split}-sentences.{ext}" for split in ("train", "dev") for ext in ("orig", "corr", "ids", "m2")]
    assert not any("-test-" in n for n in names)
    with zipfile.ZipFile(ZIP) as z:
        for n in names:
            z.extract(n, OUT)
    print(f"extracted {len(names)} files to {OUT}")


def split(name):
    read = lambda ext: (OUT / f"{STEM}-{name}-sentences.{ext}").read_text(encoding="utf-8").split("\n")[:-1]
    orig, corr, ids = read("orig"), read("corr"), read("ids")
    assert len(orig) == len(corr) == len(ids)
    return list(zip(orig, corr, ids))


def m2_sources(path):
    return [b.split("\n")[0][2:] for b in Path(path).read_text(encoding="utf-8").strip().split("\n\n")]


def jsonl(path, fields=("text", "fixed")):
    """Texts of a jsonl file's fields; never printed (data/kinds/test.jsonl is read only for its keys)."""
    return [r[f] for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() for r in [json.loads(l)] for f in fields if f in r]


def lines(path):
    return Path(path).read_text(encoding="utf-8").splitlines()


def protected():
    """{set name: {key}} for every set the training pairs must not touch."""
    wl = "data/wi_locness/wi+locness"
    gmeg = [str(p) for p in Path("data/gmeg-full/data").glob("*/*/*") if p.name in ("source", "ref0", "ref1", "ref2", "ref3")]
    texts = {
        "bea19-dev": m2_sources(f"{wl}/m2/ABCN.dev.gold.bea19.m2") + [l for p in Path(f"{wl}/json").glob("*.dev.json")
                                                                       for e in lines(p) for l in json.loads(e)["text"].split("\n")],
        "bea19-test": lines(f"{wl}/test/ABCN.test.bea19.orig"),
        "wi19-train": m2_sources(f"{wl}/m2/ABC.train.gold.bea19.m2"),
        "conll14": m2_sources("data/conll14/conll14st-test-data/noalt/official-2014.combined.m2"),
        "cweb": [l for p in Path("data/heldout/cweb/data/raw").glob("*") for l in lines(p)] + jsonl("data/cweb-train.jsonl", ("input", "target")),
        "gmeg": [l for p in gmeg for l in lines(p)] + [s for p in Path("data/heldout/gmeg").glob("*.m2") for s in m2_sources(p)],
        "everyday": jsonl("data/everyday/dev.jsonl"),
        "kinds-dev": jsonl("data/kinds/dev.jsonl"),
        "kinds-test": jsonl("data/kinds/test.jsonl"),  # keys only, never printed or written
        "style": lines("eval_sets/voice_nochange.raw.txt") + lines("data/style_sources/casual_nochange.raw.txt"),
    }
    keys = {name: {key(t) for t in ts} - {""} for name, ts in texts.items()}
    keys["everyday"] |= set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["keys"])  # dev + test, keys only
    return keys


def dedupe(rows, keys):
    """(kept rows, report). rows: [(orig, corr, essay)]."""
    hit = lambda o, c: [n for n, ks in keys.items() if key(o) in ks or key(c) in ks]
    sent = Counter()
    essays = defaultdict(set)  # essay -> sets that make it go
    gone = set()
    for i, (o, c, e) in enumerate(rows):
        names = hit(o, c)
        for n in names:
            sent[n] += 1
        if names:
            gone.add(i)
            if max(len(key(o)), len(key(c))) >= MIN_ESSAY_KEY:
                essays[e].update(names)
    kept = [r for i, r in enumerate(rows) if i not in gone and r[2] not in essays]
    by_set = Counter(n for names in essays.values() for n in names)
    report = {"train_sentences": len(rows), "train_essays": len({r[2] for r in rows}),
              "sentences_matching": dict(sent), "essays_dropped": len(essays), "essays_dropped_by_set": dict(by_set),
              "sentences_dropped": len(rows) - len(kept), "kept_sentences": len(kept), "kept_essays": len({r[2] for r in kept}),
              "kept_unchanged": sum(o == c for o, c, _ in kept), "min_essay_key": MIN_ESSAY_KEY}
    return kept, report


def build():
    keys = protected()
    rows = split("train")
    kept, report = dedupe(rows, keys)
    dev = split("dev")
    report["dev_sentences_matching"] = dict(Counter(n for o, c, _ in dev for n, ks in keys.items() if key(o) in ks or key(c) in ks))
    report["dev_sentences"] = len(dev)
    report["protected_keys"] = {n: len(ks) for n, ks in keys.items()}
    assert not any(key(o) in ks or key(c) in ks for o, c, _ in kept for ks in keys.values())
    random.Random(13).shuffle(kept)
    (OUT / "train.jsonl").write_text("".join(json.dumps({"input": o, "target": c, "essay": e}, ensure_ascii=False) + "\n"
                                             for o, c, e in kept), encoding="utf-8")
    (OUT / "overlap.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    # folder: B1b's data folder (code, tuning sets, inputs) with these pairs as labels.jsonl. PRIVATE dataset.
    shutil.rmtree(JOB, ignore_errors=True)
    shutil.copytree("data/job-b1b", JOB, ignore=shutil.ignore_patterns("labels.jsonl", "dataset-metadata.json"))
    for name in ("gector_train.py", "remote_gector.py"):  # the current training code
        shutil.copy(f"training/{name}", JOB / name)
    shutil.copy(OUT / "train.jsonl", JOB / "labels.jsonl")
    (JOB / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky-wi24-data", "id": "your-name/nitpicky-wi24-data",
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(f"{JOB}: ready (labels.jsonl {len(kept)} rows)")


def selftest():
    keys = {"bench": {key("The cat sat on the mat today, quietly.")}, "short": {key("Dear Sir,")}}
    rows = [("The cat sat on the mat today , quietly .", "x", "e1"), ("Other line.", "Other line.", "e1"),
            ("Dear Sir,", "Dear Sir,", "e2"), ("Keep me.", "Keep me!", "e2"), ("Fine.", "Fine.", "e3")]
    kept, rep = dedupe(rows, keys)
    assert kept == [("Keep me.", "Keep me!", "e2"), ("Fine.", "Fine.", "e3")], kept
    assert rep["essays_dropped"] == 1 and rep["sentences_matching"] == {"bench": 1, "short": 1}, rep
    print("selftest OK")


if __name__ == "__main__":
    {"extract": extract, "build": build, "selftest": selftest}[sys.argv[1]]()
