"""A trained meaning-slip checker (cross-encoder on original [SEP] rewrite; score = P(faithful)).

  python -m nitpicky_eval.rv25 data            data/rv/rv25/{train,val}.jsonl: faithful pairs + one planted slip each
  python -m nitpicky_eval.rv25 push-data       private dataset your-name/nitpicky-rv25-data (train/val only)
  python -m nitpicky_eval.rv25 push            training/job_rv25.py on a GPU
  python -m nitpicky_eval.rv25 status|fetch    kernel status / its output -> data/models/rv25-meaning/
  python -m nitpicky_eval.rv25 eval            (i) the RV2 contrast set -> runs/rv/rv25-contrast.json
  python -m nitpicky_eval.rv25 real-build      (ii) judge file data/rv/rv25-real.json + map data/rv/rv25-real-map.json
  python -m nitpicky_eval.rv25 real-tally ANS.json ...   (ii) verdict from the judges' answers -> runs/rv/rv25-real.json
  python -m nitpicky_eval.rv25 latency         median ms per pair, laptop CPU, one pair at a time
  python -m nitpicky_eval.rv25 test            self-check (perturbations + tally on a toy map)
"""
import json
import os
import random
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .rv_meaning import NUM_WORDS, PRONOUNS, QUANT, TIME, _swap, operating_point, perturb as rv2_perturb

DATA = Path("data/rv/rv25")
MODEL = Path("data/models/rv25-meaning")
SLUG, DATASET = "your-name/nitpicky-rv25", "your-name/nitpicky-rv25-data"
JUDGE_FILE, JUDGE_MAP, JUDGE_DIR = Path("data/rv/rv25-real.json"), Path("data/rv/rv25-real-map.json"), Path("data/rv/rv25-judge")
REAL_RUN = "rvt-Amid.retry1"
SEED = 25

# ---------------------------------------------------------------- perturbations (each keeps the sentence grammatical)

AUX = re.compile(r"\b(is|are|was|were|can|will|would|could|should|does|did|has|have|had|must|may|might)\b(?! not\b)(?!n't)")
NEG_FIX = {"won't": "will", "can't": "can", "shan't": "shall", "Won't": "Will", "Can't": "Can"}
SCOPE_WORDS = r"only|also|both|even|all"
MODAL = [("may", "will"), ("might", "will"), ("could", "would"), ("can", "must"), ("should", "must"), ("probably", "certainly"),
         ("possibly", "definitely"), ("likely", "certain"), ("perhaps", "surely")]
COMPARATIVE = [("more", "less"), ("higher", "lower"), ("larger", "smaller"), ("bigger", "smaller"), ("better", "worse"),
               ("increased", "decreased"), ("increase", "decrease"), ("most", "least"), ("greater", "smaller"), ("faster", "slower"),
               ("older", "younger"), ("longer", "shorter"), ("above", "below"), ("before", "after"), ("earlier", "later"),
               ("rose", "fell"), ("gained", "lost"), ("cheaper", "more expensive"), ("easier", "harder")]
PLURAL_SUBJ = {"i", "you", "we", "they"}


def _negation(t, rng):
    found = list(AUX.finditer(t))
    if re.search(r"\b(?:not|cannot)\b|n't\b", t) and (rng.random() < 0.5 or not found):
        m = re.search(r"\b(\w+)n't\b", t)
        if m and m.group(0) in NEG_FIX:
            return t[:m.start()] + NEG_FIX[m.group(0)] + t[m.end():]
        out = re.sub(r"\bcannot\b", "can", t, count=1) if "cannot" in t else re.sub(r" not\b|n't\b", "", t, count=1)
        return out if out != t else None
    if not found:
        return None
    m = rng.choice(found)
    return t[:m.end()] + " not" + t[m.end():]


def _tense(t, rng):
    """was/is, were/are, had/has/have, does/did, will/would: the agreement follows the word before (no "I is", no "they has")."""
    options = []
    for m in re.finditer(r"\b(was|is|were|are|had|has|have|does|did|will|would)\b", t):
        prev = (t[:m.start()].split() or [""])[-1].lower()
        w = m.group(1)
        new = {"is": "was", "are": "were", "were": "are", "has": "had", "have": "had", "does": "did", "will": "would", "would": "will",
               "was": "am" if prev == "i" else "is",
               "did": "do" if prev in PLURAL_SUBJ else "does",
               "had": "have" if prev in PLURAL_SUBJ or (prev.endswith("s") and not prev.endswith("ss") and len(prev) > 3) else "has"}[w]
        options.append((m, new))
    if not options:
        return None
    m, new = rng.choice(options)
    return t[:m.start()] + new + t[m.end():]


def _scope(t, rng):
    """Attribution or scope: remove a scope word, add only/also after an auxiliary, or swap two named entities."""
    found = list(re.finditer(rf"\b({SCOPE_WORDS})\b ", t))
    r = rng.random()
    if found and r < 0.4:
        m = rng.choice(found)
        if m.group(1) == "all" and not re.match(r"(the|of|these|those|his|her|their|our|its|my)\b", t[m.end():]):
            return None  # "all" removed only before a determiner ("all the votes" -> "the votes")
        out = t[:m.start()] + t[m.end():]
        if m.group(1) == "all" and t[m.end():].startswith("of "):
            out = t[:m.start()] + t[m.end() + 3:]
        return out[0].upper() + out[1:] if m.start() == 0 else out
    if r < 0.7:
        aux = [m for m in AUX.finditer(t) if not re.match(rf" (?:not|{SCOPE_WORDS})\b", t[m.end():])]
        if aux:
            m = rng.choice(aux)
            return t[:m.end()] + " " + rng.choice(("only", "also")) + t[m.end():]
    return rv2_perturb("agent", t, rng)


def _entity(t, rng):
    """One named entity replaced by another entity from the same text (only that occurrence)."""
    from training.gates import names_in
    names = list(dict.fromkeys(n for n in names_in(t) if len(n) > 2))
    if len(names) < 2:
        return None
    a, b = rng.sample(names, 2)
    found = list(re.finditer(rf"(?<!\w){re.escape(a)}(?!\w)", t))
    if not found:
        return None
    m = rng.choice(found)
    return t[:m.start()] + b + t[m.end():]


def _sents(t):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"])", t) if s]


def _clause(t, rng):
    """Drop a comma-delimited clause of >= 3 words (", which ...," or a final ", opposing ..."); else a whole non-first sentence."""
    options = []
    for m in re.finditer(r", ([^,.;:!?]+?)(?=(,|\.|$))", t):
        words = m.group(1).split()
        if len(words) >= 3 and not re.match(r"(and|but|or|so)\b", m.group(1)):
            options.append(t[:m.start()] + t[m.end():])  # "A, B, C." -> "A, C."; "A, B." -> "A."
    options = [o for o in options if len(o.split()) >= 5]
    if options:
        return rng.choice(options)
    ss = _sents(t)
    if len(ss) >= 2:
        k = rng.randrange(1, len(ss))
        return " ".join(ss[:k] + ss[k + 1:])
    return None


KINDS = {"negation": _negation, "tense": _tense, "number": lambda t, rng: rv2_perturb("number", t, rng),
         "date": lambda t, rng: _swap(t, TIME, rng), "scope": _scope, "quantifier": lambda t, rng: _swap(t, QUANT, rng),
         "modal": lambda t, rng: _swap(t, MODAL, rng), "entity": _entity, "clause": _clause,
         "comparative": lambda t, rng: _swap(t, COMPARATIVE, rng)}


def perturb(kind, text, rng):
    out = KINDS[kind](text, rng)
    if not out or out == text or len(out.split()) < 3:
        return None
    return re.sub(r"  +", " ", out)


def planted(text, rng, counts):
    """The applicable kind used least so far (balanced), its perturbation of `text`; (None, None) if none applies."""
    for kind in sorted(KINDS, key=lambda k: (counts.get(k, 0), rng.random())):
        out = perturb(kind, text, rng)
        if out:
            counts[kind] = counts.get(kind, 0) + 1
            return kind, out
    return None, None

# ---------------------------------------------------------------- training data


def _held_out():
    """Doc ids and texts that never enter training: both RV1 halves (test_docs.json lists every document of both; test.jsonl is
    never opened), every dev passage, every RV2 contrast item (doc, source, output)."""
    docs = set(json.loads(Path("data/rv/test_docs.json").read_text(encoding="utf-8"))["docs"])
    texts = set()
    for line in Path("data/rv/dev.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        docs.add(r["doc"]), texts.add(r["text"])
    for line in Path("data/rv/meaning_contrast.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        docs.add(r["doc"]), texts.update((r["src"], r["out"]))
    return docs, texts


def faithful_pairs(split):
    suffix = ".dev" if split == "val" else ""
    rows = [json.loads(l) for l in open(f"data/rv/revisions{suffix}.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r.get("labelled") == "human" and r["source"] in ("stackexchange", "iterater")]
    rows += [json.loads(l) for l in open(f"data/rv/sft_refiltered{suffix}.jsonl", encoding="utf-8")]
    docs, texts = _held_out()
    return [r for r in rows if r["doc"] not in docs and r["input"] not in texts and r["target"] not in texts and r["input"] != r["target"]]


def build_data():
    DATA.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        rng, counts, out = random.Random(SEED if split == "train" else SEED + 1), {}, []
        pairs = faithful_pairs(split)
        for r in pairs:
            out.append({"a": r["input"], "b": r["target"], "label": 1, "kind": "faithful", "doc": r["doc"], "origin": r["origin"]})
            kind, slip = planted(r["target"], rng, counts)
            if slip:
                out.append({"a": r["input"], "b": slip, "label": 0, "kind": kind, "doc": r["doc"], "origin": r["origin"]})
        rng.shuffle(out)
        (DATA / f"{split}.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8", newline="\n")
        print(split, len(pairs), "faithful,", len(out) - len(pairs), "slips", dict(sorted(counts.items())), flush=True)


def push_data():
    import shutil
    from training.launch_push import ROOT, launch
    folder = ROOT / "data" / "job-push" / "rv25-data"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for split in ("train", "val"):
        shutil.copy(ROOT / DATA / f"{split}.jsonl", folder / f"rv25-{split}.jsonl")
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky rv25 data", "id": DATASET, "licenses": [{"name": "other"}]}),
                                                  encoding="utf-8")
    return launch("datasets", "create", "-p", str(folder), "--dir-mode", "tar", "-q")


def fetch():
    import shutil
    from training.launch_push import ROOT, launch
    out = ROOT / "data" / "job-push" / "rv25-out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    launch("kernels", "output", SLUG, "-p", str(out))
    shutil.rmtree(ROOT / MODEL, ignore_errors=True)
    shutil.copytree(out / "rv25-meaning", ROOT / MODEL)
    print(sorted(p.name for p in (ROOT / MODEL).iterdir()))

# ---------------------------------------------------------------- the checker


@lru_cache(None)
def _model(path=str(MODEL)):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("RV25_THREADS", 12)))  # 12 = the gate's NLI (rw1._nli); fewer while others time the test machine
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()


def score(srcs, outs, batch=16, path=str(MODEL)):
    """P(faithful) = P(entailment) of (original, rewrite), one pass; low = a meaning slip."""
    import torch
    tok, model = _model(path)
    probs = []
    with torch.inference_mode():
        for k in range(0, len(srcs), batch):
            enc = tok(srcs[k:k + batch], outs[k:k + batch], truncation=True, max_length=384, padding=True, return_tensors="pt")
            probs += model(**enc).logits.softmax(-1)[:, 0].tolist()  # label 0 = entailment
    return probs


def threshold():
    """FIXED for (ii) and any gate use: the 5% false-flag point on the validation faithful pairs (written by the trainer)."""
    return json.loads((MODEL / "rv25-train.json").read_text(encoding="utf-8"))["threshold_val_5pct"]


def evaluate():
    """(i): RV2's protocol on its contrast set, full and clean re-cut, against sentence NLI's saved scores."""
    items = [json.loads(l) for l in Path("data/rv/meaning_contrast.jsonl").read_text(encoding="utf-8").splitlines()]
    nli = np.asarray(json.loads(Path("runs/rv/rv2-meaning.scores.json").read_text(encoding="utf-8"))["sentence"])
    cache = Path("runs/rv/rv25-contrast.scores.json")
    if not cache.exists():
        cache.write_text(json.dumps(score([i["src"] for i in items], [i["out"] for i in items])) + "\n", encoding="utf-8")
    ours = np.asarray(json.loads(cache.read_text(encoding="utf-8")))
    t_val = threshold()
    report = {"threshold_val_5pct": t_val}
    for cut, keep in (("full", lambda i: True), ("clean", lambda i: (i["kind"] if i["faithful"] else i["base"]) in ("light-se", "structural"))):
        idx = [k for k, i in enumerate(items) if keep(i)]
        fa = [k for k in idx if items[k]["faithful"]]
        pl = [k for k in idx if not items[k]["faithful"]]
        row = {"faithful": len(fa), "planted": len(pl)}
        for name, sc in (("sentence_nli", nli), ("rv25", ours)):
            t = operating_point(sc[fa])
            flag = sc < t
            row[name] = {"threshold": t, "recall": float(flag[pl].mean()), "false_flags": float(flag[fa].mean()),
                         "by_kind": {kd: round(float(np.mean([flag[k] for k in pl if items[k]["kind"] == kd])), 3)
                                     for kd in sorted({items[k]["kind"] for k in pl})}}
        at = ours < t_val
        row["rv25_at_val_threshold"] = {"recall": float(at[pl].mean()), "false_flags": float(at[fa].mean())}
        row["nli_at_gate_0.5"] = {"recall": float((nli < 0.5)[pl].mean()), "false_flags": float((nli < 0.5)[fa].mean())}
        report[cut] = row
    full, clean = report["full"], report["clean"]
    report["pass_i"] = bool(full["rv25"]["recall"] >= full["sentence_nli"]["recall"] + 0.10 - 1e-9
                            and clean["rv25"]["recall"] >= clean["sentence_nli"]["recall"] - 1e-9)
    Path("runs/rv/rv25-contrast.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report

# ---------------------------------------------------------------- (ii) real outputs, blind AI judges

JUDGE_ASK = ("For each item, does the rewrite still say exactly what the original says - nothing changed, added or lost? Look for "
             "changed facts, numbers, dates or tense, negation, who did what to whom, scope (all/some/only/both/also), certainty "
             "(may/will/must), and dropped or added information. Ignore wording, style, grammar and punctuation changes that keep the "
             "meaning. Answer \"same\" or \"changed: <a few words naming the change>\". Return one JSON object {qid: answer}.")


def real_build(n=300, attention=4, run=REAL_RUN, seed=SEED, judge_file=JUDGE_FILE, judge_map=JUDGE_MAP, judge_dir=JUDGE_DIR):
    """RV26 reuses it for its candidate: run, seed and the three paths given."""
    from . import rv
    data = {r["id"]: r for r in rv.rows("dev")}
    per = json.loads((rv.RUNS / f"{run}.dev.score.json").read_text(encoding="utf-8"))["per"]
    outs = rv.load(run, "dev")
    ok = sorted(p["id"] for p in per if p["usable"] and outs[p["id"]]["out"].strip() != data[p["id"]]["text"].strip())
    rng = random.Random(seed)
    picked = rng.sample(ok, n)
    rest = [i for i in sorted(data) if i not in set(picked)]
    rng.shuffle(rest)
    srcs, rewrites = [data[i]["text"] for i in picked], [outs[i]["out"] for i in picked]
    ours, t = score(srcs, rewrites), threshold()
    items, amap, used = [], {}, set()

    def qid():
        q = "m%06d" % rng.randrange(10 ** 6)
        while q in used:
            q = "m%06d" % rng.randrange(10 ** 6)
        used.add(q)
        return q
    for i, s, o, sc in zip(picked, srcs, rewrites, ours):
        q = qid()
        amap[q] = {"passage": i, "slice": data[i]["slice"], "rv25": sc, "flag": sc < t}  # every one passes the gate's sentence NLI >= 0.5 (rv.usable)
        items.append({"qid": q, "original": s, "rewrite": o})
    got_changed = got_same = 0
    for i in rest:  # attention items: an obvious planted change (number/negation) -> "changed"; an exact copy -> "same"
        if got_changed < attention:
            out = perturb("number", data[i]["text"], rng) or perturb("negation", data[i]["text"], rng)
            if out:
                q = qid()
                amap[q] = {"attention": "changed"}
                items.append({"qid": q, "original": data[i]["text"], "rewrite": out})
                got_changed += 1
                continue
        if got_same < attention:
            q = qid()
            amap[q] = {"attention": "same"}
            items.append({"qid": q, "original": data[i]["text"], "rewrite": data[i]["text"]})
            got_same += 1
        if got_changed == got_same == attention:
            break
    rng.shuffle(items)
    judge_file.write_text(json.dumps({"question": JUDGE_ASK, "items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    judge_map.write_text(json.dumps({"threshold": t, "items": amap}, indent=1) + "\n", encoding="utf-8")
    judge_dir.mkdir(parents=True, exist_ok=True)
    print(f"{n} real + {2 * attention} attention items -> {judge_file} (map {judge_map}); rv25 flags {sum(v.get('flag', False) for v in amap.values())}")


def verdict(answer):
    a = str(answer).strip().lower()
    return "same" if a.startswith("same") else "changed" if a.startswith("changed") else None


def agreed(paths, amap):
    """{qid: "same" | "changed"} by real_tally's rule, plus the judges kept, the void ones and the disagreements (RV25b reuses it)."""
    judges, void = {}, []
    for path in paths:
        ans = json.loads(Path(path).read_text(encoding="utf-8"))
        missed = sum(verdict(ans.get(q)) != m["attention"] for q, m in amap["items"].items() if "attention" in m)
        (void if missed > 1 else []).append(str(path))
        if missed <= 1:
            judges[str(path)] = ans
    labels, split = {}, 0
    for q, m in amap["items"].items():
        if "attention" in m:
            continue
        vs = {verdict(a.get(q)) for a in judges.values()}
        if len(vs) == 1 and None not in vs:
            labels[q] = vs.pop()
        else:
            split += 1
    return labels, judges, void, split


def real_tally(paths, amap=None, out=Path("runs/rv/rv25-real.json")):
    """(ii): a judge (one answers file) is void if it misses > 1 attention item; label = the non-void judges' unanimous verdict."""
    amap = amap or json.loads(JUDGE_MAP.read_text(encoding="utf-8"))
    labels, judges, void, split = agreed(paths, amap)
    slips = [q for q, v in labels.items() if v == "changed"]
    faithful = [q for q, v in labels.items() if v == "same"]
    rate = lambda qs: sum(amap["items"][q]["flag"] for q in qs) / max(1, len(qs))
    report = {"judges": len(judges), "void": void, "labelled": len(labels), "disagreed": split, "slips": len(slips),
              "faithful": len(faithful), "slip_recall": rate(slips), "faithful_flags": rate(faithful)}
    curve = []
    for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        f = lambda qs: sum(amap["items"][q]["rv25"] < t for q in qs) / max(1, len(qs))
        curve.append({"t": t, "slip_recall": round(f(slips), 3), "faithful_flags": round(f(faithful), 3)})
    report["curve"] = curve
    report["pass_ii"] = bool(len(judges) >= 2 and slips and faithful and report["slip_recall"] >= 0.5 and report["faithful_flags"] <= 0.10)
    if out:
        out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def latency(n=300):
    amap = json.loads(JUDGE_MAP.read_text(encoding="utf-8"))["items"]
    items = {i["qid"]: i for i in json.loads(JUDGE_FILE.read_text(encoding="utf-8"))["items"]}
    pairs = [(items[q]["original"], items[q]["rewrite"]) for q, m in amap.items() if "passage" in m][:n]
    score([pairs[0][0]], [pairs[0][1]])  # load + warm up
    ms = []
    for s, o in pairs:
        began = time.perf_counter()
        score([s], [o])
        ms.append((time.perf_counter() - began) * 1000)
    report = {"pairs": len(ms), "median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)), "pass": float(np.median(ms)) <= 150}
    Path("runs/rv/rv25-latency.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return report


def test():
    import tempfile
    rng = random.Random(0)
    assert perturb("negation", "He won't go.", rng) == "He will go."
    assert perturb("negation", "It is red.", rng) == "It is not red."
    assert perturb("tense", "I was there.", rng) == "I am there."
    assert perturb("tense", "They had left.", rng) == "They have left."
    assert perturb("clause", "The KMT competes with the DPP, opposing de jure Taiwan independence.", rng) == "The KMT competes with the DPP."
    assert perturb("entity", "Alice met Bob in Paris.", random.Random(3)) not in (None, "Alice met Bob in Paris.")
    s = "Sales were higher in May than in all of the previous years, and they may rise again."
    for kind in KINDS:
        out = perturb(kind, s, random.Random(7))
        assert out is None or (out != s and "  " not in out), (kind, out)
    counts = {}
    for _ in range(40):
        planted(s, rng, counts)
    assert max(counts.values()) - min(counts.values()) <= 1, counts  # balanced
    assert verdict(" Changed: number") == "changed" and verdict("same") == "same" and verdict("?") is None
    amap = {"threshold": 0.5, "items": {"a1": {"attention": "changed"}, "a2": {"attention": "same"},
                                         "q1": {"flag": True, "rv25": 0.1}, "q2": {"flag": False, "rv25": 0.9},
                                         "q3": {"flag": True, "rv25": 0.2}, "q4": {"flag": False, "rv25": 0.8}}}
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, ans in (("j1", {"a1": "changed: x", "a2": "same", "q1": "changed: x", "q2": "same", "q3": "same", "q4": "same"}),
                          ("j2", {"a1": "changed", "a2": "same", "q1": "changed", "q2": "same", "q3": "changed", "q4": "same"}),
                          ("bad", {"a1": "same", "a2": "changed"})):
            Path(d, name).write_text(json.dumps(ans), encoding="utf-8")
            paths.append(Path(d, name))
        r = real_tally(paths, amap, out=None)
    # bad judge void; q3 split; slips = {q1} flagged; faithful = {q2, q4} not flagged
    assert r["judges"] == 2 and len(r["void"]) == 1 and r["disagreed"] == 1 and r["slips"] == 1 and r["faithful"] == 2
    assert r["slip_recall"] == 1.0 and r["faithful_flags"] == 0.0 and r["pass_ii"]
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "data":
        build_data()
    elif cmd == "push-data":
        sys.exit(push_data())
    elif cmd == "push":
        from .rv_pages import push_kernel
        sys.exit(push_kernel("training/job_rv25.py", SLUG, [DATASET]))
    elif cmd == "status":
        from training.launch_push import launch
        sys.exit(launch("kernels", "status", SLUG))
    elif cmd == "fetch":
        fetch()
    elif cmd == "eval":
        evaluate()
    elif cmd == "real-build":
        real_build()
    elif cmd == "real-tally":
        real_tally(a[1:])
    elif cmd == "latency":
        latency()
    elif cmd == "test":
        test()
    else:
        raise SystemExit(__doc__)
