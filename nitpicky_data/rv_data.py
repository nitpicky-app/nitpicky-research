"""The rewriter v2 training data (data worker). Filters and tags in nitpicky_data/rv_filters.py.

uv run --no-sync python -m nitpicky_data.rv_data pick        -> data/rv/work/{degrade,student,checks}-inputs.jsonl, contexts.json
  (then training/launch_rv.py runs training/remote_rv.py: Gemma 4 12B degrades, the RW2b student samples, NLI + style on everything)
uv run --no-sync python -m nitpicky_data.rv_data refilter    -> data/rv/sft_refiltered.jsonl (RV8)
uv run --no-sync python -m nitpicky_data.rv_data recon       -> data/rv/reconstruction.jsonl (RV9) + spot-check file
uv run --no-sync python -m nitpicky_data.rv_data revisions   -> data/rv/revisions.jsonl (RV10)
uv run --no-sync python -m nitpicky_data.rv_data prefs       -> data/rv/prefs.jsonl (RV11)

Every output row: {input, target, source, doc, license, change, change_bucket, register, [context], ...}, the RW2 rows' format
(training/remote_llm.py builds the prompt from input and context). Nothing from the RV1 test set (data/rv/test_docs.json: docs, and
the dev/test texts), the old 200-passage test or open_set.test_sentences() is ever written.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .rv_filters import SENTENCE_BREAK, bucket, change_share, context_of, register_drift, tidy_context

RV = Path("data/rv")
WORK = RV / "work"
LLM = Path("data/job-llm")
SMAUG_FILES = {"rw2": LLM / "rw2.train.jsonl", "rw3": LLM / "rw3.train.jsonl", "rw2-dev": LLM / "rw2.dev.jsonl"}
USED = ["data/job-llm/rw2/inputs.jsonl", "data/job-llm/rw3/inputs.jsonl", "data/train/reword.source.jsonl",
        "eval_sets/rewrite_test.jsonl"]
LICENSE = {"wikinews": "CC BY 2.5/4.0 (Wikinews, attribute)", "gutenberg": "public domain (US; Project Gutenberg)",
           "tatoeba": "CC BY 2.0 FR (Tatoeba, credit author)", "stackexchange": "CC BY-SA 2.5-4.0 (Stack Exchange 2024-03-31 dump, attribute)",
           "iterater": "Apache-2.0 dataset; Wikipedia/Wikinews text CC BY-SA", "casimir": "MIT dataset tag; OpenReview article text: authors' terms (unverified)",
           "scholawrite": "Apache-2.0 tag + gated Terms of Use (no redistribution, purpose-limited)",
           "lamp": "BSD-3-Clause repo; rejected side is Claude/GPT-class output"}
SMAUG_LICENSE = "Smaug-Humanizer outputs (Apache-2.0 model) on {}"
WANT_DEGRADE = {"wikinews": 3000, "gutenberg": 2600, "tatoeba": 1200, "stackexchange": 2200}
WANT_STUDENT = {"wikinews": 1100, "gutenberg": 900, "tatoeba": 400, "stackexchange": 600}
# Run-ons need two sentences to join; the wordy and run-on kinds are the ones closest to real human edits (the report's fallback).
KINDS_MULTI = (["wordy"] * 35 + ["runon"] * 30 + ["hedged"] * 15 + ["nominal"] * 20)
KINDS_SINGLE = (["wordy"] * 50 + ["hedged"] * 20 + ["nominal"] * 30)


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def key(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


class Excluded:
    """The RV1 test set (both halves: docs and texts), the old 200-passage test and the grammar benchmarks' sentences. Compared only."""

    def __init__(self):
        from .open_set import test_sentences
        test = json.loads((RV / "test_docs.json").read_text(encoding="utf-8"))
        self.docs = set(test["docs"]) | {r["doc"] for r in read("eval_sets/rewrite_test.jsonl")}
        texts = [r["text"] for h in ("dev", "test") for r in read(RV / f"{h}.jsonl")]
        texts += [r.get("human_revision", "") for h in ("dev", "test") for r in read(RV / f"{h}.jsonl")]
        texts += [r["text"] for r in read("eval_sets/rewrite_test.jsonl")]
        self.keys = {key(t) for t in texts if t} | {key(s) for t in texts for s in SENTENCE_BREAK.split(t) if len(s.split()) >= 6}
        self.keys |= test_sentences()
        self.keys.discard("")

    def __call__(self, doc, *texts):
        if doc in self.docs:
            return True
        texts = [part.strip() for t in texts if t for part in t.split("[*]")]  # a context's two sides are separate texts
        return any(key(t) in self.keys or any(key(s) in self.keys for s in SENTENCE_BREAK.split(t) if len(s.split()) >= 6)
                   for t in texts if t)


# ---------------------------------------------------------------- pick (inputs for the GPU)

DEGRADE_ASK = {
    "wordy": "Rewrite the text below so it is wordier and less direct, like a rushed first draft: use roundabout phrasing, filler "
             "and needless repetition instead of the plain words.",
    "runon": "Rewrite the text below as one or two long run-on sentences that are harder to follow: join its sentences with "
             "\"and\", \"so\", \"which\" and commas instead of full stops.",
    # hedged and nominal softened after the first 800 outputs: "Closeness was maintained by her" is no human's draft
    "hedged": "Rewrite the text below so it sounds a little less sure of itself, as a hesitant writer's draft might: add two or three "
              "needless softeners (such as \"somewhat\", \"rather\", \"it seems\", \"in some ways\", \"to some extent\") and leave "
              "the rest as it is.",
    "nominal": "Rewrite the text below so it reads a little heavier and more roundabout, as some writers' drafts do: turn one or two "
               "verbs into noun phrases (\"decided\" -> \"made a decision\") and put one clause in the passive. Leave the rest as it is.",
}
KEEP = ("Keep every fact, name, number, date, quote and negation exactly. Do not add information, opinions or examples, and do not "
        "leave anything out. Keep the same point of view (I, we, you, he, they) and do not add contractions or slang. Make it no more "
        "than a third longer. Reply with only the rewritten text.\n\nText:\n{}")


def degrade_prompt(kind, text):
    return DEGRADE_ASK[kind] + " " + KEEP.format(text)


def doc_units(docs):
    """(doc, passage, context) for every clean passage of the documents, with L7-style neighbour context from the same document."""
    from .rewrite_set import chunks, clean_passage
    for doc, paras in docs:
        units = []
        for para in paras:
            units += chunks(para) or [para]
        for k, unit in enumerate(units):
            if clean_passage(unit):
                yield doc, unit, context_of(units, k)


def se_targets():
    """The fixed side of the cleared Stack Exchange copyedits (19 training sites), one clean sentence each."""
    from .gutenberg import normalize
    from .rv_set import plain_sentence
    for r in read("data/stack-edits.jsonl"):
        text = " ".join(normalize(r["target"]).split())
        if len(text.split()) >= 15 and plain_sentence(text):
            yield r["doc"], text, ""


def build_pools(rng, cap=4, skip=frozenset(), sources=("wikinews", "gutenberg", "tatoeba", "stackexchange")):
    """Clean, unused, train-split passages per source (shuffled, at most `cap` a document), and the Smaug inputs' contexts."""
    from .rewrite_set import MIN_SENTENCE_WORDS, split_of
    import hashlib
    import itertools

    from .gutenberg import usable
    from .rv_set import extra_gutenberg
    from .sources import gutenberg, tatoeba, wikinews
    excluded = Excluded()
    used_texts = {r["text"] for p in USED for r in read(p)} | set(skip)
    smaug_inputs = {r["input"] for f in SMAUG_FILES.values() for r in read(f)}
    pools, contexts = {}, {}
    tatoeba_rows = ((f"tatoeba-{hashlib.md5(t.encode()).hexdigest()[:12]}", t, "", a) for a, t in tatoeba()
                    if len(t.split()) >= MIN_SENTENCE_WORDS and usable(t))
    readers = {"wikinews": lambda: doc_units(wikinews()), "gutenberg": lambda: doc_units(itertools.chain(gutenberg(), extra_gutenberg())),
               "tatoeba": lambda: tatoeba_rows, "stackexchange": se_targets}
    for name in sources:
        pool, seen = [], set()
        for doc, text, ctx, *author in readers[name]():
            if text in smaug_inputs and ctx:
                contexts[text] = ctx
            if (text in seen or text in used_texts or split_of(doc) != "train" or excluded(doc, text, ctx) or "anchor=" in text):
                continue
            seen.add(text)
            pool.append({"source": name, "doc": doc, "text": text, "context": ctx, **({"author": author[0]} if author else {})})
        rng.shuffle(pool)
        per_doc, kept = Counter(), []
        for r in pool:
            if per_doc[r["doc"]] < cap:
                per_doc[r["doc"]] += 1
                kept.append(r)
        pools[name] = kept
        print(name, len(pool), "clean unused passages,", len(kept), "after the per-document cap", flush=True)
    return pools, contexts


WORK2 = RV / "work2"
WANT_ROUND2 = {"wikinews": 2600, "gutenberg": 1200, "stackexchange": 1400}
DEGRADE_ASK_2 = {
    "wordy": "Rewrite the text below so it is a little wordier and less direct, as a rushed first draft might be: swap a few plain "
             "words for roundabout phrases and add a little filler. Make it no more than a fifth longer.",
    "runon": DEGRADE_ASK["runon"],
}
KEEP_2 = KEEP.replace("Do not add information", "Do not change anything inside quotation marks. Do not add information").replace(
    " Make it no more than a third longer.", "")


def pick2():
    """RV9 round 2 (after reading round 1): only the wordy and run-on kinds, which read as real drafts; the wordy ask capped at a
    fifth longer (round 1's commonest drop was the product's length gate) and quotes left alone (its next commonest). New passages
    only (none of round 1's degrade or student inputs); Tatoeba left out (single sentences, too short for either kind)."""
    rng = random.Random(1201)
    skip = {r["text"] for r in read(WORK / "degrade-inputs.jsonl") + read(WORK / "student-inputs.jsonl")}
    pools, _ = build_pools(rng, cap=8, skip=skip, sources=tuple(WANT_ROUND2))
    rows = []
    for name, pool in pools.items():
        rows += pool[:WANT_ROUND2[name]]
    for k, r in enumerate(rows):
        multi = len(SENTENCE_BREAK.split(r["text"])) > 1
        r.update(i=k, kind="runon" if multi and rng.random() < 0.45 else "wordy", round=2)
        r["prompt"] = DEGRADE_ASK_2[r["kind"]] + " " + KEEP_2.format(r["text"])
    write(WORK2 / "degrade-inputs.jsonl", rows)
    print("round 2:", len(rows), Counter((r["source"], r["kind"]) for r in rows), flush=True)
    print(rows[0]["prompt"][:600])


def pick():
    from .rewrite_set import MIN_SENTENCE_WORDS, split_of
    import hashlib
    import itertools

    from .gutenberg import usable
    from .rv_set import extra_gutenberg
    from .sources import gutenberg, tatoeba, wikinews
    rng = random.Random(1130)
    excluded = Excluded()
    used_texts = {r["text"] for p in USED for r in read(p)}
    smaug_inputs = {r["input"] for f in SMAUG_FILES.values() for r in read(f)}
    pools, contexts = {}, {}
    # Tatoeba: rewrite_set's document name (a hash of the sentence; the author is kept in "author" for credit)
    tatoeba_rows = ((f"tatoeba-{hashlib.md5(t.encode()).hexdigest()[:12]}", t, "", a) for a, t in tatoeba()
                    if len(t.split()) >= MIN_SENTENCE_WORDS and usable(t))
    for name, rows in (("wikinews", doc_units(wikinews())), ("gutenberg", doc_units(itertools.chain(gutenberg(), extra_gutenberg()))),
                       ("tatoeba", tatoeba_rows),
                       ("stackexchange", se_targets())):
        pool, seen = [], set()
        for doc, text, ctx, *author in rows:
            if text in smaug_inputs and ctx:
                contexts[text] = ctx  # RV8: the Smaug pairs' neighbour sentences, from the same scan
            if (text in seen or text in used_texts or split_of(doc) != "train" or excluded(doc, text, ctx)
                    or "anchor=" in text):
                continue
            seen.add(text)
            pool.append({"source": name, "doc": doc, "text": text, "context": ctx, **({"author": author[0]} if author else {})})
        rng.shuffle(pool)
        per_doc, kept = Counter(), []
        for r in pool:  # at most 4 passages a document, so a few long articles or books don't dominate
            if per_doc[r["doc"]] < 4:
                per_doc[r["doc"]] += 1
                kept.append(r)
        pools[name] = kept
        print(name, len(pool), "clean unused passages,", len(kept), "after the per-document cap", flush=True)
    degrade, student = [], []
    for name, pool in pools.items():
        a, b = WANT_DEGRADE[name], WANT_STUDENT[name]
        if len(pool) < a + b:
            print(f"{name}: only {len(pool)} for {a + b}; scaled down", flush=True)
            a = len(pool) * a // (a + b)
            b = len(pool) - a
        degrade += pool[:a]
        student += pool[a:a + b]
    for k, r in enumerate(degrade):
        multi = len(SENTENCE_BREAK.split(r["text"])) > 1
        r.update(i=k, kind=rng.choice(KINDS_MULTI if multi else KINDS_SINGLE))
        r["prompt"] = degrade_prompt(r["kind"], r["text"])
    for k, r in enumerate(student):
        r["i"] = k
    write(WORK / "degrade-inputs.jsonl", degrade)
    write(WORK / "student-inputs.jsonl", student)
    (WORK / "contexts.json").write_text(json.dumps(contexts, ensure_ascii=False), encoding="utf-8")
    print("degrade", len(degrade), Counter((r["source"], r["kind"]) for r in degrade), flush=True)
    print("student", len(student), Counter(r["source"] for r in student), flush=True)
    print("contexts for", len(contexts), "of", len(smaug_inputs), "Smaug inputs", flush=True)
    checks_inputs()


LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
PDF_JUNK = re.compile(r"\[Equation\]|\[Table\]|\[Figure\]|\b[A-Z] [A-Z]{2,}|\s[,.;:]\S|[=^_{}\\\\]|\b(?:et al|Fig|Eq|Tab|Sec)\.|\(\s*\d|\d\)|\[\d")


def iterater_candidates(rng):
    """IteraTeR, Wikipedia/Wikinews part only (arXiv stays out, DATA_LICENSES.md): every human-labelled clarity/fluency/style pair,
    plus classifier-labelled (FULL) clarity pairs at confidence >= 0.95 and fluency pairs that change >= 15% of the words."""
    from nitpicky_eval.baselines import detok

    from .gutenberg import normalize
    from .rv_set import plain_sentence
    out, seen = [], set()
    for level, labelled in (("human_sent_level", "human"), ("full_sent_level", "classifier")):
        rows = []
        for split in ("train", "dev", "test"):
            for line in open(f"data/iterater/IteraTeR/{level}/{split}.json", encoding="utf-8"):
                r = json.loads(line)
                if "." in str(r["doc_id"]) or float(r.get("confidence", 1)) < 0.95:
                    continue
                if r["labels"] not in (("clarity", "fluency", "style") if labelled == "human" else ("clarity", "fluency")):
                    continue
                a, b = (" ".join(detok(normalize(r[k])).split()) for k in ("before_sent", "after_sent"))
                if a == b or (a, b) in seen or not (plain_sentence(a) and plain_sentence(b)) or "Category:" in a:
                    continue
                c = change_share(a, b)
                if labelled == "classifier" and (c < 0.1 or c > 0.6 or (r["labels"] == "fluency" and c < 0.15)):
                    continue
                seen.add((a, b))
                rows.append({"source": "iterater", "doc": f"iterater-{r['doc_id']}", "input": a, "target": b, "intent": r["labels"],
                             "labelled": labelled})
        if labelled == "classifier":
            rng.shuffle(rows)
            rows = [r for r in rows if r["intent"] == "clarity"][:4500] + [r for r in rows if r["intent"] == "fluency"][:1500]
        out += rows
    return out


def casimir_candidates(path="data/casimir/article_pairs_dev.part.jsonl"):
    """CASIMIR (the first 120 MB of its dev split): sentence pairs whose only intentions are Language (+ grammar/typo), the
    revision no longer than the original (concision), clean of PDF-extraction debris."""
    out, seen = [], set()
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # the cut-off last line
            continue
        a, b = (" ".join((r.get(k) or "").translate(LIGATURES).split()) for k in ("text-sentence-1", "text-sentence-2"))
        intents = {e.get("intention") for e in (r.get("edits-combination") or {}).values()}
        if (not a or a == b or "Language" not in intents or not intents <= {"Language", "Improve-grammar-Typo"} or (a, b) in seen
                or len(b.split()) > len(a.split()) or not 12 <= len(a.split()) <= 70 or not (a + b).isascii()
                or PDF_JUNK.search(a + " " + b) or not a[:1].isupper() or a[-1] not in ".?!" or b[-1] not in ".?!"):
            continue
        seen.add((a, b))
        out.append({"source": "casimir", "doc": f"casimir-{r['id_version_1']}", "input": a, "target": b, "intent": "language",
                    "labelled": "automatic"})
    return out


def se_revision_candidates(rng, n=2500):
    """Stack Exchange copyedits (19 cleared training sites) that rephrase rather than fix a typo: >= 15% of the words changed."""
    from .gutenberg import normalize
    from .rv_set import plain_sentence
    out = []
    for r in read("data/stack-edits.jsonl"):
        a, b = (" ".join(normalize(r[k]).split()) for k in ("input", "target"))
        if a != b and plain_sentence(a) and plain_sentence(b) and len(a.split()) >= 10 and 0.15 <= change_share(a, b) <= 0.6:
            out.append({"source": "stackexchange", "doc": r["doc"], "input": a, "target": b, "intent": "copyedit", "labelled": "human"})
    rng.shuffle(out)
    return out[:n]


def revision_candidates():
    rng = random.Random(1131)
    excluded = Excluded()
    rows = iterater_candidates(rng) + casimir_candidates() + se_revision_candidates(rng)
    kept = [r for r in rows if not excluded(r["doc"], r["input"], r["target"])]
    print("revision candidates", len(rows), "->", len(kept), "after the test exclusion", Counter((r["source"], r["labelled"]) for r in kept))
    write(WORK / "revision-candidates.jsonl", kept)
    checks_inputs()


def checks_inputs():
    """The pairs whose meaning and style the GPU scores straight away: the Smaug pairs (RV8) and the human revisions (RV10)."""
    rows = []
    for name, path in SMAUG_FILES.items():
        rows += [{"set": name, "k": k, "src": r["input"], "out": r["target"]} for k, r in enumerate(read(path))]
    revs = WORK / "revision-candidates.jsonl"
    if revs.exists():
        rows += [{"set": "rev", "k": k, "src": r["input"], "out": r["target"]} for k, r in enumerate(read(revs))]
    write(WORK / "checks-inputs.jsonl", rows)
    print("checks", len(rows), Counter(r["set"] for r in rows), flush=True)


# ---------------------------------------------------------------- the filters, after the GPU's checks come back

OUT = WORK / "out"
MEANING_MIN = 0.75  # the report's bidirectional entailment bar for training data (Impossible Distillation); RW1 scores usable at 0.5
MEANING_RELAXED = 0.65  # RV8's fallback if fewer than 1,500 Smaug pairs survive
REGISTER = {"wikinews": "news", "gutenberg": "literary", "tatoeba": "casual", "stackexchange": "casual", "iterater": "formal",
            "casimir": "formal"}
STYLE_CALIBRATION = WORK / "style_threshold.json"
GRAMMAR_SLICE = 450  # pairs per prefs call (~2.5 min on the test machine CPU)


def checks_by_id(path):
    return {r["id"]: r for r in read(path)}


def gate(src, out):
    """What the product's own checks say about out as a rewrite of src (rewrite.passes + no template tags): '' = passes."""
    from rapidfuzz.distance import Levenshtein

    from nitpicky_eval.rewrite import AI_PATTERNS, NEARLY_UNCHANGED, added_style_tells
    from nitpicky_eval.rw1 import TEMPLATE_TAG
    from nitpicky_eval.voice import added_tells
    from training.gates import negation_changed, problems
    if not out or TEMPLATE_TAG.search(out):
        return "template"
    if Levenshtein.distance(src.split(), out.split()) / max(len(src.split()), 1) < NEARLY_UNCHANGED:
        return "unchanged"
    if problems(src, out):
        return "facts:" + ",".join(problems(src, out))
    if negation_changed(src, out):
        return "negation"
    if added_tells(src, out) or added_style_tells(src, out) or len(AI_PATTERNS.findall(out)) > len(AI_PATTERNS.findall(src)):
        return "ai_tell"
    return ""


def style_threshold():
    """The calibrated StyleDistance bar: the 5th percentile over faithful human revisions (human-labelled IteraTeR and Stack Exchange
    copyedits whose aligned meaning >= MEANING_MIN), i.e. the bar 95% of real human light edits clear (RV3's "<= 5% flags on human
    light edits"), never below RW1's 0.8. PROVISIONAL until RV3's same-author calibration lands."""
    if STYLE_CALIBRATION.exists():
        return json.loads(STYLE_CALIBRATION.read_text())["threshold"]
    cands = read(WORK / "revision-candidates.jsonl")
    got = checks_by_id(OUT / "checks.outputs.jsonl")
    scores = sorted(got[f"rev:{k}"]["style"] for k, r in enumerate(cands)
                    if r["labelled"] == "human" and f"rev:{k}" in got and got[f"rev:{k}"]["meaning_aligned"] >= MEANING_MIN)
    p5 = scores[len(scores) // 20]
    by_bucket = {}
    for k, r in enumerate(cands):
        if r["labelled"] == "human" and f"rev:{k}" in got and got[f"rev:{k}"]["meaning_aligned"] >= MEANING_MIN:
            by_bucket.setdefault(bucket(change_share(r["input"], r["target"])), []).append(got[f"rev:{k}"]["style"])
    report = {"threshold": round(max(0.8, p5), 4), "p5_human_revisions": round(p5, 4), "n": len(scores),
              "p5_by_bucket": {b: round(sorted(v)[len(v) // 20], 4) for b, v in by_bucket.items()},
              "n_by_bucket": {b: len(v) for b, v in by_bucket.items()}}
    STYLE_CALIBRATION.write_text(json.dumps(report, indent=1))
    print("style threshold", report, flush=True)
    return report["threshold"]


def sft_row(src, out, source, doc, license, origin, check, context="", **extra):
    c = change_share(src, out)
    row = {"input": src, "target": out, "source": source, "doc": doc, "license": license, "origin": origin, "change": round(c, 4),
           "change_bucket": bucket(c), "register": REGISTER.get(source, "other"), "meaning": round(check["meaning_aligned"], 4),
           "style": round(check["style"], 4), **extra}
    context = tidy_context(context)
    if context:
        row["context"] = context
    return row


def split_dev(rows, n_dev, seed):
    """A dev share by document (never a document in both), for the trainer's dev loss."""
    docs = sorted({r["doc"] for r in rows})
    random.Random(seed).shuffle(docs)
    dev_docs, n = set(), 0
    for d in docs:
        if n >= n_dev:
            break
        dev_docs.add(d)
        n += sum(r["doc"] == d for r in rows)
    return [r for r in rows if r["doc"] not in dev_docs], [r for r in rows if r["doc"] in dev_docs]


def tally(rows, fields=("source", "change_bucket")):
    return {f: dict(Counter(r[f] for r in rows).most_common()) for f in fields}


def refilter():
    """RV8: the RW2 + RW3 Smaug pairs again, under the aligned meaning bar, the register proxy, the calibrated style bar and the
    product gate. Train = rw2 + rw3 train pairs; dev = the rw2 dev pairs (the same 261 RW2b/RW3 picked checkpoints on)."""
    excluded = Excluded()
    got = checks_by_id(OUT / "checks.outputs.jsonl")
    contexts = json.loads((WORK / "contexts.json").read_text(encoding="utf-8"))
    thr = style_threshold()
    kept = {MEANING_MIN: [], MEANING_RELAXED: []}
    why = Counter()
    seen = set()
    for name, path in SMAUG_FILES.items():
        for k, r in enumerate(read(path)):
            src, out = r["input"], r["target"]
            if (src, out) in seen:
                why["duplicate"] += 1
                continue
            seen.add((src, out))
            c = got[f"{name}:{k}"]
            fails = []
            if excluded(r["doc"], src, out, contexts.get(src, "")):
                fails.append("test_overlap")
            if g := gate(src, out):
                fails.append("gate:" + g.split(":")[0])
            if register_drift(src, out):
                fails.append("register:" + "+".join(register_drift(src, out)))
            if c["style"] < thr:
                fails.append("style")
            for bar in kept:
                if not fails and c["meaning_aligned"] >= bar:
                    kept[bar].append(sft_row(src, out, r["source"], r["doc"], SMAUG_LICENSE.format(LICENSE[r["source"]]), f"smaug-{name}", c,
                                             contexts.get(src, ""), split="dev" if name == "rw2-dev" else "train"))
            why["kept" if not fails and c["meaning_aligned"] >= MEANING_MIN else
                "meaning<0.75" if not fails else fails[0] if len(fails) == 1 else "several"] += 1
            for f in fails:
                why["any:" + f.split("+")[0]] += 1
            if c["meaning_aligned"] < MEANING_MIN:
                why["any:meaning<0.75"] += 1
    bar = MEANING_MIN if sum(r["split"] == "train" for r in kept[MEANING_MIN]) >= 1500 else MEANING_RELAXED
    rows = kept[bar]
    train, dev = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "dev"]
    write(RV / "sft_refiltered.jsonl", train)
    write(RV / "sft_refiltered.dev.jsonl", dev)
    total = len(seen)
    report = {"pairs_in": total, "meaning_bar": bar, "style_bar": thr, "kept_train": len(train), "kept_dev": len(dev),
              "kept_share": round(len(rows) / total, 4), "kept_at_0.65": len(kept[MEANING_RELAXED]), "reasons": dict(why.most_common()),
              "with_context": sum("context" in r for r in rows), **tally(train)}
    (WORK / "rv8_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def recon():
    """RV9: degraded -> original pairs. Kept when the degradation kept every name, number, quote and negation (both directions),
    entails both ways (aligned >= 0.75), shifts no register and stays inside the product's gate as a rewrite pair."""
    from training.gates import problems
    excluded = Excluded()
    thr = style_threshold()
    inputs, outs, got = {}, {}, {}
    for n, folder in ((1, WORK), (2, WORK2)):  # round 2 (pick2) when its outputs are back
        if not (folder / "out/degrade.checks.jsonl").exists():
            continue
        inputs.update({(n, r["i"]): r for r in read(folder / "degrade-inputs.jsonl")})
        outs.update({(n, r["i"]): r for r in read(folder / "out/degrade.outputs.jsonl")})
        got.update({(n, int(k)): v for k, v in checks_by_id(folder / "out/degrade.checks.jsonl").items()})
    rows, why = [], Counter()
    for i, o in outs.items():
        r, d = inputs[i], o["out"]
        h = r["text"]
        c = got.get(i)
        fails = []
        if r["kind"] == "hedged":  # dropped after the spot check: its softeners read as parody
            fails.append("kind_hedged")
        if r["kind"] == "nominal" and "decision" in d.lower() and "decision" not in h.lower():  # the prompt example's tic
            fails.append("nominal_decision_tic")
        if excluded(r["doc"], h, r.get("context", "")):
            fails.append("test_overlap")
        g = ""
        if not d or c is None:
            fails.append("empty")
        else:
            if "\n" in o.get("raw", "").strip() and len(o["raw"].split("\n\n")) > 1:
                fails.append("layout")
            g = gate(d, h)  # as a training pair: input d, target h
            if g and g != "unchanged":  # under 10% changed: kept, flagged below_floor (as RV10's revisions)
                fails.append("gate:" + g.split(":")[0] + (":" + g.split(":")[1] if g.startswith("facts") else ""))
            if [p for p in problems(h, d) if p not in ("length",)]:  # the degradation dropped a name or changed a quote of h
                fails.append("facts_reverse")
            if register_drift(h, d):
                fails.append("register")
            if c["meaning_aligned"] < MEANING_MIN:
                fails.append("meaning")
            if c["style"] < thr:
                fails.append("style")
        why["kept" if not fails else fails[0] if len(fails) == 1 else "several"] += 1
        for f in fails:
            why["any:" + f] += 1
        why[f"round{i[0]}:{r['kind']}:{'kept' if not fails else 'dropped'}"] += 1
        if not fails:
            rows.append(sft_row(d, h, r["source"], r["doc"], LICENSE[r["source"]] + "; degraded side by Gemma 4 12B-it (Apache-2.0)",
                                "reconstruction", c, r.get("context", ""), kind=r["kind"], round=i[0], below_floor=g == "unchanged", **({"author": r["author"]} if "author" in r else {})))
    train, dev = split_dev(rows, 200, 9)
    for part, name in ((train, "train"), (dev, "dev")):
        for x in part:
            x["split"] = name
    write(RV / "reconstruction.jsonl", train)
    write(RV / "reconstruction.dev.jsonl", dev)
    # for a spot check: 50 random kept pairs, every kind, as a page-free text file
    rng = random.Random(50)
    sample = rng.sample(train, min(50, len(train)))
    lines = ["RV9 spot check: 50 random kept reconstruction pairs. For each: is the DEGRADED text a realistic unclear human draft?",
             "Mark each R (realistic), A (artificial) or M (meaning differs). Training goes DEGRADED -> ORIGINAL.", ""]
    for n, x in enumerate(sample, 1):
        lines += [f"[{n}] kind={x['kind']} source={x['source']} change={x['change']:.2f}", f"DEGRADED: {x['input']}", f"ORIGINAL: {x['target']}",
                  "your mark: ", ""]
    (RV / "rv9_spotcheck.txt").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    write(WORK / "rv9_spotcheck.jsonl", sample)
    report = {"degraded": len(outs), "below_floor": sum(r["below_floor"] for r in rows), "kept_train": len(train), "kept_dev": len(dev), "kept_share": round(len(rows) / max(len(outs), 1), 4),
              "reasons": dict(why.most_common()), "with_context": sum("context" in r for r in rows), **tally(train, ("source", "change_bucket", "kind"))}
    (WORK / "rv9_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def revisions():
    """RV10: human revisions through the same checks (aligned meaning, register proxy, calibrated style, the product's fact checks).
    The >= 10% "nearly unchanged" floor is NOT applied (small human edits are the voice-keeping direction): those rows carry
    below_floor=true so the trainer can drop or keep them."""
    excluded = Excluded()
    thr = style_threshold()
    got = checks_by_id(OUT / "checks.outputs.jsonl")
    rows, why = [], Counter()
    for k, r in enumerate(read(WORK / "revision-candidates.jsonl")):
        a, b = r["input"], r["target"]
        c = got.get(f"rev:{k}")
        fails = []
        if excluded(r["doc"], a, b):
            fails.append("test_overlap")
        g = gate(a, b)
        if g and g != "unchanged":
            fails.append("gate:" + g.split(":")[0])
        if register_drift(a, b):
            fails.append("register")
        if c is None or c["meaning_aligned"] < MEANING_MIN:
            fails.append("meaning")
        elif c["style"] < thr:
            fails.append("style")
        key_ = f"{r['source']}:{r['labelled']}"
        why[f"{key_}:{'kept' if not fails else 'dropped'}"] += 1
        for f in fails:
            why[f"{key_}:any:{f}"] += 1
        if not fails:
            rows.append(sft_row(a, b, r["source"], r["doc"], LICENSE[r["source"]], f"revision-{r['source']}", c, intent=r["intent"],
                                labelled=r["labelled"], below_floor=g == "unchanged",
                                default_mix=r["source"] != "casimir"))  # CASIMIR: flagged arm only (DATA_LICENSES.md)
    train, dev = split_dev(rows, 150, 10)
    for part, name in ((train, "train"), (dev, "dev")):
        for x in part:
            x["split"] = name
    write(RV / "revisions.jsonl", train)
    write(RV / "revisions.dev.jsonl", dev)
    report = {"candidates": k + 1, "kept_train": len(train), "kept_dev": len(dev), "below_floor": sum(r["below_floor"] for r in rows),
              "reasons": dict(sorted(why.items())), **tally(train, ("source", "change_bucket", "register", "labelled"))}
    (WORK / "rv10_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


LAMP_SPAN_KINDS = {"Awkward Word Choice and Phrasing", "Poor Sentence Structure", "Cliche", "Unnecessary Exposition", "Purple Prose",
                   "Tense Inconsistency", "Punctuation"}  # not "Lack of Specificity and Detail" or "Factuality": those change content


def lamp_rows():
    """LAMP (LAMP-train-val-test.json, since LAMP.json in the repo is malformed JSON): the writer's edit =
    chosen, the LLM's text = rejected, and the prompt's text is the LLM's (the rewriter is asked to fix AI-sounding text), so rejected
    is the unchanged input. Two kinds: whole paragraphs (~200 words, longer than the rewriter's 25-90) and single sentences with one
    span edit of a meaning-keeping category applied (fits the rewriter's length)."""
    path = WORK / "lamp-split.json"
    if not path.exists():
        return []
    out, seen = [], set()
    for r in json.loads(path.read_text(encoding="utf-8")):
        pre, post = (" ".join(str(r.get(k) or "").split()) for k in ("preedit", "postedit"))
        base = {"source": "lamp", "license": LICENSE["lamp"], "length_matched": False, "lamp_split": r.get("data-split"),
                "llm": r.get("source")}
        if pre and post and pre != post:
            c = change_share(pre, post)
            out.append({"input": pre, "chosen": post, "rejected": pre, "reason": "lamp_paragraph", "doc": f"lamp-{r['id']}",
                        "change": round(c, 4), "change_bucket": bucket(c), "words": len(pre.split()), "passes_gate": not gate(pre, post), **base})
        sents = SENTENCE_BREAK.split(pre)
        starts = [pre.index(x) for x in sents]  # the split keeps every sentence's text, in order
        for e in r.get("fine_grained_edits") or []:
            a, b = " ".join(str(e.get("originalText") or "").split()), " ".join(str(e.get("editedText") or "").split())
            if e.get("categorization") not in LAMP_SPAN_KINDS or not a or a == b or pre.count(a) != 1:
                continue
            at = pre.index(a)
            span = [k for k, st in enumerate(starts) if st < at + len(a) and st + len(sents[k]) > at]
            if not span or len(span) > 2:
                continue
            lo, hi = starts[span[0]], starts[span[-1]] + len(sents[span[-1]])
            rej = pre[lo:hi]
            cho = " ".join((rej[:at - lo] + b + rej[at - lo + len(a):]).split()).replace(" ,", ",").replace(" .", ".")
            if not 8 <= len(rej.split()) <= 90 or not cho or cho == rej or (rej, cho) in seen or not cho[:1].isupper():
                continue
            seen.add((rej, cho))
            doubled = re.search(r"\b(\w+) \1\b", cho)
            if gate(rej, cho) or (doubled and doubled[0] not in rej):  # spans: only edits the product would show ("to to" typos out)
                continue
            c = change_share(rej, cho)
            out.append({"input": rej, "chosen": cho, "rejected": rej, "reason": "lamp_span", "lamp_kind": e["categorization"],
                        "doc": f"lamp-{r['id']}", "change": round(c, 4), "change_bucket": bucket(c), "words": len(rej.split()),
                        "passes_gate": not gate(rej, cho), **base})
    return out


def prefs():
    """RV11: on-policy pairs from the RW2b student's greedy + 5 samples on 3,000 fresh passages, plus LAMP.
    chosen = a candidate that passes everything (product gate, aligned meaning >= 0.75, calibrated style, no register drift, no added
    grammar errors), highest style then least change; rejected = a meaning failure (aligned < 0.5, or facts/negation lost) or a
    candidate that keeps the meaning but drifts register / sounds like AI. Length-matched (+-10% words) rejects are preferred."""
    from nitpicky_eval.rw1 import grammar_added
    excluded = Excluded()
    thr = style_threshold()
    inputs = {r["i"]: r for r in read(WORK / "student-inputs.jsonl")}
    got = checks_by_id(OUT / "student.checks.jsonl")
    cands = {}
    for r in read(OUT / "student.outputs.jsonl"):
        src = inputs[r["i"]]
        if excluded(src["doc"], src["text"], src.get("context", "")):
            continue
        rows = []
        for k, out in enumerate([r["greedy"]] + r["samples"]):
            c = got.get(f"{r['i']}:{k}")
            if c is None or not out:
                continue
            g = gate(src["text"], out)
            drift = register_drift(src["text"], out)
            rows.append({"k": k, "out": out, "gate": g, "drift": drift, "c": c, "change": change_share(src["text"], out)})
        cands[r["i"]] = rows
    # Grammar (the slow check) only where it decides: per input, its could-be-chosen candidates in choice order (highest style, then
    # least change), checked one at a time until one adds no errors. Cached, in slices (each call checks at most GRAMMAR_SLICE).
    order = lambda x: (-round(x["c"]["style"], 2), x["change"])
    could = {i: sorted((x for x in rows if not x["gate"] and not x["drift"] and x["c"]["meaning_aligned"] >= MEANING_MIN
                        and x["c"]["style"] >= thr), key=order) for i, rows in cands.items()}
    cache_path = WORK / "grammar_cache.jsonl"
    ga = {(r["src"], r["out"]): r["added"] for r in read(cache_path)} if cache_path.exists() else {}
    todo = []
    for i, xs in could.items():
        for x in xs:
            k = (inputs[i]["text"], x["out"])
            if k not in ga:
                todo.append(k)
                break
            if ga[k] <= 0:
                break
    todo = sorted(set(todo))
    if todo:
        part = todo[:GRAMMAR_SLICE]
        print(f"grammar check: {len(part)} of {len(todo)} pending (run prefs again until none is pending)", flush=True)
        with open(cache_path, "a", encoding="utf-8", newline="\n") as f:
            for (a, b), n in zip(part, grammar_added([a for a, _ in part], [b for _, b in part])):
                f.write(json.dumps({"src": a, "out": b, "added": n}, ensure_ascii=False) + "\n")
        return
    pairs, why, kto = [], Counter(), []
    both = 0
    for i, rows in cands.items():
        src = inputs[i]
        seen, uniq_rows = set(), []
        for x in rows:  # identical samples count once
            if x["out"] not in seen:
                seen.add(x["out"])
                uniq_rows.append(x)
        good = [x for x in could[i] if ga.get((src["text"], x["out"]), 1) <= 0][:1]  # the chosen one: the first that adds no errors
        bad = []
        for x in uniq_rows:
            m = x["c"]["meaning_aligned"]
            if x["gate"].startswith(("facts", "negation")) or m < 0.5:
                bad.append((x, "meaning"))
            elif m >= MEANING_MIN and not x["gate"] and x["drift"]:
                bad.append((x, "register_drift"))
            elif m >= MEANING_MIN and x["gate"] == "ai_tell":
                bad.append((x, "ai_tell"))
        bad_ids = {id(b) for b, _ in bad}
        for x in uniq_rows:  # KTO's unpaired labels (the report's fallback): passing = desirable, a reject = undesirable
            if any(x is g for g in good) or id(x) in bad_ids:
                kto.append({"input": src["text"], "output": x["out"], "label": id(x) not in bad_ids, "source": src["source"], "doc": src["doc"]})
        if not good or not bad:
            why["no_pair:" + ("no_pass" if not good else "no_fail")] += 1
            continue
        both += 1
        chosen = sorted(good, key=lambda x: (-round(x["c"]["style"], 2), x["change"]))[0]
        n_c = len(chosen["out"].split())
        matched = lambda x: abs(len(x["out"].split()) / max(n_c, 1) - 1) <= 0.10
        rej, reason = sorted(bad, key=lambda b: (not matched(b[0]), b[1] != "register_drift"))[0]
        why["reason:" + reason] += 1
        c = chosen["change"]
        pairs.append({"input": src["text"], "chosen": chosen["out"], "rejected": rej["out"], "reason": reason, "source": src["source"],
                      "doc": src["doc"], "license": f"own student outputs (Qwen3-1.7B Apache-2.0 + RW2b LoRA) on {LICENSE[src['source']]}",
                      "change": round(c, 4), "change_bucket": bucket(c), "length_matched": matched(rej),
                      "chosen_style": round(chosen["c"]["style"], 4), "rejected_meaning": round(rej["c"]["meaning_aligned"], 4),
                      "chosen_k": chosen["k"], "rejected_k": rej["k"], **({"context": tidy_context(src["context"])} if tidy_context(src.get("context", "")) else {})})
    lamp = lamp_rows()
    write(RV / "prefs.jsonl", pairs + lamp)
    write(RV / "prefs_kto.jsonl", kto)
    report = {"inputs": len(cands), "inputs_with_pass_and_fail": both, "on_policy_pairs": len(pairs), "lamp_pairs": len(lamp),
              "length_matched_share": round(sum(p["length_matched"] for p in pairs) / max(len(pairs), 1), 4),
              "kto_rows": len(kto), "kto_desirable": sum(r["label"] for r in kto), "reasons": dict(why.most_common()),
              "kto_fallback_needed": both < 2000, **tally(pairs, ("source", "change_bucket", "reason"))}
    (WORK / "rv11_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"pick": pick, "pick2": pick2, "checks": checks_inputs, "revision-candidates": revision_candidates, "refilter": refilter, "recon": recon,
     "revisions": revisions, "prefs": prefs, "style": style_threshold}[sys.argv[1]]()
