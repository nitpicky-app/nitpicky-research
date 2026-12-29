"""RV28 instruction mode: the per-instruction task checks ("did it do what was asked") and the instruction line.

Self-check: python -m nitpicky_data.test_rv28
Thresholds are "### RV28 instruction mode"'s, frozen there; the calibration that picked them is runs/rv/rv28-calibration.json.
"""
import re

from training.run_state import INSTRUCTIONS

from .rv_filters import SENTENCE_BREAK

SHORTER = 0.85      # shorter: output words <= 0.85 x input words
SIMPLER_GRADE = 1.0  # simpler: Flesch-Kincaid grade drops by >= 1.0 AND the long-word share (3+ syllables) drops
SHORT = 6           # flow: a sentence under 6 words is "short"
FORMALITY = 0.8664  # formal/casual: RV3's formality score moves >= its drift threshold (data/rv/register_calibration.json)
ARTICLES = {"the", "a", "an"}
WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")


def instruction_line(name):
    return f"Instruction: {INSTRUCTIONS[name]}\n" if name and name != "clearer" else ""


def sentences(text):
    return [s for s in SENTENCE_BREAK.split(text.strip()) if s]


def words(text):
    return WORD.findall(text)


def syllables(word):
    w = word.lower()
    n = len(re.findall(r"[aeiouy]+", w))
    if n > 1 and w.endswith("e") and not w.endswith("le"):
        n -= 1
    if n > 1 and w.endswith("ed") and not w.endswith(("ted", "ded")):
        n -= 1
    return max(n, 1)


def long_words(text):
    return sum(syllables(w) >= 3 for w in words(text))


def grade(text):
    """Flesch-Kincaid grade."""
    ws = words(text)
    if not ws:
        return 0.0
    return 0.39 * len(ws) / max(len(sentences(text)), 1) + 11.8 * sum(map(syllables, ws)) / len(ws) - 15.59


def short_sentences(text):
    return sum(len(s.split()) < SHORT for s in sentences(text))


def _opening(s):
    ws = [w.lower() for w in words(s)]
    return tuple(ws[:2]) if ws and ws[0] in ARTICLES else tuple(ws[:1])


def openings_repeated(text):
    """Neighbouring sentences that open the same way (first word; an article with its noun)."""
    ops = [_opening(s) for s in sentences(text)]
    return sum(a == b and a != () for a, b in zip(ops, ops[1:]))


def _mean_len(text):
    ss = sentences(text)
    return len(text.split()) / max(len(ss), 1)


def shorter_ok(src, out):
    return len(out.split()) <= SHORTER * len(src.split())


def simpler_ok(src, out):
    share = lambda t: long_words(t) / max(len(words(t)), 1)
    return grade(src) - grade(out) >= SIMPLER_GRADE and share(out) < share(src)


def split_ok(src, out):
    return len(sentences(out)) > len(sentences(src)) and _mean_len(out) < _mean_len(src)


def flow_ok(src, out):
    """Choppy text smoothed: fewer short sentences, fewer repeated openings, or sentences joined (fewer of them)."""
    return (short_sentences(out) < short_sentences(src) or openings_repeated(out) < openings_repeated(src)
            or len(sentences(out)) < len(sentences(src)))


def formal_ok(f_src, f_out):
    return f_out - f_src >= FORMALITY


def casual_ok(f_src, f_out):
    return f_src - f_out >= FORMALITY


# test-set eligibility: inputs where the instruction makes sense (formal/casual pick by formality score in build())
ELIGIBLE = {"shorter": lambda t: len(t.split()) >= 20,
            "simpler": lambda t: grade(t) >= 10 and long_words(t) >= 3,
            "split": lambda t: max(len(s.split()) for s in sentences(t)) >= 25,
            "flow": lambda t: len(sentences(t)) >= 3 and (short_sentences(t) >= 1 or openings_repeated(t) >= 1)}

CHECKS = {"shorter": shorter_ok, "simpler": simpler_ok, "split": split_ok, "flow": flow_ok}


def task_ok(instruction, src, out, formality=None):
    """formality: (score of src, score of out) from nitpicky_eval.rv_register.formality, needed for formal/casual only."""
    if instruction not in INSTRUCTIONS:
        raise KeyError(instruction)
    if instruction == "clearer":
        return True
    if instruction in ("formal", "casual"):
        return (formal_ok if instruction == "formal" else casual_ok)(*formality)
    return CHECKS[instruction](src, out)


# ---------------------------------------------------------------- calibration (dev-like data only; never data/rv/test.jsonl)

def _rate(pairs, fn):
    return round(sum(fn(a, b) for a, b in pairs) / max(len(pairs), 1), 4)


def calibrate(amid="runs/rv/rvt-Amid.retry1.dev.jsonl", out="runs/rv/rv28-calibration.json"):
    """How often each check passes (1) by accident on A-mid's "clearer" outputs for the 500 dev passages and (2) on human targets
    of pairs made for that instruction (reconstruction wordy/run-on, choppy, IteraTeR clarity, nominal)."""
    import json
    from pathlib import Path

    import torch
    torch.set_num_threads(4)
    from nitpicky_eval.rv_register import formality

    from .rv_data import read
    dev = {r["id"]: r["text"] for r in read("data/rv/dev.jsonl")}
    amid_pairs = [(dev[r["id"]], r["out"]) for r in read(amid) if r.get("out")]
    rec = read("data/rv/reconstruction.jsonl")
    kind = lambda k: [(r["input"], r["target"]) for r in rec if r["kind"] == k]
    choppy = [(r["input"], r["target"]) for r in read("data/rv/rv26_rules.jsonl") if r["kind"] == "choppy"]
    clarity = [(r["input"], r["target"]) for r in read("data/rv/revisions.jsonl") if r.get("intent") == "clarity"]
    flow_strict = lambda a, b: short_sentences(b) < short_sentences(a) or openings_repeated(b) < openings_repeated(a)
    report = {"amid_clearer_on_dev": {"n": len(amid_pairs), **{k: _rate(amid_pairs, f) for k, f in CHECKS.items()},
                                      "flow_without_joins": _rate(amid_pairs, flow_strict)},
              "human_targets": {
                  "shorter|wordy": _rate(kind("wordy"), shorter_ok), "shorter|clarity": _rate(clarity, shorter_ok),
                  "split|runon": _rate(kind("runon"), split_ok),
                  "flow|choppy": _rate(choppy, flow_ok), "flow_without_joins|choppy": _rate(choppy, flow_strict),
                  "simpler|clarity": _rate(clarity, simpler_ok), "simpler|nominal": _rate(kind("nominal"), simpler_ok),
                  "simpler|wordy": _rate(kind("wordy"), simpler_ok)}}
    # eligibility of dev inputs, and the accidental rate among eligible ones
    report["amid_on_eligible"] = {k: {"eligible": sum(map(ELIGIBLE[k], dev.values())),
                                      "pass": _rate([(a, b) for a, b in amid_pairs if ELIGIBLE[k](a)], CHECKS[k])} for k in CHECKS}
    f = formality([a for a, _ in amid_pairs] + [b for _, b in amid_pairs])
    n = len(amid_pairs)
    deltas = [f[n + k] - f[k] for k in range(n)]
    report["amid_formality"] = {"formal_ok": round(sum(d >= FORMALITY for d in deltas) / n, 4),
                                "casual_ok": round(sum(-d >= FORMALITY for d in deltas) / n, 4),
                                "src_quantiles": [round(sorted(f[:n])[int(q * (n - 1))], 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
                                "delta_abs_p95": round(sorted(abs(d) for d in deltas)[int(0.95 * (n - 1))], 3)}
    Path(out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------- the instruction test set and the training candidates
#   uv run --no-sync python -m nitpicky_data.rv28 calibrate | set | train

RV28 = "data/rv/rv28"
PER_HALF = 60
FORMAL_MAX, CASUAL_MIN = 0.684, 1.384  # dev-half formality q25 / q75 (runs/rv/rv28-calibration.json)
SOURCES = {"formal": ("stackexchange",), "casual": ("wikinews", "gutenberg")}
ORDER = ("flow", "formal", "casual", "split", "simpler", "shorter", "clearer")  # rarest eligibility first
WIKIAUTO = "data/wikiauto"
DISCOFUSE = "data/discofuse"
DISCOFUSE_MEMBER = "discofuse_v1/wikipedia/dev_balanced.tsv"
DISCOFUSE_LICENSE = "CC BY-SA 3.0 (DiscoFuse, Google; Wikipedia text); split side made by DiscoFuse's rules, target = Wikipedia text"
FLOW_DISCOFUSE_CAP, FLOW_OLD_CAP = 3000, 1000  # DiscoFuse ~3,000; old RV26 choppy rows capped
PARKED = {"formal", "casual"}  # No formal/casual training rows until GYAFC (our decision)
WIKIAUTO_LICENSE = ("CC BY-SA 3.0 (WikiAuto HF card; text = English/Simple English Wikipedia, CC BY-SA); alignment repo "
                    "chaojiang06/wiki-auto has no licence file (flag before release)")


class Used:
    """Documents and sentence keys of every rewriter file (any JSON/JSONL under data/rv/ except the RV26 pool, RV28's own folder and
    RV1's test half, which rv_data.Excluded compares in code) and the Smaug-era inputs, plus rv_data.Excluded."""

    def __init__(self):
        import json
        from pathlib import Path

        from .rv_data import Excluded
        self.base, self.docs, self.keys = Excluded(), set(), set()
        skip = {Path("data/rv/rv26/pool.jsonl"), Path("data/rv/test.jsonl")}
        files = [p for p in Path("data/rv").rglob("*.json*") if p.suffix in (".json", ".jsonl") and p not in skip
                 and Path(RV28) not in p.parents]
        files += [p for p in Path("data/job-llm").glob("rw[23]*") if p.suffix == ".jsonl"]
        files += [p for d in Path("data/job-llm").glob("rw[23]*") if d.is_dir() for p in d.rglob("*.jsonl")]
        files += [Path("data/train/reword.source.jsonl")]
        for path in files:
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for line in (text.splitlines() if path.suffix == ".jsonl" else [text]):
                try:
                    self.walk(json.loads(line))
                except ValueError:
                    continue
        self.n_files = len(files)
        print(len(files), "files:", len(self.docs), "documents and", len(self.keys), "sentence keys", flush=True)

    def walk(self, x):
        from .rv_data import key
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("doc", "doc_id") and isinstance(v, (str, int)):
                    self.docs.add(str(v))
                self.walk(v)
        elif isinstance(x, list):
            for v in x:
                self.walk(v)
        elif isinstance(x, str) and len(x.split()) >= 6:
            for part in x.split("[*]"):
                self.keys.add(hash(key(part)))
                self.keys.update(hash(key(s)) for s in SENTENCE_BREAK.split(part) if len(s.split()) >= 6)

    def __call__(self, doc, text):
        from .rv_data import key
        if doc in self.docs or self.base(doc, text):
            return True
        return any(hash(key(t)) in self.keys for t in [text, *(s for s in SENTENCE_BREAK.split(text) if len(s.split()) >= 6)])


def _formality(texts):
    from nitpicky_eval.rv_register import formality
    return formality(list(texts)) if texts else []


def build_set(seed=28):
    """data/rv/rv28/{dev,test}.jsonl: PER_HALF passages per instruction and half, split by document (rv_set.half)."""
    import hashlib
    import json
    import random
    from collections import Counter
    from pathlib import Path

    import torch
    torch.set_num_threads(4)
    from .rv_data import read, write
    from .rv_set import half, stratum
    used = Used()
    pool = [r for r in read("data/rv/rv26/pool.jsonl")]
    random.Random(seed).shuffle(pool)
    cands = [r for r in pool if not used(r["doc"], r["text"])]
    unused = dict(Counter(r["source"] for r in cands))
    print("pool", len(pool), "-> unused", len(cands), unused, flush=True)
    # formality only where it is needed: a shuffled slice of each register source
    need = {"stackexchange": 2500, "wikinews": 1500, "gutenberg": 1500}
    scored = [r for s, n in need.items() for r in [x for x in cands if x["source"] == s][:n]]
    for r, f in zip(scored, _formality([r["text"] for r in scored])):
        r["formality"] = round(f, 4)
    eligible = {**ELIGIBLE, "formal": lambda t, r: r.get("formality", 99) <= FORMAL_MAX,
                "casual": lambda t, r: r.get("formality", -99) >= CASUAL_MIN, "clearer": lambda t: True}
    ok = lambda name, r: eligible[name](r["text"], r) if name in ("formal", "casual") else eligible[name](r["text"])
    taken, per_doc, out, report = set(), Counter(), {"dev": [], "test": []}, {}
    for name in ORDER:
        sources = SOURCES.get(name, ("stackexchange", "wikinews", "gutenberg"))
        for h in ("dev", "test"):
            got = Counter()
            # pass 0: an even share per source, a shortfall moving on to the next source; pass 1: any remainder from any source
            for pass_ in (0, 1):
                for k, s in enumerate(sources):
                    left = PER_HALF - sum(got.values())
                    quota = got[s] + (left // (len(sources) - k) if pass_ == 0 else left)
                    for r in cands:
                        if got[s] >= quota:
                            break
                        if (r["source"] == s and r["text"] not in taken and per_doc[r["doc"]] < 2 and half(r["doc"]) == h
                                and ok(name, r)):
                            taken.add(r["text"])
                            per_doc[r["doc"]] += 1
                            got[s] += 1
                            out[h].append({"instruction": name, "instruction_text": INSTRUCTIONS[name], "source": r["source"],
                                           "doc": r["doc"], "text": r["text"], "stratum": stratum(r["text"]),
                                           **({"formality": r["formality"]} if "formality" in r else {}),
                                           **({"context": r["context"]} if r.get("context") else {})})
            report[f"{name}|{h}"] = dict(got)
    Path(RV28).mkdir(parents=True, exist_ok=True)
    sums = []
    for h, rows in out.items():
        for k, r in enumerate(rows):
            r["id"] = f"rv28-{h}-{k:04d}"
        write(f"{RV28}/{h}.jsonl", rows)
        digest = hashlib.sha256(Path(f"{RV28}/{h}.jsonl").read_bytes()).hexdigest()
        sums.append(f"{digest}  {h}.jsonl\n")
        print(h, len(rows), "sha256", digest, flush=True)
    Path(f"{RV28}/SHA256SUMS").write_text("".join(sums), encoding="utf-8", newline="\n")
    docs = sorted({r["doc"] for rows in out.values() for r in rows})
    Path(f"{RV28}/test_docs.json").write_text(json.dumps({"docs": docs}) + "\n", encoding="utf-8")
    report |= {"files_walked": used.n_files, "unused": unused, "docs": len(docs), "rows": {h: len(v) for h, v in out.items()}}
    report["by_stratum"] = {h: dict(Counter(f"{r['instruction']}|{r['stratum']}" for r in rows)) for h, rows in out.items()}
    Path(f"{RV28}/set_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "by_stratum"}, indent=1))


def pair_ok(instruction, src, tgt):
    """'' if src -> tgt is a training pair for the instruction: its task check (not formal/casual: the caller checks formality), the
    product gate as a pair with the instruction's relaxations, the register proxy except drift in the asked direction;
    else the reason. Meaning and style are the caller's (model checks)."""
    from training import gates

    from .rv_data import gate
    from .rv_filters import register_drift
    if instruction not in ("formal", "casual") and not task_ok(instruction, src, tgt):
        return "task"
    old = gates.MIN_LENGTH
    gates.MIN_LENGTH = 0.5 if instruction == "shorter" else old
    try:
        g = gate(src, tgt)
    finally:
        gates.MIN_LENGTH = old
    if g:
        return "gate:" + g
    allowed = {"formal": {"stiffer"}, "casual": {"contractions", "informal"}}.get(instruction, set())
    drift = set(register_drift(src, tgt)) - allowed
    return "register:" + ",".join(sorted(drift)) if drift else ""


def _untok(s):
    """Benchmark tokens (WikiAuto, DiscoFuse) back to plain text."""
    from nitpicky_eval.baselines import detok
    return " ".join(detok(s.replace("-LRB-", "(").replace("-RRB-", ")").replace("`` ", '"').replace(" ''", '"')).split())


def _wikiauto():
    from .rv_set import plain_sentence
    src = open(f"{WIKIAUTO}/train.src", encoding="utf-8").read().splitlines()
    dst = open(f"{WIKIAUTO}/train.dst", encoding="utf-8").read().splitlines()
    for k, (a, b) in enumerate(zip(src, dst)):
        a, b = _untok(a), _untok(b)
        if a != b and plain_sentence(a) and plain_sentence(b):
            yield {"source": "wikiauto", "doc": f"wikiauto-{k}", "input": a, "target": b, "license": WIKIAUTO_LICENSE}


def discofuse_pair(line):
    """(input, target, discourse type) from one DiscoFuse TSV line: input = the rule-split ("incoherent") sentences, target = the
    original human text (one sentence, or two for PAIR_* types). None for the header."""
    cols = line.rstrip("\n").split("\t")
    if cols[0] == "coherent_first_sentence":
        return None
    join = lambda a, b: " ".join(_untok(x) for x in (a, b) if x.strip())
    return join(cols[2], cols[3]), join(cols[0], cols[1]), cols[4]


def _discofuse():
    """DiscoFuse Wikipedia, dev_balanced split (166k examples, balanced over discourse types), read from the zip as text: nothing in
    the download is run."""
    import io
    import zipfile

    from .rv_set import plain_sentence
    with zipfile.ZipFile(f"{DISCOFUSE}/discofuse_v1_wikipedia.zip") as z:
        with io.TextIOWrapper(z.open(DISCOFUSE_MEMBER), encoding="utf-8") as f:
            for k, line in enumerate(f):
                got = discofuse_pair(line)
                if got and got[0] != got[1] and plain_sentence(got[0]) and plain_sentence(got[1]):
                    yield {"source": "discofuse", "doc": f"discofuse-wiki-devb-{k}", "input": got[0], "target": got[1],
                           "discourse_type": got[2], "license": DISCOFUSE_LICENSE}


def _se_register():
    """Stack Exchange copyedits (the 19 training sites + the 48 extra sites, both cleared for training) where the register proxy
    moves either way: formality candidates."""
    from .gutenberg import normalize
    from .rv_data import LICENSE, read
    from .rv_filters import change_share, register_drift
    from .rv_set import plain_sentence
    for r in (r for f in ("data/stack-edits.jsonl", "data/stackexchange-more/stack-edits-more.jsonl") for r in read(f)):
        a, b = (" ".join(normalize(r[k]).split()) for k in ("input", "target"))
        if (a != b and plain_sentence(a) and plain_sentence(b) and 0.1 <= change_share(a, b) <= 0.6
                and (register_drift(a, b) or register_drift(b, a))):
            yield {"source": "stackexchange", "doc": r["doc"], "input": a, "target": b, "license": LICENSE["stackexchange"]}


def _iterater_style():
    import json

    from nitpicky_eval.baselines import detok

    from .gutenberg import normalize
    from .rv_data import LICENSE
    from .rv_set import plain_sentence
    for split in ("train", "dev", "test"):
        for line in open(f"data/iterater/IteraTeR/human_sent_level/{split}.json", encoding="utf-8"):
            r = json.loads(line)
            if "." in str(r["doc_id"]) or r["labels"] != "style":  # the arXiv part stays out
                continue
            a, b = (" ".join(detok(normalize(r[k])).split()) for k in ("before_sent", "after_sent"))
            if a != b and plain_sentence(a) and plain_sentence(b):
                yield {"source": "iterater", "doc": f"iterater-{r['doc_id']}", "input": a, "target": b, "license": LICENSE["iterater"]}


def dev_size(n):
    """The dev share per instruction: 5%, but at least 30 rows or a fifth of a small pool, so no pool lands wholly in dev."""
    return max(n // 20, min(30, n // 5))


def split_write(rows, why, seed=28):
    """Per instruction, a dev share by document (rv_data.split_dev), no document on both sides; writes cand.* and cand_report.json."""
    import json
    import random
    from collections import Counter
    from pathlib import Path

    from .rv_data import split_dev, write
    by = {}
    for r in sorted(rows, key=lambda r: (r["instruction"], r["doc"], r["input"], r["target"])):  # order-free result
        by.setdefault(r["instruction"], []).append(r)
    train, dev = [], []
    for name in sorted(by):
        t, d = split_dev(by[name], dev_size(len(by[name])), 28)
        train += [{**x, "split": "train"} for x in t]
        dev += [{**x, "split": "dev"} for x in d]
    dev_docs = {x["doc"] for x in dev}  # a document with rows under two instructions goes wholly to dev
    dev += [{**x, "split": "dev"} for x in train if x["doc"] in dev_docs]
    train = [x for x in train if x["doc"] not in dev_docs]
    random.Random(seed).shuffle(train)
    write(f"{RV28}/cand.train.jsonl", train)
    write(f"{RV28}/cand.dev.jsonl", dev)
    report = {"train": len(train), "dev": len(dev),
              "by_instruction_source": {h: dict(Counter(f"{r['instruction']}|{r['source']}" for r in part))
                                        for h, part in (("train", train), ("dev", dev))},
              "by_instruction_bucket": dict(Counter(f"{r['instruction']}|{r['change_bucket']}" for r in train + dev)),
              "reasons": dict(sorted(why.items()))}
    Path(f"{RV28}/cand_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def resplit():
    """Re-apply split_write to the built rows (no model checks again); the same result a fresh build_train gives."""
    import json
    from pathlib import Path

    from .rv_data import read
    rows = [r for h in ("train", "dev") for r in read(f"{RV28}/cand.{h}.jsonl")]
    why = json.loads(Path(f"{RV28}/cand_report.json").read_text(encoding="utf-8"))["reasons"]
    split_write([{k: v for k, v in r.items() if k != "split"} for r in rows], why)


def _model_checks(instruction, cands, meaning_min, style_min, add, why, batch=200, cap=None):
    from nitpicky_eval import rw1
    kept = lambda: sum(n for k, n in why.items() if k.startswith(f"{instruction}|") and k.endswith("|kept"))
    start = kept()
    for k in range(0, len(cands), batch):
        if cap is not None and kept() - start >= cap:
            break
        part = cands[k:k + batch]
        srcs, tgts = [r["input"] for r in part], [r["target"] for r in part]
        for r, m, s in zip(part, rw1.meaning(srcs, tgts), rw1.style(srcs, tgts)):
            if m < meaning_min:
                why[f"{instruction}|{r['source']}|meaning"] += 1
            elif s < style_min:
                why[f"{instruction}|{r['source']}|style"] += 1
            elif cap is None or kept() - start < cap:
                add(instruction, r, meaning=round(m, 4), style=round(s, 4))
        print(instruction, k + len(part), "of", len(cands), flush=True)


def build_train(seed=28, wikiauto_cap=6000, reuse=False):
    """data/rv/rv28/cand.{train,dev}.jsonl (not {dev,test}.jsonl: those are the set): instruction rows with human-written targets."""
    import json
    import random
    from collections import Counter
    from pathlib import Path

    from nitpicky_eval import rw1

    from .rv_data import Excluded, key, read
    from .rv_filters import bucket, change_share
    rw1._nli()  # it sets 12 threads; this job keeps to 4
    import torch
    torch.set_num_threads(4)
    test_docs = set(json.loads(Path(f"{RV28}/test_docs.json").read_text(encoding="utf-8"))["docs"])
    test_keys = {key(s) for h in ("dev", "test") for r in read(f"{RV28}/{h}.jsonl")
                 for s in [r["text"], *SENTENCE_BREAK.split(r["text"])] if len(s.split()) >= 6}
    excluded = Excluded()
    clash = lambda r: (r["doc"] in test_docs or excluded(r["doc"], r["input"], r["target"])
                       or any(key(s) in test_keys for t in (r["input"], r["target"]) for s in [t, *SENTENCE_BREAK.split(t)]))
    why, rows = Counter(), []

    def add(instruction, r, **extra):
        reason = "test_overlap" if clash(r) else pair_ok(instruction, r["input"], r["target"])
        why[f"{instruction}|{r['source']}|{reason.split(':')[0] or 'kept'}"] += 1
        if not reason:
            c = change_share(r["input"], r["target"])
            drop = ("amount", "split", "change", "change_bucket", "formality_delta")
            rows.append({**{k: v for k, v in r.items() if k not in drop}, "instruction": instruction,
                         "instruction_text": INSTRUCTIONS[instruction], "change": round(c, 4), "change_bucket": bucket(c),
                         "amount": bucket(c), **({"formality_delta": r["formality_delta"]} if "formality_delta" in r else {}), **extra})

    above = lambda r: not r.get("below_floor") and r.get("default_mix", True)
    if reuse:  # shorter / split / simpler rows of the last build, re-checked (exclusions, gate) but not re-scored by the models
        last = [r for h in ("train", "dev") for r in read(f"{RV28}/cand.{h}.jsonl")]
        for r in last:
            if r["instruction"] in ("shorter", "split", "simpler"):
                add(r["instruction"], r)
        old = json.loads(Path(f"{RV28}/cand_report.json").read_text(encoding="utf-8"))["reasons"]
        why.update({k: v for k, v in old.items() if k.split("|")[0] in ("shorter", "split", "simpler") and not k.endswith("|kept")})
    else:
        _first_build(add, above, clash, why, seed, wikiauto_cap)
    # flow: DiscoFuse (2 rule-split sentences -> the human original), prose-like first, then the RV26 choppy rows (capped)
    df = [r for r in _discofuse() if len(r["input"].split()) >= 15]
    random.Random(seed).shuffle(df)
    choppy_first = lambda r: not (short_sentences(r["input"]) or openings_repeated(r["input"]))
    df.sort(key=choppy_first)  # inputs that read choppy (a short sentence or a repeated opening) first; stable, so still shuffled
    why["flow|discofuse|candidates"] = len(df)
    df_ok = [r for r in df if not pair_ok("flow", r["input"], r["target"]) and not clash(r)]
    why["flow|discofuse|gate_pass"] = len(df_ok)
    _model_checks("flow", df_ok, 0.75, 0.8, add, why, cap=FLOW_DISCOFUSE_CAP)
    choppy = [r for f in ("rv26_rules.jsonl", "rv26_rules.dev.jsonl") for r in read(f"data/rv/{f}") if r["kind"] == "choppy" and above(r)]
    random.Random(seed).shuffle(choppy)
    choppy.sort(key=lambda r: r["source"] == "stackexchange")  # Wikinews / Gutenberg first (closer to the flow test), then SE
    for r in choppy[:FLOW_OLD_CAP]:
        add("flow", r)
    split_write(rows, why, seed)


def _first_build(add, above, clash, why, seed, wikiauto_cap):
    """The model-checked part of a from-scratch build (shorter, split, simpler); formal / casual are PARKED."""
    import random

    from .rv_data import read
    for r in (r for f in ("reconstruction.jsonl", "reconstruction.dev.jsonl") for r in read(f"data/rv/{f}") if above(r)):
        if r["kind"] in ("wordy", "runon"):
            add("shorter" if r["kind"] == "wordy" else "split", r)
    for r in (r for f in ("revisions.jsonl", "revisions.dev.jsonl") for r in read(f"data/rv/{f}") if above(r)):
        if shorter_ok(r["input"], r["target"]):
            add("shorter", r)
        elif r.get("intent") == "clarity" and simpler_ok(r["input"], r["target"]):
            add("simpler", r)
    # WikiAuto -> simpler: cheap checks first, then meaning >= 0.75 (RV8's bar) and style >= 0.8 on a capped random sample
    wa = [r for r in _wikiauto() if simpler_ok(r["input"], r["target"])]
    random.Random(seed).shuffle(wa)
    why["simpler|wikiauto|task_pass"] = len(wa)
    wa_ok = [r for r in wa if not pair_ok("simpler", r["input"], r["target"]) and not clash(r)]
    why["simpler|wikiauto|gate_pass"] = len(wa_ok)
    _model_checks("simpler", wa_ok[:wikiauto_cap], 0.75, 0.8, add, why)
    if PARKED >= {"formal", "casual"}:
        return
    # formal / casual: human edits whose formality moved >= FORMALITY the asked way
    reg = [r for r in list(_se_register()) + list(_iterater_style()) if not clash(r)]
    f = _formality([r["input"] for r in reg] + [r["target"] for r in reg])
    n = len(reg)
    for k, r in enumerate(reg):
        r["formality_delta"] = round(f[n + k] - f[k], 4)
    why["register|candidates"] = n
    for name, sign in (("formal", 1), ("casual", -1)):
        moved = [r for r in reg if sign * r["formality_delta"] >= FORMALITY]
        why[f"{name}|moved"] = len(moved)
        _model_checks(name, [r for r in moved if not pair_ok(name, r["input"], r["target"])], 0.75, 0.65, add, why)


def mix(seed=28, cap=2000, flow_discofuse=1500):
    """The training mix R28. RV12's rows (A-mid's file, unchanged) + cand.train capped at `cap` rows per instruction
    (flow = `flow_discofuse` DiscoFuse at random + the rest of the cap from the old RV26 choppy rows, Wikinews/Gutenberg first, then
    Stack Exchange at random); no context field. Dev = RV12 dev + cand.dev. -> data/rv/rv28/mix/rv28.{train,dev}.jsonl, mix.json"""
    import json
    import random
    from collections import Counter
    from pathlib import Path

    from .rv_train import read, write
    keep = ("input", "target", "amount", "instruction", "source", "doc")
    slim = lambda rows: [{k: r[k] for k in keep if k in r} for r in rows]
    rng = random.Random(seed)
    cand = read(Path(f"{RV28}/cand.train.jsonl"))
    out = []
    for name in ("shorter", "simpler", "split", "flow", "formal", "casual"):
        rows = [r for r in cand if r["instruction"] == name]
        if name == "flow":
            fuse = [r for r in rows if r["source"] == "discofuse"]
            old = [r for r in rows if r["source"] != "discofuse"]
            first = [r for r in old if r["source"] != "stackexchange"]
            rest = [r for r in old if r["source"] == "stackexchange"]
            rng.shuffle(fuse), rng.shuffle(rest)
            rows = fuse[:flow_discofuse] + (first + rest)[:cap - min(flow_discofuse, len(fuse))]
        elif len(rows) > cap:
            rng.shuffle(rows)
            rows = rows[:cap]
        out += rows
    base = read(Path("data/rv/rvtrain/rv12.train.jsonl"))
    train = base + slim(out)
    dev = read(Path("data/rv/rvtrain/rv12.dev.jsonl")) + slim(read(Path(f"{RV28}/cand.dev.jsonl")))
    Path(f"{RV28}/mix").mkdir(exist_ok=True)
    write(Path(f"{RV28}/mix/rv28.train.jsonl"), train)
    write(Path(f"{RV28}/mix/rv28.dev.jsonl"), dev)
    report = {"train": len(train), "dev": len(dev), "rv12": len(base), "instruction_rows": len(out),
              "by_instruction": dict(Counter(r["instruction"] for r in out)), "by_source": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((r["instruction"], r["source"]) for r in out).items())},
              "by_amount": dict(Counter(r["amount"] for r in train)), "dev_by_instruction": dict(Counter(r.get("instruction", "rv12") for r in dev))}
    Path(f"{RV28}/mix/mix.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    import sys
    {"calibrate": calibrate, "set": build_set, "train": build_train, "resplit": resplit,
     "retrain": lambda: build_train(reuse=True), "mix": mix}[sys.argv[1]]()
