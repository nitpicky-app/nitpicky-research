"""Rule-built reconstruction pairs. The target is always the untouched human passage, the
input a deterministic degradation of it (never a model), so the pairs are slip-free by construction. Laptop, $0, no GPU, no LLM.

uv run --no-sync python -m nitpicky_data.rv26_rules pool    -> data/rv/rv26/pool.jsonl (clean unused train-split passages, excluded)
uv run --no-sync python -m nitpicky_data.rv26_rules build   -> data/rv/rv26_rules.jsonl / .dev.jsonl + data/rv/rv26/read-<kind>.txt
uv run --no-sync python -m nitpicky_data.rv26_rules rest    -> data/rv/rv26_rest_inputs.jsonl (ReST inputs only)
Self-check: python -m nitpicky_data.test_rv26_rules

Kinds: years ("the following year" -> "in 2007"), choppy (", and" / ", which" / "because" split into short sentences),
openings (fronted phrases moved back so 3+ sentences in a row open with the same pronoun; tested, NOT built: failed the reading).
"""
import json
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .rv_data import LICENSE, REGISTER, Excluded, gate, key, read, split_dev, write
from .rv_filters import SENTENCE_BREAK, bucket, change_share, register_drift, tidy_context

RV = Path("data/rv")
WORK = RV / "rv26"


@lru_cache(None)
def nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


@lru_cache(maxsize=8)
def parse(text):
    return nlp()(text)


def cap(text):
    return text[:1].upper() + text[1:]


# ---------------------------------------------------------------- years

PHRASE = {"the following year": 1, "the next year": 1, "that same year": 0, "the previous year": -1, "a year later": 1}
PREPS = {"in", "during", "by", "until", "throughout", "since", "before", "after", "from", "of"}
AMOUNT = {"just", "about", "only", "nearly", "almost", "over", "than", "exactly", "roughly", "around", "some", "approximately",
          "barely", "precisely", "under", "within", "half", "full", "quarter", "quarters", "little"}
PRONOUNS = {"i", "he", "she", "it", "we", "they", "you"}
FIND = re.compile(r"(?:\b(?P<pre>\w+)\s+)?(?P<phrase>\b(?:" + "|".join(PHRASE) + r")\b)(?!'s|’s)", re.I)
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
# a year mention: after a preposition, "the" or a month (with an optional day), never part of a range, decade or count
YEAR = re.compile(r"(?:\b(?:in|of|since|by|until|from|during|early|late|mid-|the)\s|" + MONTH + r"\s(?:\d{1,2},?\s)?)"
                  r"(1[6-9]\d\d|20[0-2]\d)\b(?![\d%]|'s|’s|\s*(?:-|–|—|/|to)\s*\d)", re.I)
ANY_YEAR = re.compile(r"(?<![\d.,])\b(1[5-9]\d\d|20\d\d)\b")
RANGE = re.compile(r"\b\d{4}\s*(?:-|–|—|/)\s*\d{2,4}\b")


def years(text):
    """(degraded, {base, year}) or None: the first relative-year phrase whose base year is the passage's only earlier year,
    replaced with the explicit year and the preposition it then needs."""
    if RANGE.search(text):
        return None
    for m in FIND.finditer(text):
        phrase, pre = m["phrase"], (m["pre"] or "")
        before = text[:m.start("phrase")]
        bases = {int(y) for y in YEAR.findall(before)}
        if len(bases) != 1 or {int(y) for y in ANY_YEAR.findall(before)} != bases or ANY_YEAR.search(text[m.end():m.end() + 12]):
            continue
        base = bases.pop()
        year = base + PHRASE[phrase.lower()]
        doc = parse(text)
        head = next((t for t in doc if t.idx >= m.start("phrase") and t.lower_ == "year"), None)
        if head is None:
            continue
        p, start = pre.lower(), m.start("phrase")
        initial = start == 0 or re.search(r'[.?!"]\s*$', text[:start])
        after = doc[head.i + 1] if head.i + 1 < len(doc) else None
        if p in AMOUNT or p.isdigit() or re.fullmatch(MONTH, pre):
            continue  # "just a year later", "of a year later", "December the following year": no clean explicit form
        if phrase.lower() == "a year later":
            if after is None or after.dep_ != "advmod" or p in PREPS:
                continue  # "of a year later"
            new = "in {}"
        elif p in PREPS:
            new = "{}"
        elif head.dep_ == "npadvmod" or initial and after is not None and (after.text == "," or after.lower_ in PRONOUNS):
            new = "in {}"  # a bare time adverbial ("left the next year", "early the next year", "The following year he ...")
        else:
            continue  # subject ("The following year saw"), object ("spent the following year"), anything else
        new = new.format(year)
        return text[:start] + (cap(new) if initial else new) + text[m.end("phrase"):], {"base": base, "year": year}
    return None


# ---------------------------------------------------------------- choppy

SUBJ = ("nsubj", "nsubjpass")
PAST, PRESENT = {"was", "were", "had", "did"}, {"is", "are", "has", "have", "does", "do", "will", "can", "may"}


def _subj(verb):
    return next((c for c in verb.children if c.dep_ in SUBJ), None)


def _split(s):
    """One sentence (a spaCy span) as two short ones, or None. Only the shapes this can do without guessing."""
    doc, root = s.doc, s.root
    if s[-1].text != "." or any(t.text in '"“”()[];:' for t in s) or root.pos_ not in ("VERB", "AUX") or _subj(root) is None:
        return None
    end = s.end - 1  # the final full stop
    for t in s:
        if t.i == s.start or t.i + 1 >= end:
            continue
        low = t.lower_
        if low == "and" and t.dep_ == "cc" and t.head == root and doc[t.i - 1].text == ",":
            v2 = next((c for c in root.children if c.dep_ == "conj" and c.i > t.i), None)
            subj = _subj(v2) if v2 is not None else None
            # the left clause opens with its subject: a fronted phrase ("In 2006, ...") would scope both clauses
            if subj is None or subj.left_edge.i != t.i + 1 or _subj(root).left_edge.i != s.start:
                continue
            if v2.pos_ not in ("VERB", "AUX"):
                continue
            left, right = doc[s.start:t.i - 1], doc[t.i + 1:end]
        elif low == "which" and t.dep_ in SUBJ and t.head.dep_ == "relcl" and doc[t.i - 1].text == ",":
            v2, noun = t.head, t.head.head
            if noun.pos_ not in ("NOUN", "PROPN") or v2.right_edge.i != end - 1 or v2.left_edge.i != t.i:
                continue
            plural = noun.tag_ in ("NNS", "NNPS")
            verb = next((c for c in v2.children if c.dep_ in ("aux", "auxpass")), v2)
            single = verb.lower_ in ("is", "was", "has") or verb.tag_ == "VBZ"
            many = verb.lower_ in ("are", "were", "have") or verb.tag_ == "VBP"
            if single and plural or many and not plural:
                continue  # number disagreement: "which" points elsewhere
            left, right = doc[s.start:t.i - 1], ("They " if plural else "It ") + doc[t.i + 1:end].text
        elif low == "because" and t.dep_ == "mark" and t.head.dep_ == "advcl" and t.head.head == root:
            if t.head.right_edge.i != end - 1 or _subj(t.head) is None:
                continue
            aux = [c.lower_ for c in root.children if c.dep_ in ("aux", "auxpass")]
            if aux and aux[0] in PAST or not aux and root.tag_ == "VBD":
                be = "was"
            elif aux and aux[0] in PRESENT or not aux and root.tag_ in ("VBZ", "VBP"):
                be = "is"
            else:
                continue
            k = t.i - 1 if doc[t.i - 1].text == "," else t.i
            left, right = doc[s.start:k], f"This {be} because " + doc[t.i + 1:end].text
        else:
            continue
        right = right if isinstance(right, str) else right.text
        if len(left) < 4 or len(right.split()) < 4:
            continue
        return left.text + ". " + cap(right) + "."
    return None


def _rebuild(doc, new):
    """The passage with some sentences replaced: new = {sentence index: text}; the original spacing kept."""
    out = []
    for k, s in enumerate(doc.sents):
        out.append(new.get(k, s.text) + doc[s.end - 1].whitespace_)
    return "".join(out).strip()


def choppy(text):
    """(degraded, {splits}) or None: every sentence that splits cleanly is split."""
    doc = parse(text)
    new = {k: x for k, s in enumerate(doc.sents) if (x := _split(s))}
    return (_rebuild(doc, new), {"splits": len(new)}) if new else None


# ---------------------------------------------------------------- openings

FRONT = ("prep", "advmod", "npadvmod", "advcl")


def _opening(s):
    """(subject pronoun, starts with it, the sentence with its fronted phrase moved to the end or None)."""
    root = s.root
    subj = _subj(root)
    if subj is None or subj.lower_ not in PRONOUNS or s[-1].text != ".":
        return None, False, None
    if s[0] == subj:
        return subj.lower_, True, None
    front = next((c for c in root.children if c.left_edge.i == s.start and c.dep_ in FRONT), None)
    doc = s.doc
    if front is None or doc[front.right_edge.i + 1].text != "," or front.right_edge.i + 2 != subj.i:
        return subj.lower_, False, None
    rest = doc[subj.i + 1:s.end - 1]
    if (any(t.text in ';:"“”()' for t in s) or any(t.text == "," for t in rest)
            or any(t.dep_ in SUBJ + ("conj", "ccomp", "advcl", "relcl") and t != subj for t in rest)):
        return subj.lower_, False, None
    phrase = doc[s.start:front.right_edge.i + 1].text
    if not (s[0].tag_.startswith("NNP") or s[0].text == "I"):
        phrase = phrase[:1].lower() + phrase[1:]
    return subj.lower_, False, cap(subj.text) + " " + rest.text + " " + phrase + "."


def openings(text):
    """(degraded, {sentences}) or None: three or more sentences in a row with the same pronoun subject, at least one of which the
    writer opened differently, all made to open with the pronoun."""
    doc = parse(text)
    info = [_opening(s) for s in doc.sents]
    new, k = {}, 0
    while k < len(info):
        j = k
        while j < len(info) and info[j][0] and info[j][0] == info[k][0] and (info[j][1] or info[j][2]):
            j += 1
        if j - k >= 3 and any(not x[1] for x in info[k:j]):
            new.update({i: info[i][2] for i in range(k, j) if not info[i][1]})
        k = max(j, k + 1)
    return (_rebuild(doc, new), {"sentences": len(new)}) if new else None


# ---------------------------------------------------------------- the pool, the pairs, the ReST inputs

# openings is not built: 4 of its 21 pairs read wrong (fronted "as for" / "as to" / participial phrases moved to the end break
# the sentence or change who a phrase describes), over the 3-in-30 bar
KINDS = {"years": years, "choppy": choppy}  # a passage gives one kind at most, rarest first
PER_DOC = 4  # pairs per document per kind (RV9's cap)
CHOPPY_MAX = 8000
RULE_LICENSE = "; degraded side by rule (nitpicky_data/rv26_rules.py), no model"


def used_texts():
    """Every text an earlier rewriter training file already holds (inputs and targets), plus RV9/RV11's picked inputs."""
    texts = set()
    for name in ("sft_refiltered", "reconstruction", "revisions"):
        for suffix in ("", ".dev"):
            texts |= {x for r in read(RV / f"{name}{suffix}.jsonl") for x in (r["input"], r["target"])}
    texts |= {r["input"] for r in read(RV / "prefs.jsonl")}
    for path in ("work/degrade-inputs.jsonl", "work/student-inputs.jsonl", "work2/degrade-inputs.jsonl"):
        texts |= {r["text"] for r in read(RV / path)}
    return texts


def rv25_keys():
    """RV25's labelled passages (dev passages, so Excluded has them already; kept as their own check)."""
    items = json.loads((RV / "rv25-real.json").read_text(encoding="utf-8"))
    items = items.get("items", items) if isinstance(items, dict) else items
    return {key(s) for r in items for s in [r["original"], *SENTENCE_BREAK.split(r["original"])] if len(s.split()) >= 6}


def hits(text, bad):
    return any(key(s) in bad for s in [text, *SENTENCE_BREAK.split(text)])


def pool():
    from .rv_data import build_pools
    pools, _ = build_pools(random.Random(26), cap=10 ** 9, skip=frozenset(used_texts()), sources=("wikinews", "gutenberg", "stackexchange"))
    bad = rv25_keys()
    rows = [r for p in pools.values() for r in p if not hits(r["text"], bad)]
    write(WORK / "pool.jsonl", rows)
    print("pool", len(rows), Counter(r["source"] for r in rows), flush=True)


def check(kind, inp, tgt, info):
    """'' = keep; else the reason. RV9's recon() checks with input = degraded, target = human: the product gate as a rewrite pair
    (under 10% changed is kept as below_floor), the reverse fact check, the register proxy. For years, the one written-out year is
    the expected difference and is not counted as a number lost or added."""
    from training.gates import numbers_in, problems
    year = Counter([str(info["year"])]) if kind == "years" else None

    def drop_year(found, a, b):
        return [p for p in found if not (p in ("numbers_lost", "numbers_added") and Counter(numbers_in(a)) - Counter(numbers_in(b)) == year)]

    g = gate(inp, tgt)
    if g.startswith("facts:"):
        left = drop_year(g[6:].split(","), inp, tgt)
        if left:
            return "gate:facts:" + ",".join(left)
        g = ""  # only the year differed, so the gate's later checks (negation, AI tells) see the same words
    if g and g != "unchanged":
        return "gate:" + g
    rev = drop_year([p for p in problems(tgt, inp) if p != "length"], inp, tgt)
    if rev:
        return "facts_reverse:" + ",".join(rev)
    if register_drift(tgt, inp):
        return "register"
    return ""


def build():
    rng = random.Random(2626)
    passages = read(WORK / "pool.jsonl")
    rng.shuffle(passages)
    rows, why, per_doc = [], Counter(), Counter()
    parsed = 0
    for r in passages:
        text = r["text"]
        todo = [k for k in KINDS if per_doc[k, r["doc"]] < PER_DOC]
        if "years" in todo and not FIND.search(text):
            todo.remove("years")
        if "choppy" in todo and why["choppy", "kept"] >= CHOPPY_MAX:
            todo.remove("choppy")
        if not todo:
            continue
        parsed += todo != ["years"]
        for kind in todo:
            got = KINDS[kind](text)
            if not got:
                continue
            inp, info = got
            why[kind, "candidate"] += 1
            reason = check(kind, inp, text, info)
            if reason:
                why[kind, reason] += 1
                continue
            c = change_share(inp, text)
            row = {"input": inp, "target": text, "source": r["source"], "doc": r["doc"], "license": LICENSE[r["source"]] + RULE_LICENSE,
                   "origin": "rv26-rules", "kind": kind, "rule": info, "change": round(c, 4), "change_bucket": bucket(c),
                   "amount": bucket(c), "register": REGISTER.get(r["source"], "other"), "below_floor": gate(inp, text) == "unchanged"}
            if ctx := tidy_context(r.get("context", "")):
                row["context"] = ctx
            rows.append(row)
            per_doc[kind, r["doc"]] += 1
            why[kind, "kept"] += 1
            break
    train, dev = split_dev(rows, max(100, len(rows) // 20), 26)
    for part, name in ((train, "train"), (dev, "dev")):
        for x in part:
            x["split"] = name
    write(RV / "rv26_rules.jsonl", train)
    write(RV / "rv26_rules.dev.jsonl", dev)
    count = lambda f, rows=rows: {f"{a}|{b}": n for (a, b), n in sorted(Counter((x["kind"], f(x)) for x in rows).items())}
    report = {"pool": len(passages), "parsed": parsed, "train": len(train), "dev": len(dev),
              "reasons": {f"{k}|{r}": n for (k, r), n in sorted(why.items())},
              "by_kind_bucket": count(lambda x: x["change_bucket"]), "by_kind_source": count(lambda x: x["source"]),
              "below_floor": dict(Counter(x["kind"] for x in rows if x["below_floor"])),
              "by_kind_bucket_above_floor": count(lambda x: x["change_bucket"], [x for x in rows if not x["below_floor"]])}
    (WORK / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    for kind in KINDS:  # 30 random pairs per kind, for the reading
        mine = [x for x in train if x["kind"] == kind]
        sample = random.Random(30).sample(mine, min(30, len(mine)))
        lines = [f"[{n}] {x['source']} change={x['change']:.2f}\nIN:  {x['input']}\nOUT: {x['target']}\n" for n, x in enumerate(sample, 1)]
        (WORK / f"read-{kind}.txt").write_text("\n".join(lines), encoding="utf-8", newline="\n")


REST_SHARES = {"stackexchange": 2400, "gutenberg": 1200, "wikinews": 2400}  # RV1's 40% needs work / 40% already clear / 20% fresh
STRATA = ((12, 24, "short"), (25, 49, "medium"), (50, 90, "long"))


def se_inputs(excluded):
    """The pre-edit side of the cleared Stack Exchange copyedits (19 training sites): RV1's "needs work" text."""
    from .gutenberg import normalize
    from .rewrite_set import split_of
    from .rv_set import plain_sentence
    for r in read("data/stack-edits.jsonl"):
        text = " ".join(normalize(r["input"]).split())
        if r["input"] != r["target"] and plain_sentence(text) and split_of(r["doc"]) == "train" and not excluded(r["doc"], text, r["target"]):
            yield {"source": "stackexchange", "doc": r["doc"], "text": text, "context": ""}


def rest():
    rng = random.Random(14)
    taken = used_texts() | {r["target"] for p in ("rv26_rules.jsonl", "rv26_rules.dev.jsonl") for r in read(RV / p)}
    bad = rv25_keys()
    cands = {"stackexchange": list(se_inputs(Excluded()))}
    for r in read(WORK / "pool.jsonl"):
        if r["source"] in ("wikinews", "gutenberg"):
            cands.setdefault(r["source"], []).append(r)
    out = []
    for name, want in REST_SHARES.items():
        seen, per_doc, by_stratum = set(), Counter(), {}
        rows = cands[name]
        rng.shuffle(rows)
        for r in rows:
            n = len(r["text"].split())
            s = next((s for lo, hi, s in STRATA if lo <= n <= hi), None)
            if s and r["text"] not in taken and r["text"] not in seen and not hits(r["text"], bad):
                seen.add(r["text"])
                by_stratum.setdefault(s, []).append(r)
        strata = sorted((s for _, _, s in STRATA if by_stratum.get(s)), key=lambda s: len(by_stratum[s]))  # smallest first
        need = want
        for k, s in enumerate(strata):  # RV1's even spread over the strata the source has; a short stratum's share moves on
            quota, got = need // (len(strata) - k), 0
            for r in by_stratum[s]:
                if got == quota:
                    break
                if per_doc[r["doc"]] < 3:
                    per_doc[r["doc"]] += 1
                    got += 1
                    out.append({"source": name, "doc": r["doc"], "text": r["text"], "stratum": s, "license": LICENSE[name],
                                "slice": "needs_work" if name == "stackexchange" else "already_clear",
                                **({"context": c} if (c := tidy_context(r.get("context", ""))) else {})})
            need -= got
        print(name, want - need, "of", want, Counter(r["stratum"] for r in out if r["source"] == name), flush=True)
    for k, r in enumerate(out):
        r["id"] = f"rv26-rest-{k:05d}"
    write(RV / "rv26_rest_inputs.jsonl", out)
    print("rest", len(out), Counter(r["source"] for r in out), flush=True)


if __name__ == "__main__":
    import sys
    {"pool": pool, "build": build, "rest": rest}[sys.argv[1]]()
