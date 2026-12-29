"""A bigger, fair set for the two kinds everyday dev is too small for, run-ons
(comma-spliced or fused) and missing small words, to re-judge EV10d (comma splices) and EV11b (insert head) once each.

Items are real human corrections no candidate was trained on, cut to one error each: in a corrected sentence, ONE missing small word
(a one-word insert of a closed-class word; ERRANT must call it one M:* edit) or ONE run-on split (", x" or " x" -> ". X", ERRANT:
punctuation and case only) is put back as the writer had it, every other edit kept. The corrected sentence is the twin. Semicolon
fixes are left out (a stop would be scored wrong against them). Sources:
  fce      FCE v2.1 dev + test essays (annotator 0), minus everyday's 318 held-out essays; only FCE train was ever trained on
  wi       W&I+LOCNESS dev (A, B, C, N; annotator 0) = BEA-2019 dev: a benchmark, never trained on (BEA dev stays reported)
  se       the 8 reserved Stack Exchange sites (data/stackexchange-test): edits not in G15's training rows, every fresh-test post out
  se-g15   the same sites' edits that G15 trained on (others' easy-kind fixes): run-ons only. G15 was never adopted, and no
           candidate or reference part (Standard, the MLM, the run-on model, the splice judge, the insert head, the 12B) learned from
           it; kept under its own name so every result can be read without it
  wiki     2024-25 Wikipedia newcomer copyedits (WikiEdits-MultiGEC), not in the fresh test's articles; wiki-g15 as se-g15
  github   GitHub Typo Corpus prose edits (test only, never trained on), minus everyday's repos
  splice   correct twins: sentences of never-edited posts on the reserved sites with ", <pronoun> <word>" (some deliberate
           splices, many subordinate clauses), every fresh-test post and every post behind EV10d's fresh casual lines out
Split into kinds-dev / kinds-test by a hash of the document (essay, post, article); no document or sentence is in both halves, or in
everyday dev/test/heldout.json. Scored as everyday.score: per kind, fixed% - false-alarm% (the twins of that kind).

uv run --no-sync python -m nitpicky_eval.test_everyday_kinds          (self-check, no models)
uv run --extra models python -m nitpicky_eval.everyday_kinds build    -> data/kinds/{dev,test}.jsonl (prints counts and the test SHA)
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .everyday import detok, fce_essay_ids, half_of, key, kind as everyday_kind, overlap, sha256

OUT = Path("data/kinds")
SRC = OUT / "sources"
# closed-class words: determiners, prepositions, pronouns, conjunctions, auxiliaries and modals, "to", "not", "there"
SMALL = frozenset("""a an the this that these those my your his her its our their some any no every each all both either neither
another such what which whose to of in on at for from with by about into onto over under after before through during without within
between against among around across along up down off out than and or but nor so yet if because whether as while when where
although though since unless until i me you he him she it we us they them myself yourself himself herself itself ourselves
themselves is am are was were be been being have has had do does did will would shall should can could may might must not there
""".split())
STOP = re.compile(r"[.?!]$")


norm_word = lambda w: w.lower().rstrip(",.;:!?")


ABBR = frozenset("mr mrs ms dr jr sr st vs etc inc ltd co corp no fig approx dept est govt jan feb mar apr jun jul aug sep sept oct nov dec".split())


def runon(a, b):
    """a -> b (two words each, the same but for marks and case) is one run-on split: "x, y" or "x y" -> "x. Y" (or ? !); never an
    abbreviation's stop ("e.g Web", "Mr Smith", "D Smith")."""
    stem = a[0][:-1] if a[0].endswith(",") else a[0]
    if "." in stem or stem.lower().strip("(") in ABBR or len(stem.strip("(")) == 1 and stem != "I":
        return False
    return (STOP.search(b[0]) is not None and b[0][:-1] == stem and re.search(r"\w$", stem) is not None
            and (b[1] == a[1][:1].upper() + a[1][1:] if a[1][:1].islower() else b[1] == a[1] and a[1][:1].isupper()))


def items_of(src, tgt):
    """[(kind, text)]: each missing small word or run-on split that tgt fixes in src, put back, every other edit of tgt kept.
    Words are aligned ignoring case and end marks, so a split ("school, it" -> "school. It") sits inside an aligned stretch."""
    a, b = src.split(), tgt.split()
    out = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, [norm_word(w) for w in a], [norm_word(w) for w in b], autojunk=False).get_opcodes():
        if tag == "insert" and j2 - j1 == 1 and re.fullmatch(r"[A-Za-z]+", b[j1]) and (b[j1].lower() in SMALL or b[j1] == "I"):
            # a sentence-start word gives its capital to the inserted one ("Library is" -> "The library is"): put both back
            start = j1 == 0 and i1 < len(a) and j2 < len(b) and b[j2] != a[i1] and b[j2].lower() == a[i1].lower()
            out.append(("missing", " ".join(b[:j1] + (a[i1:i1 + 1] if start else b[j2:j2 + 1]) + b[j2 + 1:])))
        elif tag == "equal":
            for p in range(i2 - i1 - 1):
                q, r = i1 + p, j1 + p
                if a[q] != b[r] and runon(a[q:q + 2], b[r:r + 2]) and (p + 2 < i2 - i1 or j2 < len(b) or len(b) > r + 2):
                    out.append(("runon", " ".join(b[:r] + a[q:q + 2] + b[r + 2:])))
    return out


def rule(gain, n, m, b, c, b2, c2, floor=1.0):
    """(passes, gain, bar) for a kind's score gain over the reference (points). b/c: error items the candidate newly fixes / loses;
    b2/c2: twins it newly changes / restores. The bar is two standard errors of a paired difference with no real effect (each
    discordant item a coin flip: var = 100^2 ((b+c)/n^2 + (b2+c2)/m^2)), and never under `floor` points."""
    bar = max(floor, 2 * 100 * ((b + c) / n ** 2 + (b2 + c2) / m ** 2) ** 0.5)
    return gain >= bar, gain, bar


# --- sources ---------------------------------------------------------------------------------------------------------------------

FCE_M2 = Path("data/everyday/sources/fce/fce/m2")
WI_M2 = Path("data/wi_locness/wi+locness/m2")
SE = Path("data/stackexchange-test")


def m2_pairs(path, prefix):
    """(source, corrected, doc) per M2 sentence with annotator 0's edits, detokenized; doc = the essay (from the JSON)."""
    essay = fce_essay_ids(path)
    for n, block in enumerate(path.read_text(encoding="utf-8").strip().split("\n\n")):
        lines = block.split("\n")
        toks = lines[0][2:].split()
        edits = [l[2:].split("|||") for l in lines[1:]]
        edits = [e for e in edits if e[1] != "noop" and e[5] == "0"]
        if not edits or essay[n] is None:
            continue
        fixed = list(toks)
        for e in sorted(edits, key=lambda e: -int(e[0].split()[0])):
            lo, hi = map(int, e[0].split())
            fixed[lo:hi] = e[2].split()
        yield detok(" ".join(toks)), detok(" ".join(fixed)), f"{prefix}:{essay[n]}"


def se_pairs():
    """The reserved sites' sentence edits (stackedits.site_pairs, with G15's held-back keys so the pairs are G15's), minus G15's
    training rows and the fresh test's posts. Cached per site in data/kinds/sources/se-pairs.<site>.jsonl (resumable; a site's
    pairs are deduplicated against the earlier sites', as G15 read them)."""
    from nitpicky_data.g15 import EASY_KINDS
    from nitpicky_data.open_set import test_sentences
    from nitpicky_data.stackedits import site_pairs
    from .fresh_test import kind
    test = [json.loads(l) for l in Path("data/fresh-test.jsonl").read_text(encoding="utf-8").splitlines()]
    docs, held, rows, seen = {r["doc"] for r in test}, None, [], set()
    SRC.mkdir(parents=True, exist_ok=True)
    for site in sorted(SE.glob("*.PostHistory.xml")):
        path = SRC / f"se-pairs.{site.name.split('.')[0]}.jsonl"
        if not path.exists():
            held = held or test_sentences() | {key(r["wrong"]) for r in test} | {key(r["right"]) for r in test}
            found = site_pairs(site, held, seen)
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in found), encoding="utf-8")
            print(site.name, len(found), flush=True)
        found = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        seen |= {key(r["input"]) for r in found}
        rows += [{**r, "g15": (r["by_other"] or r["says_fix"]) and kind(r["input"], r["target"]) in EASY_KINDS} for r in found
                 if r["doc"] not in docs]
    return rows


def wiki_pairs():
    """WikiEdits-MultiGEC sentence edits as fresh_test/g15 cut them, minus the fresh test's articles and G15's training rows."""
    from nitpicky_data.g15 import EASY_KINDS
    from nitpicky_data.open_set import test_sentences
    from nitpicky_data.rewrite_set import SENTENCE_BREAK
    from nitpicky_data.wiked import usable
    from .fresh_test import kind
    test = [json.loads(l) for l in Path("data/fresh-test.jsonl").read_text(encoding="utf-8").splitlines()]
    docs, held = {r["doc"] for r in test}, test_sentences() | {key(r["wrong"]) for r in test} | {key(r["right"]) for r in test}
    for n, line in enumerate(Path("data/wikiedits-multigec/english.jsonl").read_text(encoding="utf-8").splitlines()):
        if f"wikiedits-{n}" in docs:
            continue
        r = json.loads(line)
        a, b = SENTENCE_BREAK.split(" ".join(r["text"].split())), SENTENCE_BREAK.split(" ".join(r["correction"].split()))
        for t, x1, x2, y1, y2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if t == "replace" and x2 - x1 <= 2 and y2 - y1 <= 2:
                s, g = " ".join(a[x1:x2]), " ".join(b[y1:y2])
                if s != g and key(s) not in held and usable(s, g):
                    yield s, g, f"wikiedits-{n}", kind(s, g) in EASY_KINDS  # G15 trained on every easy-kind pair


def github_pairs():
    """GitHub Typo Corpus prose edits in English (test only, never trained on), minus everyday's 600 repos; doc = the repo."""
    import gzip
    from .github_typo import CORPUS, MARKUP, PROSE_FILES
    repos = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["repos"])
    with gzip.open(CORPUS, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            for e in c["edits"] if c["repo"] not in repos else ():
                if e["tgt"].get("lang") == "eng" and PROSE_FILES.search(e["tgt"]["path"]):
                    yield " ".join(MARKUP.sub("", e["src"]["text"]).split()), " ".join(MARKUP.sub("", e["tgt"]["text"]).split()), c["repo"]


PRONOUN = re.compile(r"\w, (?:i|you|he|she|it|we|they|this|that|there|it's|i'm|you're|we're|they're|that's|there's|he's|she's) \w")


def splice_twins():
    """(sentence, doc): never-edited posts of the reserved sites (splice_data.unedited_posts' rule), with ", <pronoun> <word>" between
    two parts of 3+ words, no quotes; fresh-test posts and every post holding one of EV10d's fresh casual lines out."""
    import xml.etree.ElementTree as ET
    from nitpicky_data.rewrite_set import SENTENCE_BREAK
    from nitpicky_data.stackedits import prose
    test = {json.loads(l)["doc"] for l in Path("data/fresh-test.jsonl").read_text(encoding="utf-8").splitlines()}
    fresh = {key(l) for l in Path("data/splice/fresh-casual.txt").read_text(encoding="utf-8").splitlines()}
    rows = []
    for site in sorted(SE.glob("*.PostHistory.xml")):
        name = site.name.split(".")[0]
        path = SRC / f"splice-twins.{name}.jsonl"
        if not path.exists():
            out, bodies = [], {}
            for _, row in ET.iterparse(site):
                if row.tag == "row" and row.get("PostHistoryTypeId") in ("2", "5", "8") and row.get("Text"):
                    bodies.setdefault(row.get("PostId"), []).append(row.get("Text"))
                row.clear()
            for post, texts in bodies.items():
                if len(texts) != 1 or f"se-{name}-{post}" in test:
                    continue
                sents = [s for para in prose(texts[0]) for s in SENTENCE_BREAK.split(para)]
                if any(key(s) in fresh for s in sents):
                    continue
                for s in sents:
                    m = PRONOUN.search(s)
                    if (m and s.isascii() and 6 <= len(s.split()) <= 35 and s[:1].isupper() and s[-1:] in ".?!" and "http" not in s
                            and not re.search(r"[\"']\W|\W[\"']|^[\"']", s) and len(s[:m.start() + 1].split()) >= 3
                            and len(s[m.start() + 3:].split()) >= 3):
                        out.append({"text": s, "doc": f"se-{name}-{post}"})
            print(site.name, len(out), flush=True)
            SRC.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        rows += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    return rows


# --- build -----------------------------------------------------------------------------------------------------------------------

SPLICE_PER_HALF = 150
CAP = {("se", "missing"): 400, ("github", "missing"): 200}  # per half: missing words are plentiful there; the rest is kept whole


def errant_ok(ann, k, text, fixed):
    """ERRANT's view of the one error: a single M:* (not punctuation) edit, or only punctuation and case edits."""
    edits = ann.annotate(ann.parse(text, True), ann.parse(fixed, True))
    types = [e.type for e in edits]
    if k == "missing":
        return len(types) == 1 and types[0].startswith("M:") and types[0] != "M:PUNCT"
    return 1 <= len(types) <= 2 and set(types) <= {"R:PUNCT", "M:PUNCT", "R:ORTH", "R:OTHER"}


def build():
    from .grammar import annotator
    ann, rng = annotator(), random.Random(2711)
    held = json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))
    fce_out, everyday_keys = set(held["fce_essays"]), set(held["keys"])
    pairs = []  # (source, text, fixed, doc, kinds allowed)
    for split in ("dev", "test"):
        pairs += [("fce", s, t, d, ("missing", "runon")) for s, t, d in m2_pairs(FCE_M2 / f"fce.{split}.gold.bea19.m2", "fce") if d not in fce_out]
    for part in "ABCN":
        pairs += [("wi", s, t, d, ("missing", "runon")) for s, t, d in m2_pairs(WI_M2 / f"{part}.dev.gold.bea19.m2", "wi")]
    # G15's rows (a model never adopted; no candidate or reference part learned from it) give run-ons only, under their own name
    pairs += [("se-g15", r["input"], r["target"], r["doc"], ("runon",)) if r["g15"] else ("se", r["input"], r["target"], r["doc"], ("missing", "runon"))
              for r in se_pairs()]
    pairs += [("wiki-g15", s, t, d, ("runon",)) if g15 else ("wiki", s, t, d, ("missing", "runon")) for s, t, d, g15 in wiki_pairs()]
    pairs += [("github", s, t, f"github:{d}", ("missing", "runon")) for s, t, d in github_pairs()]
    found, why = [], Counter()
    for source, src, tgt, doc, allowed in pairs:
        got = [(k, x) for k, x in items_of(src, tgt) if k in allowed]
        rng.shuffle(got)
        for k, text in [x for x in (next((x for x in got if x[0] == k), None) for k in allowed) if x]:  # one of each kind a sentence
            if not (text.isascii() and tgt.isascii() and 6 <= len(text.split()) <= 50):
                why["length/ascii"] += 1
            elif key(text) in everyday_keys or key(tgt) in everyday_keys:
                why["in everyday"] += 1
            elif everyday_kind(text, tgt) != k:
                why["everyday.kind disagrees"] += 1
            elif not errant_ok(ann, k, text, tgt):
                why["ERRANT disagrees"] += 1
            else:
                found.append({"source": source, "kind": k, "text": text, "fixed": tgt, "doc": doc})
    print("dropped:", dict(why), "| found:", dict(Counter((r["source"], r["kind"]) for r in found)))
    halves, seen, texts = {"dev": [], "test": []}, {"dev": set(), "test": set()}, {"dev": set(), "test": set()}
    taken = Counter()
    rng.shuffle(found)
    for n, r in enumerate(found):
        h = half_of(r["doc"])
        if r["text"] in texts[h] or taken[h, r["source"], r["kind"]] >= CAP.get((r["source"], r["kind"]), 10 ** 9):
            continue
        taken[h, r["source"], r["kind"]] += 1
        r["id"] = f"{r['source']}-{r['kind']}-{n}"
        halves[h].append(r)
        texts[h].add(r["text"])
        seen[h] |= {key(r["text"]), key(r["fixed"])}
        if r["fixed"] not in texts[h]:  # one twin per corrected sentence
            texts[h].add(r["fixed"])
            halves[h].append({**r, "id": r["id"] + "-ok", "text": r["fixed"]})
    twins = splice_twins()
    rng.shuffle(twins)
    taken = Counter()
    for n, t in enumerate(twins):
        h = half_of(t["doc"])
        if taken[h] < SPLICE_PER_HALF and key(t["text"]) not in everyday_keys and key(t["text"]) not in seen[h]:
            taken[h] += 1
            seen[h].add(key(t["text"]))
            halves[h].append({"id": f"se-splice-{n}", "source": "se-splice", "kind": "runon", "style": "splice", "text": t["text"],
                              "fixed": t["text"], "doc": t["doc"]})
    clash = {r["id"].removesuffix("-ok") for r in halves["test"] if key(r["text"]) in seen["dev"] or key(r["fixed"]) in seen["dev"]}
    halves["test"] = [r for r in halves["test"] if r["id"].removesuffix("-ok") not in clash]
    print(f"{len(clash)} test items (with their twins) dropped: their sentence is also in dev")
    leaked = overlap(halves["dev"], halves["test"])
    assert not leaked, {k: v[:5] for k, v in leaked.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    for h, rows in halves.items():
        (OUT / f"{h}.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
        errs = Counter((r["source"], r["kind"]) for r in rows if r["text"] != r["fixed"])
        tw = Counter(r["kind"] for r in rows if r["text"] == r["fixed"])
        print(f"{h}: {dict(sorted(errs.items()))}; twins {dict(tw)} (splice {taken[h]}); docs {len({r['doc'] for r in rows})}")
    print("no document or sentence in both halves")
    print("kinds-test SHA-256:", sha256(OUT / "test.jsonl"))


# --- the passes: Standard (built CLI), then everyday_mlm / everyday_commas / the 12B on these sets by name ---------------------------

TEST_SHA = "96fc6a011b099df599ccaa9cb91e594805c41b474c938af610a16bebc65915d4"
EVERYDAY_TEST = Path("data/everyday/test.jsonl")


def rows_of(name):
    """kinds-dev, kinds-test (hash checked), or test = the everyday test half (hash checked; read only for EV12's one look)."""
    from .everyday import TEST_SHA as EVERYDAY_SHA
    path = EVERYDAY_TEST if name == "test" else OUT / f"{name.removeprefix('kinds-')}.jsonl"
    if name in ("test", "kinds-test"):
        assert sha256(path) == (EVERYDAY_SHA if name == "test" else TEST_SHA), f"{path} changed"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def std_path(name):
    return Path("runs/everyday-mlm.test-standard.json") if name == "test" else Path(f"runs/kinds-cli.{name}.json")


def pairs_of(name):
    """[(text, Standard's output)] in row order (everyday_mlm.pairs for these sets)."""
    std = json.loads(std_path(name).read_text(encoding="utf-8"))
    return [(r["text"], std[r["id"]]) for r in rows_of(name)]


def standard(name, part):
    """Standard through the built engine CLI (as EV8's test half), slice "k/n" of the set's rows, merged into runs/kinds-cli.<name>.json."""
    from nitpicky_model.rust_engine import CLI as BUILT
    from .everyday import extension_outputs
    rs, (k, n) = rows_of(name), map(int, part.split("/"))
    lo, hi = len(rs) * k // n, len(rs) * (k + 1) // n
    outs, _, provenance = extension_outputs([r["text"] for r in rs[lo:hi]], cli=BUILT)
    path = std_path(name)
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    got.update({r["id"]: o for r, o in zip(rs[lo:hi], outs)})
    path.write_text(json.dumps(got), encoding="utf-8")
    side = Path(f"runs/kinds-cli.{name}.provenance.json")  # everyday_mlm's cache headers record it
    seen = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
    side.write_text(json.dumps({**seen, f"{lo}-{hi}": {k: provenance[k] for k in ("binary_sha256", "commit")}}), encoding="utf-8")
    print(f"{name} rows {lo}-{hi}: Standard done ({provenance['commit'][:7]}, {provenance['binary_sha256'][:8]}); {len(got)} of {len(rs)}")


C2 = {"head": True, "t_head": 0.4, "head_mlm": 0.9}                                      # EV11b laptop
C3 = {**C2, "mw": True, "p_prior": 0.005, "p_mlm": 0.3, "d_mw": None, "agree12b": True}  # EV11b desktop (EV11's 12B-agree path)
CANDIDATES = {"C1 EV10d": (True, {}), "C2 EV11b laptop": (False, C2), "C3 EV11b desktop": (False, C3),
              "C4 EV10d + EV11b laptop": (True, C2), "C5 EV10d + EV11b desktop": (True, C3)}
JUDGED = {"C1 EV10d": ("runon",), "C2 EV11b laptop": ("missing",), "C3 EV11b desktop": ("missing",),
          "C4 EV10d + EV11b laptop": ("runon", "missing"), "C5 EV10d + EV11b desktop": ("runon", "missing")}


def twelve_jobs(name):
    """The texts (sources) where C3's 12B-agree path could fire: some gap passes its prior and MLM gates without the 12B."""
    from . import everyday_mlm as mlm
    k, gaps = {**mlm.DEFAULT, **mlm.CHOSEN, **C3, "agree12b": False}, mlm.gaps_of(name)
    return list(dict.fromkeys(src for src, std in mlm.pairs(name) if any(mlm.gap_choice(g, k) for g in gaps[mlm.key(src, std)])))


def run_12b(name, lo, hi):
    from .everyday_12b import run
    run(lo, hi, twelve_jobs(name), f"runs/kinds-12b.{name}")


def comma_cache(name):
    return Path(f"runs/kinds-commas.{name}.json")


def commas_after(name, knobs, limit=None):
    """[(src, out)]: everyday_commas CHOSEN_D on the tier's outputs at knobs. Spots come from everyday_commas' cache of the set where it
    has the text, else are found and judged now (cached in runs/kinds-commas.<name>.json; with limit, stop after that many seconds)."""
    import time
    from . import everyday_commas as cm
    from . import everyday_mlm as mlm
    ref = mlm.outputs(name, {**mlm.DEFAULT, **mlm.CHOSEN, **knobs})
    have = cm.props_of(name) if cm.cache(name).exists() else {}
    path = comma_cache(name)
    mine = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo, t0 = [o for o in dict.fromkeys(o for _, o in ref) if o not in have and o not in mine], time.time()
    if todo:
        new = {}
        for o in todo:
            new[o] = cm.propose(o)
            if limit and time.time() - t0 > float(limit):
                break
        for o, got in cm.judged(new).items():
            for s in new[o]:
                if str(s["k"]) in got:
                    s["judge"], s["par"], s["cut_min"] = got[str(s["k"])]
        mine.update(new)
        path.write_text(json.dumps(mine), encoding="utf-8")
        left = len(todo) - len(new)
        print(f"{name}: {len(new)} texts' comma spots found in {time.time() - t0:.0f} s; {left} left")
        if left:
            return None
    props = {**have, **mine}
    return [(src, cm.apply_decisions(o, props[o], cm.CHOSEN_D)) for src, o in ref]


def outputs(name, cand):
    from . import everyday_mlm as mlm
    commas, knobs = CANDIDATES[cand] if cand in CANDIDATES else (False, {})
    return commas_after(name, knobs) if commas else mlm.outputs(name, {**mlm.DEFAULT, **mlm.CHOSEN, **knobs})


def kind_table(rs, ref, out, kind):
    """(reference score, candidate score, n, m, b, c, b2, c2) for one kind, as everyday.score counts it."""
    from .everyday import norm
    from .github_typo import verdict
    errs = [r for r in rs if r["kind"] == kind and r["text"] != r["fixed"]]
    twins = [r for r in rs if r["kind"] == kind and r["text"] == r["fixed"]]
    fx = lambda o, r: verdict(o[r["id"]], r["text"], r["fixed"]) == "fixed"
    ch = lambda o, r: norm(o[r["id"]]) != norm(r["text"])
    n, m = len(errs), len(twins)
    sc = lambda o: 100 * sum(fx(o, r) for r in errs) / n - 100 * sum(ch(o, r) for r in twins) / m
    b, c = sum(fx(out, r) and not fx(ref, r) for r in errs), sum(fx(ref, r) and not fx(out, r) for r in errs)
    b2, c2 = sum(ch(out, r) and not ch(ref, r) for r in twins), sum(ch(ref, r) and not ch(out, r) for r in twins)
    return sc(ref), sc(out), n, m, b, c, b2, c2


def by_source(rs, o, kind):
    from .everyday import score
    return {s: round(score(o, [r for r in rs if r["source"] == s and r["kind"] == kind])["kinds"][kind]["fixed"], 1)
            for s in sorted({r["source"] for r in rs if r["kind"] == kind and r["text"] != r["fixed"]})}


def judge(name="kinds-dev", only=None):
    """Every candidate (or `only`) against the reference on a kinds half: per-kind scores, discordant counts and the frozen bar."""
    rs = rows_of(name)
    ref = {r["id"]: o for r, (_, o) in zip(rs, outputs(name, "reference"))}
    report = {}
    for cand in [only] if only else CANDIDATES:
        got = outputs(name, cand)
        if got is None:
            print(f"{cand}: comma spots still being found; run again")
            return
        out = {r["id"]: o for r, (_, o) in zip(rs, got)}
        line = {}
        for kind in ("runon", "missing"):
            a, b_, n, m, b, c, b2, c2 = kind_table(rs, ref, out, kind)
            ok, gain, bar = rule(b_ - a, n, m, b, c, b2, c2)
            line[kind] = {"ref": a, "cand": b_, "gain": gain, "bar": bar, "pass": ok, "b": b, "c": c, "b2": b2, "c2": c2,
                          "fixed_by_source": by_source(rs, out, kind), "ref_fixed_by_source": by_source(rs, ref, kind)}
            print(f"{cand:<26} {kind:<8} ref {a:6.2f} -> {b_:6.2f}  gain {gain:+.2f}  bar {bar:.2f}  {'PASS' if ok else 'fail'}  "
                  f"(items +{b}/-{c}, twins changed +{b2}/-{c2})", flush=True)
        report[cand] = line
    Path(f"runs/kinds-judge.{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def side(cand):
    """The no-damage checks: everyday dev (>= 48.01), BEA dev (>= 55.56), CoNLL (>= 58.70), fiction and casual (<= 4.00 / 4.85
    default, <= 10 opt-in), from the sets' cached passes."""
    from . import everyday_mlm as mlm
    from .everyday import score
    from .everyday_12b import bench_score
    rs = mlm.rows()
    got = {"dev": score({r["id"]: o for r, (_, o) in zip(rs, outputs("dev", cand))}, rs)["score"]}
    for b in mlm.BENCHES:
        ps = outputs(b, cand)
        got[b] = bench_score(b, [s for s, _ in ps], [o for _, o in ps], {})
    floors = got["dev"] >= 48.01 and got["bea19-dev"] >= 55.56 and got["conll14"] >= 58.70
    got["verdict"] = ("default" if floors and got["voice"] <= 4.00 and got["casual"] <= 4.85 else
                      "opt-in" if floors and got["voice"] <= 10 and got["casual"] <= 10 else "fails")
    print(cand, {k: round(v, 2) if isinstance(v, float) else v for k, v in got.items()}, flush=True)
    return got


def everyday_test(*cands):
    """The everyday test half, ONCE, for the candidates that passed kinds-dev (hash checked in rows_of): each must stay >= 48.46 (EV8's
    48.76 - 0.3); the reference under today's code is printed beside it. The passes (MLM, gaps, head, 12B) are cached first."""
    from .everyday import score
    rs = rows_of("test")
    ref = score({r["id"]: o for r, (_, o) in zip(rs, outputs("test", "reference"))}, rs)["score"]
    print(f"everyday test: reference (fixed code) {ref:.2f}; EV8 recorded 48.76; the frozen floor is 48.46")
    out = {"reference": ref}
    for cand in cands:
        got = score({r["id"]: o for r, (_, o) in zip(rs, outputs("test", cand))}, rs)
        out[cand] = got["score"]
        print(f"everyday test: {cand}: {ref:.2f} -> {got['score']:.2f} ({got['score'] - ref:+.2f}; floor 48.46) "
              f"{'PASS' if got['score'] >= 48.46 else 'FAIL'} | missing fixed {got['kinds']['missing']['fixed']:.1f}, "
              f"runon fixed {got['kinds']['runon']['fixed']:.1f}, false alarms {got['false_alarm']:.1f}")
    Path("runs/kinds-everyday-test.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"build": build, "standard": standard, "run12b": run_12b, "commas": lambda name, *k: commas_after(name, CANDIDATES[" ".join(k)][1] if k else {}, 540),
     "judge": lambda name, *c: judge(name, " ".join(c) or None), "side": lambda *c: side(" ".join(c)), "test": lambda *c: everyday_test(*" ".join(c).split(","))}[cmd](*args)
