"""Everyday mistakes test set: real human mistakes in casual text, by kind, each with its
correct twin, split into dev (for tuning) and test (scored once per adoption decision; never tuned on) by a hash of each item's group:
the correct word for word-list items (a misspelling stays in one half too), the essay for FCE, the repo for GitHub, the document for
the casual twins. build asserts that no word, misspelling, essay, repo or sentence (text or fix, letters and digits only) is in
both halves; a test item whose sentence is also in dev is dropped with its twin (none).

Each row is {id, source, kind, text, fixed}; a correct twin has text == fixed (id ending "-ok"). Kinds: spelling (a word not in
SCOWL US/GB large), realword (a real word for another), capital, missing (one or two words left out), runon, other.
Sources:
  owner        eval_sets/everyday_owner.jsonl, our sentences, hand-labelled, plus correct twins (rare real
               words, slang, handles, links, all-lowercase chat); dev only
  github-typo  GitHub Typo Corpus prose (data/github-typo/prose.jsonl; test-only corpus, never trained on)
  fce          FCE v2.1 (BEA-2019) learner sentences whose only edits are one of our kinds
  toefl-spell, birkbeck, wikipedia, kaggle
               human misspellings from word lists (TOEFL-Spell's type M, Birkbeck missp.dat, Wikipedia's list for machines, Kaggle
               fazilbtopal/misspelled-words), each swapped for its correct word in a casual sentence: Tatoeba, native speakers,
               added 2022 or later and never edited (nitpicky_data.sources.tatoeba trains only on 2010-2021), and the sentence is the
               twin. Never an invented misspelling. Kaggle's list merges Mitton's four lists, so it keeps only pairs the others lack.
  casual twins (correct, no mistake): all-lowercase lines, links and slang from UD EWT and GUM (the casual style set's sources,
               minus its own lines), and people's @handles and inline code from GitHub Typo Corpus prose lines; as written, so some
               hold the writer's own slips
HF torinriley/spell-correction is downloaded but not used here: its misspellings are machine-made (training only).
Training data must exclude data/everyday/heldout.json: every dev/test word pair, misspelling, id, Tatoeba sentence id and text key.

Downloads are untrusted data, so build runs isolated (-I, the repo root put on the path by hand):
uv run python -m nitpicky_eval.everyday selftest
uv run python -I -c "import sys,runpy; sys.path.insert(0,'.'); runpy.run_module('nitpicky_eval.everyday',run_name='__main__')" build
                                                        -> data/everyday/{dev,test}.jsonl, heldout.json (prints counts and the test SHA-256)
uv run python -m nitpicky_eval.everyday baseline   -> runs/everyday-baseline.json (Standard, as the extension runs it, on dev)
"""
import bz2
import csv
import gzip
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

KINDS = ("spelling", "realword", "capital", "missing", "runon", "other")
OUT = Path("data/everyday")
SRC = OUT / "sources"
OWNER = Path("eval_sets/everyday_owner.jsonl")
PER_HALF = {"github-typo": 250, "toefl-spell": 150, "birkbeck": 150, "wikipedia": 150, "kaggle": 100}  # error items per half
FCE_PER_KIND = 50  # per half
TWIN_CAP = {"lowercase": 120, "url": 30, "slang": 30, "handle": 30, "code": 30}  # casual correct twins per half, by style
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
SENTENCE_END = re.compile(r"[.?!](?:\s|$)")
key = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())  # nitpicky_data.open_set.key
norm = lambda s: " ".join(s.split())


def kind(src, tgt):
    """The mistake's kind, from the words that changed."""
    from nitpicky_model.spell import known
    if len(SENTENCE_END.findall(tgt)) > len(SENTENCE_END.findall(src)) and re.search(r"[.?!] [A-Z]", tgt):
        return "runon"
    a, b = src.split(), tgt.split()
    ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    old = " ".join(" ".join(a[i1:i2]) for _, i1, i2, _, _ in ops)
    new = " ".join(" ".join(b[j1:j2]) for _, _, _, j1, j2 in ops)
    if old.lower() == new.lower():
        return "capital"
    if len(ops) == 1 and ops[0][0] == "insert" and re.fullmatch(r"[A-Za-z']+( [A-Za-z']+)?", new):
        return "missing"
    core = lambda s: re.sub(r"^\W+|\W+$", "", s)
    if len(ops) == 1 and ops[0][0] == "replace" and len(old.split()) == 1 and re.sub(r"[\w']", "", old) == re.sub(r"[\w' ]", "", new):
        w, words = core(old), re.findall(r"[A-Za-z']+", new)
        if len(words) > 1 and w.lower() in (x.lower() for x in words):
            return "missing"  # "Light lunch" -> "A light lunch"
        if not re.fullmatch(r"[A-Za-z']+", w) or not all(known(x) for x in words):
            return "other"
        if len(words) > 1:
            return "spelling" if "".join(words).lower() == w.lower() else "other"  # "alot" -> "a lot"
        lw, ln = w.lower(), words[0].lower()
        if (lw.replace("'", "") == ln.replace("'", "") or ln in (lw + "'s", lw + "'")) and lw not in ("its", "it's"):
            return "spelling"  # an apostrophe left out or put in: "accountant office", "dont"
        return "realword" if known(w) else "spelling"
    return "other"


def score(outputs, rows):
    """outputs {id: text} -> per kind {fixed, partly, wrong, missed} (github_typo's verdict), false alarms (a twin changed), and
    score = fixed% - false-alarm%, over all rows and per kind ("kinds"); wrong% beside it."""
    from .github_typo import verdict
    per_kind = {k: dict.fromkeys(("fixed", "partly", "wrong", "missed"), 0) for k in KINDS}
    alarms, twins = Counter(), Counter()
    for r in rows:
        out = outputs[r["id"]]
        if r["text"] == r["fixed"]:
            twins[r["kind"]] += 1
            alarms[r["kind"]] += norm(out) != norm(r["text"])
        else:
            per_kind[r["kind"]][verdict(out, r["text"], r["fixed"])] += 1
    pct = lambda a, b: 100 * a / b if b else 0.0
    kinds = {k: {"n": sum(v.values()), "twins": twins[k], "fixed": pct(v["fixed"], sum(v.values())), "wrong": pct(v["wrong"], sum(v.values())),
                 "false_alarm": pct(alarms[k], twins[k])} for k, v in per_kind.items()}
    n = sum(sum(v.values()) for v in per_kind.values())
    fixed, fa = pct(sum(v["fixed"] for v in per_kind.values()), n), pct(sum(alarms.values()), sum(twins.values()))
    return {"per_kind": per_kind, "kinds": kinds, "n": n, "twins": sum(twins.values()), "fixed": fixed,
            "wrong": pct(sum(v["wrong"] for v in per_kind.values()), n), "false_alarm": fa, "score": fixed - fa}


def overlap(dev, test):
    """What both halves share: correct words and misspellings of word-list items, FCE essays, GitHub repos, and sentences (the
    text or fix, letters and digits only). Must be {}."""
    fields = {"word": lambda r: r.get("pair", [None, None])[1], "misspelling": lambda r: r.get("pair", [None])[0],
              "doc": lambda r: r.get("doc"), "repo": lambda r: r.get("repo")}
    keys = lambda rows: {key(r[f]) for r in rows for f in ("text", "fixed") if f in r} - {""}
    out = {"key": sorted(keys(dev) & keys(test))} if keys(dev) & keys(test) else {}
    for name, get in fields.items():
        both = ({get(r) for r in dev} & {get(r) for r in test}) - {None}
        if both:
            out[name] = sorted(both)
    return out


def selftest():
    rows = [
        {"id": "s", "kind": "spelling", "text": "I dotn know.", "fixed": "I don't know."},
        {"id": "r", "kind": "realword", "text": "How are you dong?", "fixed": "How are you doing?"},
        {"id": "c", "kind": "capital", "text": "Yes. i know.", "fixed": "Yes. I know."},
        {"id": "m", "kind": "missing", "text": "We don't our model.", "fixed": "We don't want our model."},
        {"id": "u", "kind": "runon", "text": "I'm home please call me.", "fixed": "I'm home. Please call me."},
        {"id": "o", "kind": "other", "text": "Is him fine?", "fixed": "Is he fine?"},
    ]
    assert [kind(r["text"], r["fixed"]) for r in rows[:5]] == [r["kind"] for r in rows[:5]]
    rows += [{**r, "id": r["id"] + "-ok", "text": r["fixed"]} for r in rows]
    outputs = {"s": "I don't know.", "r": "How are you dong?", "c": "Yes. I  know.", "m": "We don't the model.",
               "u": "I'm home. please call me.", "o": "Is he fine?!",
               **{r["id"]: r["text"] for r in rows if r["id"].endswith("-ok")}, "m-ok": "We don't want the model."}
    got = score(outputs, rows)
    k = got["per_kind"]
    assert k["spelling"] == {"fixed": 1, "partly": 0, "wrong": 0, "missed": 0}, k["spelling"]
    assert k["realword"]["missed"] == 1 and k["capital"]["fixed"] == 1, k  # spacing differences don't count
    assert k["missing"]["wrong"] == 1 and k["runon"]["partly"] == 1 and k["other"]["partly"] == 1, k
    assert got["false_alarm"] == 100 / 6 and got["fixed"] == 200 / 6, got
    assert abs(got["score"] - 100 / 6) < 1e-9 and got["kinds"]["missing"]["false_alarm"] == 100, got
    assert got["wrong"] == 100 / 6 and got["kinds"]["missing"]["wrong"] == 100, got
    # a replace that adds a word is a missing word; an apostrophe left out is a spelling slip; a word run together stays spelling
    for src, tgt, want in (("Light lunch will be provided.", "A light lunch will be provided.", "missing"),
                           ("Library is very important in our daily life.", "The library is very important in our daily life.", "missing"),
                           ("I work in an accountant office.", "I work in an accountant's office.", "spelling"),
                           ("I like it alot.", "I like it a lot.", "spelling"), ("Its fine.", "It's fine.", "realword")):
        assert kind(src, tgt) == want, (src, kind(src, tgt))
    # no correct word, misspelling, essay or repo in both halves
    dev = [{"pair": ["becuase", "because"]}, {"doc": "fce:1"}, {"repo": "a/b"}]
    assert overlap(dev, [{"pair": ["x", "y"]}, {"doc": "fce:2"}, {"repo": "c/d"}]) == {}
    assert overlap(dev, [{"pair": ["becuz", "because"]}, {"pair": ["becuase", "be"]}, {"doc": "fce:1"}, {"repo": "a/b"}]) == {
        "word": ["because"], "misspelling": ["becuase"], "doc": ["fce:1"], "repo": ["a/b"]}
    # nor the same sentence (letters and digits, any case), as text or as fix
    assert overlap([{"text": "Thank you for your letter.", "fixed": "Thank you for your letter."}],
                   [{"text": "thank you for you're letter", "fixed": "THANK YOU FOR YOUR LETTER!"}]) == {"key": ["thankyouforyourletter"]}
    print("selftest ok")


# --- build ---------------------------------------------------------------------------------------------------------------------

def word_lists():
    """{source: [(misspelling, correct)]}, as the files give them."""
    toefl = [(r["Misspelling"], r["Correction"]) for r in csv.DictReader(open(SRC / "toefl-spell/Annotations.tsv", encoding="utf-8"),
                                                                          delimiter="\t") if r["Type"] == "M"]
    birkbeck, right = [], None
    for line in (SRC / "birkbeck/missp.dat").read_text(encoding="latin-1").splitlines():
        right = line[1:].strip() if line.startswith("$") else right
        if not line.startswith("$") and line.strip():
            birkbeck.append((line.strip(), right))
    wiki = [tuple(x.strip() for x in line.split("->")) for line in Path("data/wiki-misspellings/for_machines.txt").read_text(encoding="utf-8").splitlines()
            if "->" in line and "," not in line]
    kaggle = [(r["input"], r["label"]) for r in csv.DictReader(open(SRC / "kaggle-misspelled-words/misspelled.csv", encoding="utf-8"))]
    return {"toefl-spell": toefl, "birkbeck": birkbeck, "wikipedia": wiki, "kaggle": kaggle}


def usable_pair(wrong, right, both):
    """Lowercase single words, at most two edits apart (swaps count one), the correct word in the dictionary; a real-word slip only
    when the slip is in both SCOWL US and GB (so 'color' for 'colour' is no mistake)."""
    from rapidfuzz.distance import DamerauLevenshtein

    from nitpicky_model.spell import known
    return (WORD.fullmatch(wrong) and WORD.fullmatch(right) and wrong != right and DamerauLevenshtein.distance(wrong, right) <= 2
            and known(right) and (not known(wrong) or wrong in both))


def hosts():
    """Casual sentences never trained on: Tatoeba, self-reported native speakers, added 2022 or later, never edited, 5-20 words, ASCII.
    Yields (sentence id, author, text)."""
    with tarfile.open("data/tatoeba/user_languages.tar.bz2") as tar:
        lines = tar.extractfile(tar.getmembers()[0]).read().decode("utf-8").split("\n")
    native = {p[2] for p in (l.split("\t") for l in lines) if len(p) >= 3 and p[0] == "eng" and p[1] == "5"}
    with bz2.open("data/tatoeba/eng_sentences_detailed.tsv.bz2", "rt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 6 and p[3] in native and p[4][:4].isdigit() and p[4][:4] >= "2022" and p[4] == p[5]:
                text = norm(p[2])
                if text.isascii() and 5 <= len(text.split()) <= 20:
                    yield p[0], p[3], text


def swapped(rng, pairs, host_list, by_word, used, per_word, n, source):
    """Up to 2n items: each pair's misspelling swapped into an unused host sentence holding the correct word (lowercase, whole word);
    at most two pairs per correct word over all lists (per_word is shared)."""
    items = []
    for wrong, right in pairs:
        if len(items) >= 2 * n:
            break
        free = [h for h in by_word.get(right, ()) if h not in used]
        if not free or per_word[right] >= 2:
            continue
        h = rng.choice(free)
        sid, author, text = host_list[h]
        bad = re.sub(rf"(?<![A-Za-z'-]){re.escape(right)}(?![A-Za-z'-])", wrong, text, count=1)
        used.add(h)
        per_word[right] += 1
        items.append({"id": f"{source}-{len(items)}", "source": source, "kind": kind(bad, text), "text": bad, "fixed": text,
                      "pair": [wrong, right], "host": f"tatoeba-{sid}", "author": author})
    return items


def detok(s):
    """nitpicky_eval.baselines.detok, copied: importing baselines loads nitpicky_model.edits and binds a port."""
    parts = re.split(r'\s*"\s*', s)
    s = "".join(f' "{p}" ' if i % 2 else p for i, p in enumerate(parts)).strip() if len(parts) % 2 else s
    s = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    return re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s).strip()


def fce_essay_ids(m2_path):
    """Each M2 sentence's essay id. The M2 keeps the JSON's essay order, so each sentence is looked for in the current essay's text
    (letters and digits only) from where the last one ended, then in the next essay. None where it can't be placed."""
    essays = [json.loads(l) for l in (m2_path.parent.parent / "json" / m2_path.name.replace(".gold.bea19.m2", ".json")).read_text(encoding="utf-8").splitlines()]
    texts, ids = [key(e["text"]) for e in essays], [e["id"] for e in essays]
    out, i, pos = [], 0, 0
    for block in m2_path.read_text(encoding="utf-8").strip().split("\n\n"):
        k = key(block.split("\n")[0][2:])
        at = texts[i].find(k, pos) if i < len(texts) else -1
        if at < 0 and i + 1 < len(texts) and texts[i + 1].find(k) >= 0:
            i, at = i + 1, texts[i + 1].find(k)
        out.append(ids[i] if at >= 0 and k else None)
        pos = at + len(k) if at >= 0 else pos
    return out


def fce_items(both):
    """FCE sentences whose edits are only one of our kinds: one spelling, case or missing-word edit, or only full stops and capitals
    that split a run-on. Detokenized. A real-word slip only when the slip is in both SCOWL US and GB. doc = the essay's id."""
    out = []
    for path in sorted((SRC / "fce/fce/m2").glob("*.m2")):
        essay = fce_essay_ids(path)
        print(f"{path.name}: {essay.count(None)} of {len(essay)} sentences not placed in an essay (skipped)")
        for n, block in enumerate(path.read_text(encoding="utf-8").strip().split("\n\n")):
            lines = block.split("\n")
            toks = lines[0][2:].split()
            edits = [l[2:].split("|||") for l in lines[1:] if l.split("|||")[1] != "noop"]
            types = {e[1] for e in edits}
            single = len(edits) == 1 and (types <= {"R:SPELL", "R:ORTH"} or next(iter(types)).startswith("M:") and "PUNCT" not in next(iter(types)))
            runon = edits and types <= {"R:PUNCT", "M:PUNCT", "R:ORTH"}
            if not (single or runon) or not 6 <= len(toks) <= 40 or essay[n] is None:
                continue
            fixed = list(toks)
            for e in sorted(edits, key=lambda e: -int(e[0].split()[0])):
                a, b = map(int, e[0].split())
                fixed[a:b] = e[2].split()
            text, right = detok(" ".join(toks)), detok(" ".join(fixed))
            k = kind(text, right)
            if k == "realword" and not {w for w in re.findall(r"[a-z']+", text.lower()) if w not in re.findall(r"[a-z']+", right.lower())} <= both:
                continue  # a US form "fixed" to the British one (colorful -> colourful) is no mistake
            if text.isascii() and right.isascii() and text != right and k != "other" and (k == "runon") == bool(runon and not single):
                out.append({"id": f"fce-{path.stem.split('.')[1]}-{n}", "source": "fce", "kind": k, "text": text, "fixed": right,
                            "doc": f"fce:{essay[n]}"})
    return out


SLANG = re.compile(r"(?<![\w.'])(lol|lmao|omg|btw|idk|tbh|imo|thx|pls|cuz|gonna|wanna|gotta|kinda|sorta|dunno|ya|u|ur|y'all|ain't)(?![\w.'])")
HANDLE = re.compile(r"(?<![\w.@/`'\"])@[A-Za-z][\w-]*(?![\w@/(`-]|\.\w)")
CODE = re.compile(r"`[^`\s][^`]*`")


def casual_twins():
    """Correct twins of casual human text, as written (some hold the writer's own slips; the gold is still the text as written):
    all-lowercase lines, links and slang from UD EWT and GUM (reviews, emails, blogs, Reddit, conversation; the casual style set's
    sources, minus the style set's own lines), and @handles and inline code from GitHub Typo Corpus prose lines (the fixed side).
    At most two per document or repo."""
    from .github_typo import CORPUS, MARKUP, PROSE_FILES
    style_set = {key(l) for l in Path("data/style_sources/casual_nochange.raw.txt").read_text(encoding="utf-8").splitlines()}
    rows = []
    for path in sorted(Path("data/style_sources").glob("*/*.conllu")):
        doc = None
        for line in path.read_text(encoding="utf-8").splitlines():
            doc = line.split("=", 1)[1].strip() if line.startswith("# newdoc id") else doc
            if not line.startswith("# text ="):
                continue
            t = norm(line.split("=", 1)[1])
            if key(t) in style_set or not 4 <= len(t.split()) <= 40 or not t.isascii():
                continue
            style = ("url" if re.search(r"https?://|www\.", t) else "slang" if SLANG.search(t) else
                     "lowercase" if re.search("[a-z]", t) and not re.search("[A-Z]", t) else None)
            if style:
                rows.append({"source": "ewt-gum", "kind": "capital" if style == "lowercase" else "other", "style": style, "text": t,
                             "fixed": t, "doc": f"{path.parent.name}:{doc}"})
    with gzip.open(CORPUS, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            for e in c["edits"]:
                if not e.get("is_typo") or e["tgt"].get("lang") != "eng" or not PROSE_FILES.search(e["tgt"]["path"]):
                    continue
                t = norm(MARKUP.sub("", e["tgt"]["text"].strip()))
                words = t.split()
                if not 6 <= len(words) <= 40 or not t.isascii() or not t[:1].isalnum() or "|" in t or "](" in t:
                    continue
                if sum(bool(re.fullmatch(r"[a-z]+[,.;:!?]?", w)) for w in words) < 0.5 * len(words):
                    continue
                style = "handle" if HANDLE.search(CODE.sub("", t)) else "code" if CODE.search(t) else None  # a person's @name, not `@decorator`
                if style:
                    rows.append({"source": "github-chat", "kind": "other", "style": style, "text": t, "fixed": t, "repo": c["repo"]})
    per, out = Counter(), []
    random.Random(2612).shuffle(rows)
    for r in rows:
        g = r.get("doc") or r["repo"]
        if per[g, r["style"]] < 2 and (r["source"], key(r["text"])) not in per:
            per[g, r["style"]] += 1
            per[r["source"], key(r["text"])] = 1
            out.append(r)
    return out


def half_of(group):
    """dev or test, by a hash of the item's group: the correct word (word lists), the essay (FCE), the repo (GitHub), the document."""
    return "dev" if int(hashlib.sha256(group.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "test"


def group(r):
    return f"word:{r['pair'][1]}" if "pair" in r else r.get("doc") or (f"repo:{r['repo']}" if "repo" in r else r["id"])


def build():
    from nitpicky_model.spell import find
    rng = random.Random(2611)
    both = set(find("us").read_text(encoding="utf-8").split()) & set(find("gb").read_text(encoding="utf-8").split())
    host_list = list(hosts())
    by_word = defaultdict(list)
    for h, (_, _, text) in enumerate(host_list):
        for w in set(re.findall(r"(?<![A-Za-z'-])[a-z]+(?:'[a-z]+)?(?![A-Za-z'-])", text)):
            by_word[w].append(h)
    halves = {"dev": [], "test": []}
    misspelled = {}  # misspelling -> its half, so a misspelling of two words stays in one half

    def add(items, cap, per=lambda r: 0):
        """Each item to its group's half, with its twin (an item that is already a twin goes alone); at most `cap` per half and per()."""
        taken = Counter()
        for r in items:
            half = half_of(group(r))
            limit = cap[per(r)] if isinstance(cap, dict) else cap
            if "pair" in r and misspelled.setdefault(r["pair"][0], half) != half or taken[half, per(r)] >= limit:
                continue
            taken[half, per(r)] += 1
            halves[half] += [r] if r["text"] == r["fixed"] else [r, {**r, "id": r["id"] + "-ok", "text": r["fixed"]}]

    halves["dev"] += [json.loads(l) for l in OWNER.read_text(encoding="utf-8").splitlines()]
    gh = [json.loads(l) for l in Path("data/github-typo/prose.jsonl").read_text(encoding="utf-8").splitlines()]
    rng.shuffle(gh)
    add([{"id": f"github-typo-{k}", "source": "github-typo", "kind": kind(r["wrong"], r["right"]), "text": r["wrong"], "fixed": r["right"],
          "repo": r["repo"]} for k, r in enumerate(gh)], PER_HALF["github-typo"])
    fce = fce_items(both)
    rng.shuffle(fce)
    add(fce, FCE_PER_KIND, lambda r: r["kind"])
    seen, used, per_word = set(), set(), Counter()
    for source, pairs in word_lists().items():  # in priority order: a pair belongs to the first list that has it
        pairs = sorted({(w.lower() if w[:1].isupper() and r[:1].islower() else w, r) for w, r in pairs} - seen)
        seen |= set(pairs)
        pairs = [p for p in pairs if usable_pair(*p, both)]
        rng.shuffle(pairs)
        add(swapped(rng, pairs, host_list, by_word, used, per_word, 2 * PER_HALF[source], source), PER_HALF[source])
    twins = casual_twins()
    for n, r in enumerate(twins):
        r["id"] = f"{r['source']}-{r['style']}-{n}"
    add(twins, TWIN_CAP, lambda r: r["style"])
    # the same sentence under two essays or repos ("Thank you very much for your letter."): out of test, with its pair; dev stays as built
    dev_keys = {key(r[f]) for r in halves["dev"] for f in ("text", "fixed")}
    clash = {r["id"].removesuffix("-ok") for r in halves["test"] if key(r["text"]) in dev_keys or key(r["fixed"]) in dev_keys}
    halves["test"] = [r for r in halves["test"] if r["id"].removesuffix("-ok") not in clash]
    print(f"{len(clash)} test items (with their twins) dropped: their sentence is also in dev")
    leaked = overlap(halves["dev"], halves["test"])
    assert not leaked, {k: v[:5] for k, v in leaked.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    for half, rows in halves.items():
        (OUT / f"{half}.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    every = halves["dev"] + halves["test"]
    (OUT / "heldout.json").write_text(json.dumps({
        "pairs": sorted({tuple(r["pair"]) for r in every if "pair" in r}),
        "misspellings": sorted({r["pair"][0] for r in every if "pair" in r}),
        "words": sorted({r["pair"][1] for r in every if "pair" in r}),
        "ids": sorted(r["id"] for r in every), "tatoeba": sorted({r["host"] for r in every if "host" in r}),
        "fce_essays": sorted({r["doc"] for r in every if r.get("source") == "fce"}),
        "docs": sorted({r["doc"] for r in every if r.get("source") == "ewt-gum"}),  # whole UD documents behind the casual twins
        "repos": sorted({r["repo"] for r in every if "repo" in r}),  # GitHub repos of the typo items and the twins
        "keys": sorted({key(r[f]) for r in every for f in ("text", "fixed")})}, indent=0), encoding="utf-8")
    for half, rows in halves.items():
        print(f"{half}: {sum(r['text'] != r['fixed'] for r in rows)} errors, {sum(r['text'] == r['fixed'] for r in rows)} twins")
        table = Counter((r["source"], r["kind"]) for r in rows if r["text"] != r["fixed"])
        for source in dict.fromkeys(r["source"] for r in rows):
            print(f"  {source:<12} " + "  ".join(f"{k} {table[source, k]}" for k in KINDS if table[source, k]))
        print("  twins by style: " + "  ".join(f"{s} {n}" for s, n in Counter(r["style"] for r in rows if "style" in r).items()))
    print("no word, misspelling, essay, repo or sentence in both halves")
    print("test SHA-256:", hashlib.sha256((OUT / "test.jsonl").read_bytes()).hexdigest())


# --- baseline: Standard as the extension runs it ---------------------------------------------------------------------------------

CLI = Path("desktop/target/release/nitpicky-engine-cli.exe")  # confirm() runs the one rust_engine builds (CARGO_TARGET_DIR)
MODELS = Path("data/onnx/browser2-heads")
STANDARD = {"model.onnx": "model.fp16.onnx", "easy.onnx": "easy.fp16.onnx",  # extension setup-test.js: "fp16 for Standard"
            **{f: f for f in ("config.json", "tokenizer.json", "verb-form-vocab.txt", "head-soundalike.json", "head-possessive.json",
                              "head-punct.json", "spelling.json")}}


def apply(text, suggestions):
    for s in sorted(suggestions, key=lambda s: -s["start"]):
        text = text[:s["start"]] + s["replacement"] + text[s["end"]:]
    return text


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extension_outputs(texts, timeout=3600, cli=None, files=None):
    """The desktop engine's Checker (parity-tested against the extension's llm-engine.js check(): sentences, document words, every
    layer) on Standard's fp16 folder, every suggestion it shows applied, run-on flags included. A copy of the built CLI runs, so a
    rebuild elsewhere can't change it mid-run. Returns (outputs, raw results, provenance: binary, commit, model file hashes)."""
    CLI = Path(cli or globals()["CLI"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "grammar").mkdir()
        for dst, src in (files or STANDARD).items():
            shutil.copy(MODELS / src, tmp / "grammar" / dst)
        shutil.copy(CLI, tmp / "cli.exe")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        provenance = {"binary": str(CLI), "binary_sha256": sha256(tmp / "cli.exe"), "binary_built": time.strftime(
                          "%Y-%m-%d %H:%M", time.localtime(CLI.stat().st_mtime)), "commit": commit,
                      "models": {f"{MODELS}/{src}": sha256(tmp / "grammar" / dst) for dst, src in (files or STANDARD).items()}}
        (tmp / "steps.json").write_text(json.dumps([{"op": "check", "text": t} for t in texts]), encoding="utf-8")
        subprocess.run([str(tmp / "cli.exe"), "check", str(tmp / "grammar"), str(tmp / "steps.json"), str(tmp / "out.json")],
                       check=True, timeout=timeout)
        results = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
    return [apply(t, r["suggestions"]) for t, r in zip(texts, results)], results, provenance


def baseline():
    """The CLI baseline on dev. Never the 'before' number of an adoption table."""
    rows = [json.loads(l) for l in (OUT / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
    outs, results, provenance = extension_outputs([r["text"] for r in rows])
    by_id = {r["id"]: o for r, o in zip(rows, outs)}
    got = score(by_id, rows)
    no_wiki = score(by_id, [r for r in rows if r["source"] != "wikipedia"])
    by_source = {s: score(by_id, [r for r in rows if r["source"] == s]) for s in dict.fromkeys(r["source"] for r in rows)}
    styles = {s: [norm(by_id[r["id"]]) != norm(r["text"]) for r in rows if r.get("style") == s] for s in TWIN_CAP}
    by_style = {s: {"twins": len(v), "false_alarm": 100 * sum(v) / len(v)} for s, v in styles.items() if v}
    keep = ("n", "twins", "fixed", "wrong", "false_alarm", "score")
    Path("runs").mkdir(exist_ok=True)
    Path("runs/everyday-baseline.json").write_text(json.dumps({
        "system": "Standard (browser2-heads fp16) through the engine's Checker, as the extension runs it", "half": "dev",
        "dev_sha256": sha256(OUT / "dev.jsonl"), "provenance": provenance, "score": got,
        "without_wikipedia": {k: no_wiki[k] for k in keep}, "by_source": {s: {k: v[k] for k in keep} for s, v in by_source.items()},
        "casual_twins_by_style": by_style,
        "rows": [{**r, "output": o, "suggestions": x["suggestions"]} for r, o, x in zip(rows, outs, results)]}, indent=1), encoding="utf-8")
    line = lambda g: f"fixed {g['fixed']:.1f}%  wrong {g['wrong']:.1f}%  false alarms {g['false_alarm']:.1f}%  score {g['score']:.1f}"
    print(f"dev: {line(got)}  ({got['n']} errors, {got['twins']} twins)")
    print(f"dev without the Wikipedia slice: {line(no_wiki)}")
    for k, v in got["kinds"].items():
        print(f"  {k:<9} {got['per_kind'][k]}  fixed {v['fixed']:.1f}%  false alarms {v['false_alarm']:.1f}% of {v['twins']}")
    for s, v in by_source.items():
        print(f"  {s:<12} {line(v)}")
    for s, v in by_style.items():
        print(f"  casual twins, {s:<9} false alarms {v['false_alarm']:.1f}% of {v['twins']}")
    print(json.dumps(provenance, indent=1))


TEST_SHA = "3980fd88e41326e12f190517623678639c327108b80e54b56895f469aa38a78c"


def confirm(half, part=None):
    """The ported bundle through the rebuilt CLI (Standard's fp16 folder, the new spelling.json and
    head-possessive.json), as baseline() scores it. part "k/n": score the k-th of n slices into runs/everyday-cli.<half>.<k>.json
    (each one short); without it, score the half from the saved slices. The test half's hash is checked before it is read."""
    from nitpicky_model.rust_engine import CLI as BUILT
    path = OUT / f"{half}.jsonl"
    if half == "test":
        assert sha256(path) == TEST_SHA, "the test half changed"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    if part:
        k, n = map(int, part.split("/"))
        lo, hi = len(rows) * k // n, len(rows) * (k + 1) // n
        outs, results, provenance = extension_outputs([r["text"] for r in rows[lo:hi]], cli=BUILT)
        Path(f"runs/everyday-cli.{half}.{k}.json").write_text(json.dumps({"range": [lo, hi], "outs": outs, "provenance": provenance}), encoding="utf-8")
        print(f"{half} rows {lo}-{hi}: done")
        return
    outs = []
    for k in range(100):
        f = Path(f"runs/everyday-cli.{half}.{k}.json")
        if not f.exists():
            break
        got = json.loads(f.read_text(encoding="utf-8"))
        assert got["range"][0] == len(outs), f"slice {k} starts at {got['range'][0]}, not {len(outs)}"
        outs += got["outs"]
    assert len(outs) == len(rows), f"{len(outs)} outputs for {len(rows)} rows"
    by_id = {r["id"]: o for r, o in zip(rows, outs)}
    got, no_wiki = score(by_id, rows), score(by_id, [r for r in rows if r["source"] != "wikipedia"])
    line = lambda g: f"fixed {g['fixed']:.2f}%  wrong {g['wrong']:.2f}%  false alarms {g['false_alarm']:.2f}%  score {g['score']:.2f}"
    print(f"{half} through the CLI: {line(got)}")
    print(f"  without Wikipedia: {line(no_wiki)}")
    for kind, v in got["kinds"].items():
        print(f"  {kind:<9} fixed {v['fixed']:.1f}%  false alarms {v['false_alarm']:.1f}%")
    Path(f"runs/everyday-cli.{half}.json").write_text(json.dumps({"score": got, "without_wikipedia": no_wiki, "outputs": by_id}), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "confirm":
        confirm(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"selftest": selftest, "build": build, "baseline": baseline}[sys.argv[1]]()
