"""Tag-matched realistic everyday errors at native density, mixed into SE2's recipe (research report item 7).

Against nitpicky_data/everyday_data.py only two things change: (1) the error types follow a measured ERRANT type distribution
(Stahlberg & Kumar 2021, tagged corruption), every generated pair checked by ERRANT; (2) the density is native (most rows clean).

measure  ERRANT types and errors per word of real fixes on the TRAINING side: SE2's third-party Stack Exchange writing fixes (the
         target), FCE / W&I train (reported only). Dev halves (everyday, kinds) are measured for the report only. -> data/eg1/measure.json
support  which ERRANT types the corruption ops can make (a pilot on 3,000 hosts, no quotas)  -> data/eg1/support.json
hosts    clean casual human text: Tatoeba 2010-2021 natives, Reddit/Discord messages of users casual_real never samples
         (realword_data.chat_hosts), Stack Exchange untouched sentences SE2 did not take; deduped    -> data/eg1/hosts.jsonl
gen I N  shard I of N: each host gets errors with p ~ density x words; types drawn by deficit against the target
build    tag (Grammarly preprocess), mix with se2.train.tagged -> data/job-eg1 (private dataset your-name/nitpicky-eg1-data)

Never opened: data/kinds/test.jsonl, casual-real test (RWD1's ruling: picked() excludes their users, SE test sites are hashed).
uv run --extra models python -m nitpicky_data.eg1 selftest
"""
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("data/eg1")
JOB = Path("data/job-eg1")
GENERATED = 100_000          # SE2 532,423 rows + this = 632,423 (1.19x, inside the 1.2x cap)
HOSTS = {"tatoeba": 35_000, "chat": 35_000, "se": 30_000}
MAX_EDITS = 3
# Ruling (EG1): density 1 covered edit per 50 words. SE's natural rate measures 69 words per edit, an upper bound (editors fix only
# some errors; the untouched pool is filtered); the native range is 20-50, so its sparse end, nearest the measurement.
WORDS_PER_EDIT = 50
MIN_SUPPORT = 10             # a type is covered if the pilot made it as a lone edit this often
WORD = re.compile(r"(?<![\w'@/.-])[a-z]{3,}(?![\w'@/-])")
SPLICE = re.compile(r"(\w)\. ([A-Z][a-z]+)\b")


def ann():
    from nitpicky_eval.grammar import annotator
    return annotator()


def types_of(a, src, tgt_doc):
    return [e.type for e in a.annotate(a.parse(src, True), tgt_doc)]


# --- 1. measure ------------------------------------------------------------------------------------------------------------------

def m2_types(path):
    c, words = Counter(), 0
    for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        lines = block.split("\n")
        words += len(lines[0][2:].split())
        c.update(l.split("|||")[1] for l in lines[1:] if l.split("|||")[-1] == "0" and l.split("|||")[1] not in ("noop", "UNK"))
    return c, words


def measure(n="10000"):
    from nitpicky_eval.everyday_mlm import FCE_TRAIN, WI_TRAIN
    a = ann()
    src = Path("data/se2/se-rows.src").read_text(encoding="utf-8").splitlines()
    tgt = Path("data/se2/se-rows.tgt").read_text(encoding="utf-8").splitlines()
    pairs = [(s, t) for s, t in zip(src, tgt) if s != t]
    random.Random(0).shuffle(pairs)
    sample = pairs[:int(n)]
    se, per, inv, words = Counter(), Counter(), Counter(), 0
    for s, t in sample:
        so, to = a.parse(s), a.parse(t)
        edits = a.annotate(so, to)
        se.update(e.type for e in edits)
        per[min(len(edits), MAX_EDITS)] += 1
        words += len(s.split())
        for e in edits:  # the inventory of real edits (clean side -> written side) the transplant op replays
            if e.type != "R:SPELL" and len(e.o_toks) <= 2 and len(e.c_toks) <= 2:
                left = to[e.c_start - 1].lower_ if e.c_start > 0 else ""
                inv[json.dumps([e.type, e.c_str, e.o_str, left])] += 1
    # natural density: the chosen copyedits' changed sentences + the sentences they left untouched (data/se2/unchanged)
    pool_words = sum(len(json.loads(l)["text"].split()) for p in Path("data/se2/unchanged").glob("*.jsonl")
                     for l in p.read_text(encoding="utf-8").splitlines())
    pair_words_all = words / len(sample) * len(pairs)
    edits_all = sum(se.values()) / len(sample) * len(pairs)
    fce, fce_w = m2_types(FCE_TRAIN)
    wi, wi_w = m2_types(WI_TRAIN)
    dev = {}
    for name in ("everyday", "kinds"):  # DEV halves only, for the report
        rows = [json.loads(l) for l in Path(f"data/{name}/dev.jsonl").read_text(encoding="utf-8").splitlines()]
        c = Counter(t for r in rows if r["text"] != r["fixed"] for t in types_of(a, r["text"], a.parse(r["fixed"], True)))
        dev[name] = dict(c.most_common())
    out = {"se_sample": len(sample), "se_changed_pairs": len(pairs), "se_types": dict(se.most_common()),
           "se_edits_per_changed": {k: per[k] for k in sorted(per)},
           "se_words_per_edit_changed_only": round(words / sum(se.values()), 2),
           "se_natural": {"pair_words": round(pair_words_all), "untouched_words": pool_words, "edits": round(edits_all),
                          "words_per_edit": round((pair_words_all + pool_words) / edits_all, 1)},
           "fce_train": {"types": dict(fce.most_common(25)), "words_per_edit": round(fce_w / sum(fce.values()), 1)},
           "wi_train": {"types": dict(wi.most_common(25)), "words_per_edit": round(wi_w / sum(wi.values()), 1)},
           "dev_types_report_only": dev}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "measure.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (OUT / "inventory.json").write_text(json.dumps([json.loads(k) + [v] for k, v in inv.most_common()]), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "dev_types_report_only"}, indent=1))


# --- 2. corruption ops (each: text, doc, rng -> corrupted text or None) -------------------------------------------------------

class Ops:
    def __init__(self, guard):
        from nitpicky_eval.everyday_flags import channel_pairs
        self.guard = guard
        self.typos = defaultdict(list)  # word -> human misspellings (the typo lists' training shares only)
        for t, w in channel_pairs(False):
            if t not in guard.bad_typos and w not in guard.bad_words and t != w:
                self.typos[w].append(t)
        inv = json.loads((OUT / "inventory.json").read_text(encoding="utf-8"))
        self.subs = defaultdict(list)   # clean token(s) -> [(written, count)]
        self.dels = Counter()           # clean token(s) the writer left out (M:*)
        self.ins = defaultdict(list)    # left token -> [(extra token(s), count)] (U:*)
        for typ, c, o, left, n in inv:
            if not re.fullmatch(r"[A-Za-z' ]*|[,.;:!?]", o) or not re.fullmatch(r"[A-Za-z' ]*|[,.;:!?]", c):
                continue  # words and plain punctuation only (no digits, symbols or markup)
            if typ.startswith("R:") and c and o and c.lower() != o.lower() or typ == "R:ORTH" and c and o:
                self.subs[c].append((o, n))
            elif typ.startswith("M:") and c and not o:
                self.dels[c] += n
            elif typ.startswith("U:") and o and not c and left:
                self.ins[left].append((o, n))
        self._nonword = {}
        from nitpicky_data import inject as fam
        self.fam = fam
        self.names = ["typo_human", "typo_channel", "realword_channel", "transplant_sub", "transplant_del", "transplant_ins",
                      "drop_comma", "drop_end", "lower_cap", "splice", "apostrophe", "lower_i", "small"] + [
                     f"fam_{n}" for n in ("subject_verb", "verb_form", "article", "extra_article", "preposition", "noun_number",
                                          "confusable", "punctuation", "capital", "repeat", "tense", "pronoun", "morph", "word_order")]

    def __call__(self, name, text, doc, rng):
        if name.startswith("fam_"):
            cands = [e for e in self.fam.FAMILIES[name[4:]](doc, rng) if text[e[0]:e[1]] != e[2]]
            if not cands:
                return None
            s, e, new = rng.choice(cands)
            return text[:s] + new + text[e:]
        return getattr(self, name)(text, rng)

    def _words(self, text):
        return [m for m in WORD.finditer(text) if m.group() not in self.guard.bad_words]

    def typo_human(self, text, rng):
        spots = [m for m in self._words(text) if self.typos.get(m.group())]
        if not spots:
            return None
        m = rng.choice(spots)
        return text[:m.start()] + rng.choice(self.typos[m.group()]) + text[m.end():]

    def typo_channel(self, text, rng):
        """A non-word one edit away, weighted by the channel model (data/spell_channel.json)."""
        from nitpicky_model.spell import channel_logp, known, one_edit
        spots = self._words(text)
        rng.shuffle(spots)
        for m in spots[:4]:
            w = m.group()
            if w not in self._nonword:
                self._nonword[w] = [(f, math.exp(channel_logp(f, w))) for f in sorted(one_edit(w))
                                    if f.isalpha() and not known(f) and f not in self.guard.bad_typos]
            forms = self._nonword[w]
            if forms:
                f = rng.choices([f for f, _ in forms], [p for _, p in forms])[0]
                return text[:m.start()] + f + text[m.end():]
        return None

    def realword_channel(self, text, rng):
        from .realword_data import inject
        got = inject(text, rng, self.guard)
        return got["text"] if got else None

    def _replace_token(self, text, old, new, rng):
        hits = list(re.finditer(rf"(?<![\w']){re.escape(old)}(?![\w'])", text))
        if not hits:
            return None
        m = rng.choice(hits)
        return text[:m.start()] + new + text[m.end():]

    def transplant_sub(self, text, rng):
        """A real writer's substitution, replayed: the clean word(s) a Stack Exchange editor restored -> what had been written."""
        toks = set(re.findall(r"[\w']+|[^\w\s]", text))
        opts = [c for c in self.subs if all(t in toks for t in c.split())]
        if not opts:
            return None
        c = rng.choices(opts, [sum(n for _, n in self.subs[c]) for c in opts])[0]
        o = rng.choices([o for o, _ in self.subs[c]], [n for _, n in self.subs[c]])[0]
        return self._replace_token(text, c, o, rng)

    def transplant_del(self, text, rng):
        toks = set(re.findall(r"[\w']+|[^\w\s]", text))
        opts = [c for c in self.dels if all(t in toks for t in c.split())]
        if not opts:
            return None
        c = rng.choices(opts, [self.dels[c] for c in opts])[0]
        out = self._replace_token(text, c, "", rng)
        return re.sub(r" {2,}", " ", re.sub(r" ([,.;:!?])", r"\1", out)).strip() if out else None

    def transplant_ins(self, text, rng):
        words = list(re.finditer(r"[\w']+", text))
        spots = [m for m in words[:-1] if m.group().lower() in self.ins]
        if not spots:
            return None
        m = rng.choice(spots)
        opts = self.ins[m.group().lower()]
        o = rng.choices([o for o, _ in opts], [n for _, n in opts])[0]
        sep = "" if re.fullmatch(r"[,.;:!?]", o) else " "
        return text[:m.end()] + sep + o + text[m.end():]

    def drop_comma(self, text, rng):
        hits = list(re.finditer(r",(?= )", text))
        if not hits:
            return None
        m = rng.choice(hits)
        return text[:m.start()] + text[m.end():]

    def drop_end(self, text, rng):
        return text[:-1] if len(text) > 1 and text[-1] in ".!?" and text[-2] not in ".!?" else None

    def lower_cap(self, text, rng):
        hits = list(re.finditer(r"\b[A-Z][a-z]+\b", text))
        if not hits:
            return None
        m = rng.choice(hits)
        out = text[:m.start()] + m.group().lower() + text[m.end():]
        return out if re.search(r"[A-Z]", out) else None  # all-lowercase text is a style

    def splice(self, text, rng):
        """A comma splice inside the host: 'tired. Let's' -> 'tired, let's' (names and I keep their capital)."""
        from nitpicky_model.spell import known
        hits = list(SPLICE.finditer(text))
        if not hits:
            return None
        m = rng.choice(hits)
        w = m.group(2)
        w = w.lower() if known(w.lower()) else w
        return text[:m.start()] + m.group(1) + ", " + w + text[m.end():]

    def apostrophe(self, text, rng):
        from .everyday_data import inject
        return inject("apostrophe", text, rng, self.guard)

    def lower_i(self, text, rng):
        from .everyday_data import inject
        return inject("lower_i", text, rng, self.guard)

    def small(self, text, rng):
        from .everyday_data import inject
        return inject("small", text, rng, self.guard)


# --- 3. hosts --------------------------------------------------------------------------------------------------------------------

def protected():
    """Every evaluated set's keys, as SE2's protected() but WITHOUT opening data/kinds/test.jsonl or casual-real test : kinds
    test's sources (FCE/W&I dev+test, reserved SE sites, WikiEdits, GitHub) share no host source here, the SE test sites are hashed,
    and casual_real.picked() users are never hosts."""
    from nitpicky_eval import casual_real as cr
    from nitpicky_eval.everyday import key

    from . import wi24
    real = wi24.jsonl
    wi24.jsonl = lambda p, f=("text", "fixed"): [] if Path(p).as_posix().endswith("kinds/test.jsonl") else real(p, f)
    try:
        keys = wi24.protected()
    finally:
        wi24.jsonl = real
    keys.pop("kinds-test", None)
    keys["casual-real-dev"] = {k for r in cr.rows_of("dev") for k in {key(r["text"])} | {key(s) for s in re.split(r"(?<=[.?!])\s+", r["text"])}}
    keys["se-test-sets"] = {key(t) for t in wi24.jsonl("data/fresh-test.jsonl", ("wrong", "right"))} | {
        key(l) for p in cr.STYLE_SETS if Path(p).exists() for l in Path(p).read_text(encoding="utf-8").splitlines()}
    for k in keys.values():
        k.discard("")
    return keys


def hosts():
    from nitpicky_eval.everyday import key

    from .everyday_data import Guard
    from .realword_data import chat_hosts
    from .se2 import h
    from .sources import tatoeba
    rng = random.Random(1129)
    guard, keys = Guard(), protected()
    test_site = set(Path("data/se2/test-site-keys.txt").read_text(encoding="utf-8").split())
    taken = {key(t) for t in Path("data/se2/se-rows.tgt").read_text(encoding="utf-8").splitlines()}
    blocked = set().union(*keys.values())
    seen, out, hits = set(), [], Counter()

    def ok(t):
        k = key(t)
        if not k or k in seen:
            return False
        if k in blocked or guard.clash(t) or h(k) in test_site:
            hits["protected"] += 1
            return False
        seen.add(k)
        return True

    pools = {
        "tatoeba": [t for _, t in tatoeba() if t.isascii() and 3 <= len(t.split()) <= 30],
        "chat": [t for _, t in chat_hosts(rng) if 3 <= len(t.split()) <= 50],
        "se": [json.loads(l)["text"] for p in sorted(Path("data/se2/unchanged").glob("*.jsonl"))
               for l in p.read_text(encoding="utf-8").splitlines()],
    }
    pools["se"] = [t for t in pools["se"] if key(t) not in taken]
    for src, texts in pools.items():
        rng.shuffle(texts)
        got = []
        for t in texts:
            if len(got) >= HOSTS[src]:
                break
            if ok(t):
                got.append({"source": src, "text": t})
        out += got
        print(f"{src}: {len(texts)} in pool, {len(got)} kept", flush=True)
    rng.shuffle(out)
    (OUT / "hosts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"hosts: {len(out)}, dropped as protected: {hits['protected']}")


# --- 4. generate -------------------------------------------------------------------------------------------------------------------

def target():
    m = json.loads((OUT / "measure.json").read_text(encoding="utf-8"))
    sup = json.loads((OUT / "support.json").read_text(encoding="utf-8"))["lone_types"]
    se = m["se_types"]
    covered = {t: n for t, n in se.items() if sup.get(t, 0) >= MIN_SUPPORT}
    share = {t: n / sum(covered.values()) for t, n in covered.items()}
    mass = sum(covered.values()) / sum(se.values())
    words_per_edit = WORDS_PER_EDIT
    per = m["se_edits_per_changed"]
    k_dist = {int(k): v / sum(per.values()) for k, v in per.items()}
    return share, words_per_edit, k_dist, mass


def support(n="3000"):
    from .everyday_data import Guard
    a, rng = ann(), random.Random(7)
    ops = Ops(Guard())
    rows = [json.loads(l) for l in (OUT / "hosts.jsonl").read_text(encoding="utf-8").splitlines()][-int(n):]  # a pilot only: no quotas, nothing kept
    lone, by_op = Counter(), defaultdict(Counter)
    for r in rows:
        doc = a.parse(r["text"], True)
        for name in rng.sample(ops.names, 3):
            bad = ops(name, r["text"], doc, rng)
            if bad and bad != r["text"]:
                ts = types_of(a, bad, doc)
                by_op[name][ts[0] if len(ts) == 1 else f"{len(ts)} edits"] += 1
                if len(ts) == 1:
                    lone[ts[0]] += 1
    (OUT / "support.json").write_text(json.dumps({"lone_types": dict(lone.most_common()),
                                                  "by_op": {k: dict(v.most_common(6)) for k, v in by_op.items()}}, indent=1), encoding="utf-8")
    print(json.dumps(dict(lone.most_common())))


def gen(shard, nshards):
    """Shard of the hosts: a host gets errors with p = c * words / words_per_edit / mean k (c steers the shard to the target density);
    each error is an op chosen by its learnt chance of making a type still under its quota; accepted only if ERRANT's new edits are
    all such types."""
    from .everyday_data import Guard
    shard, nshards = int(shard), int(nshards)
    a, rng = ann(), random.Random(4000 + shard)
    share, wpe, k_dist, _ = target()
    ops = Ops(Guard())
    rows = [json.loads(l) for l in (OUT / "hosts.jsonl").read_text(encoding="utf-8").splitlines()][:GENERATED][shard::nshards]
    mean_k = sum(k * p for k, p in k_dist.items())
    seen_op = defaultdict(Counter)  # op -> type counts (learnt)
    acc, words, done, out = Counter(), 0, 0, []
    for i, r in enumerate(rows):
        text, n_words = r["text"], len(r["text"].split())
        words += n_words
        c = min(4.0, max(0.5, 1.35 * math.exp((words / wpe - done) / 300)))  # integral control on the edit deficit
        types = []
        if rng.random() < min(1.0, c * n_words / wpe / mean_k):
            k = min(rng.choices(list(k_dist), list(k_dist.values()))[0], max(1, n_words // 8))
            cur, doc_clean = text, a.parse(text, True)
            doc_cur = doc_clean
            for _ in range(4 * k):
                if len(types) >= k:
                    break
                total = sum(acc.values()) + len(types) + 1
                deficit = {t: max(0.0, s * total - acc[t] - types.count(t)) for t, s in share.items()}
                w = [sum((seen_op[o][t] + 0.2) / (sum(seen_op[o].values()) + 1) * d for t, d in deficit.items()) + 1e-6 for o in ops.names]
                name = rng.choices(ops.names, w)[0]
                bad = ops(name, cur, doc_cur, rng)
                if not bad or bad == cur:
                    continue
                ts = types_of(a, bad, doc_clean)
                new = list((Counter(ts) - Counter(types)).elements())
                seen_op[name].update(new or ["none"])
                if new and len(ts) == len(types) + len(new) and len(ts) <= k and all(deficit.get(t, 0) > 0 for t in new):
                    cur, types = bad, ts
                    doc_cur = a.parse(cur, True)
            if types:
                acc.update(types)
                done += len(types)
                text = cur
        out.append({"input": text, "target": r["text"], "types": types, "source": r["source"]})
        if i % 2000 == 0:
            print(f"shard {shard}: {i}/{len(rows)} rows, {done} edits, {words / max(done, 1):.1f} words/edit", flush=True)
    (OUT / f"rows.{shard}.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print(f"shard {shard}: {len(out)} rows, {sum(1 for o in out if o['types'])} with errors, {done} edits, "
          f"{words / max(done, 1):.1f} words per edit (target {wpe:.1f})")


# --- 5. build ----------------------------------------------------------------------------------------------------------------------

def tag_parallel(rows, nlp, workers=6):
    """Grammarly's preprocess (as gector_stage.tag) on `workers` chunks at once (row order is not kept; build shuffles anyway)."""
    import subprocess

    from .gector_stage import PREPROCESS, tokens
    procs, stems = [], [OUT / f"eg1-rows.part{c}" for c in range(workers)]
    for c, stem in enumerate(stems):
        chunk = rows[c::workers]
        Path(f"{stem}.src").write_text("".join(tokens(nlp, r["input"]) + "\n" for r in chunk), encoding="utf-8")
        Path(f"{stem}.tgt").write_text("".join(tokens(nlp, r["target"]) + "\n" for r in chunk), encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-X", "utf8", str(PREPROCESS), "-s", f"{stem}.src", "-t", f"{stem}.tgt", "-o", f"{stem}.tagged"]))
    assert all(p.wait() == 0 for p in procs)
    lines = [l for stem in stems for l in Path(f"{stem}.tagged").read_text(encoding="utf-8").splitlines() if l.strip()]
    (OUT / "eg1-rows.tagged").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def build(nshards="8"):
    from nitpicky_eval.everyday import key
    from nitpicky_eval.grammar import annotator

    from .everyday_data import Guard
    rows = [json.loads(l) for i in range(int(nshards)) for l in (OUT / f"rows.{i}.jsonl").read_text(encoding="utf-8").splitlines()]
    guard, keys = Guard(), protected()
    blocked = set().union(*keys.values())
    bad = [r for r in rows if key(r["input"]) in blocked or key(r["target"]) in blocked or guard.clash(r["input"]) or guard.clash(r["target"])]
    assert not bad, f"{len(bad)} rows clash with an evaluated set"
    share, wpe, _, mass = target()
    got = Counter(t for r in rows for t in r["types"])
    words = sum(len(r["target"].split()) for r in rows)
    report = {"rows": len(rows), "with_errors": sum(bool(r["types"]) for r in rows), "edits": sum(got.values()),
              "words_per_edit": round(words / sum(got.values()), 1), "target_words_per_edit": round(wpe, 1), "covered_se_mass": round(mass, 4),
              "by_source": dict(Counter(r["source"] for r in rows)),
              "types": {t: [round(got[t] / sum(got.values()), 4), round(s, 4)] for t, s in sorted(share.items(), key=lambda x: -x[1])}}
    tagged = tag_parallel(rows, annotator().nlp)
    se2 = Path("data/job-se2/se2.train.tagged").read_text(encoding="utf-8").splitlines()
    human = se2 + tagged
    random.Random(29).shuffle(human)
    report |= {"tagged": len(tagged), "tagged_all_keep": sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in tagged),
               "se2_human_rows": len(se2), "human_rows": len(human), "total_with_vote_labels": len(human) + 350_000}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    shutil.rmtree(JOB, ignore_errors=True)
    shutil.copytree("data/job-se2", JOB, ignore=shutil.ignore_patterns("se2.train.tagged", "dataset-metadata.json"))
    (JOB / "eg1.train.tagged").write_text("\n".join(human) + "\n", encoding="utf-8")
    (JOB / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky-eg1-data", "id": "your-name/nitpicky-eg1-data",
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(f"{JOB}: ready")


def selftest():
    from types import SimpleNamespace
    guard = SimpleNamespace(bad_words=set(), bad_typos=set())
    ops = Ops.__new__(Ops)
    ops.guard, ops.typos = guard, {"because": ["becuase"]}
    ops.subs, ops.dels, ops.ins = {"than": [("then", 1)]}, Counter({"the": 1}), {"went": [("to", 1)]}
    rng = random.Random(0)
    assert ops.typo_human("I left because it rained.", rng) == "I left becuase it rained."
    assert ops.transplant_sub("Bigger than me.", rng) == "Bigger then me."
    assert ops.transplant_del("I saw the dog.", rng) == "I saw dog."
    assert ops.transplant_ins("We went home.", rng) == "We went to home."
    assert ops.drop_comma("Well, sure.", rng) == "Well sure." and ops.drop_end("Done.", rng) == "Done" and ops.drop_end("What?!", rng) is None
    assert ops.splice("I'm tired. Let's go.", rng) == "I'm tired, let's go."
    assert ops.lower_cap("i saw Tom.", rng) is None  # would leave the text all lowercase
    print("eg1 selftest ok")


if __name__ == "__main__":
    {"measure": measure, "support": support, "hosts": hosts, "gen": gen, "build": build, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
