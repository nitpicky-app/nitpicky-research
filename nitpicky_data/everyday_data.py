"""Training pairs of everyday typing mistakes, for the Standard retrain.

Sources (never data/everyday's dev or test shares, never the GitHub Typo Corpus):
- the typo word lists' training shares (everyday_flags.channel_pairs: Birkbeck, Wikipedia, Kaggle, TOEFL-Spell, torinriley, FCE
  R:SPELL; heldout.json's pairs, misspellings and words removed), each human misspelling swapped into a Tatoeba sentence;
- FCE sentences of our kinds (everyday.fce_items) from essays heldout.json doesn't hold;
- injected noise on casual human text (Tatoeba 2010-2021 native speakers, whose 2022+ sentences host the test items; Stack Exchange
  edited sentences): key slips by keyboard distance, transpositions, drops, doubling, missing apostrophes, lowercase i, dropped small
  words, fused sentences, real-word slips (doing -> dong);
- unchanged twins (30% of rows), a quarter of them all-lowercase chat left as written.
No row whose input or target is a dev/test item or a near-duplicate of one (Guard: same letters-and-digits key, or a shared
30-character window of it, against heldout.json's keys, dev.jsonl and every benchmark) is kept: build() asserts it.

Outputs (data/job-gector, not committed): everyday-pairs.jsonl; everyday.train.tagged (Grammarly's preprocess, as G8/G25);
evmain.train.tagged = web3h + every row (arm A); web3hg25ev.train.tagged = web3hg25 + the rows whose edits are all easy kinds under
the wider easy kinds, with their twins (arm B).

uv run --extra models python -m nitpicky_data.everyday_data selftest
uv run --extra models python -m nitpicky_data.everyday_data build
uv run --extra models python -m nitpicky_data.everyday_data tag
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .open_set import key

OUT = Path("data/job-gector")
HELD, DEV = Path("data/everyday/heldout.json"), Path("data/everyday/dev.jsonl")
CURRENT_MIX = 350_000 + 74_809  # G7's vote labels + web3h: arm A adds as many everyday rows (1:1, fixed before scoring)
TWIN_SHARE, LOWER_SHARE, SECOND_ERROR = 0.30, 0.25, 0.20
SMALL = ("to", "a", "the", "want", "is")  # dropped small words; also the widened easy kind's insertions
WINDOW = 30
INJECT = {"key": 12, "transpose": 10, "drop": 10, "double": 6, "apostrophe": 10, "lower_i": 6, "small": 18, "fused": 8, "realword": 20}
WORDLIST_MAX = 60_000
ROWS = "qwertyuiop asdfghjkl zxcvbnm".split()
NEAR = {c: {ROWS[r + dr][i + di] for dr in (-1, 0, 1) for di in (-1, 0, 1) if (dr or di) and 0 <= r + dr < 3 and 0 <= i + di < len(ROWS[r + dr])}
        for r, row in enumerate(ROWS) for i, c in enumerate(row)}
CONTRACTION = re.compile(r"\b[A-Za-z]+'(t|s|re|ve|ll|d|m)\b")
WORD = re.compile(r"(?<![\w'@/.-])[a-z]{3,}(?![\w'@/-])")


class Guard:
    """Dev/test items and their near-duplicates. Test is covered by heldout.json's keys (its file is never opened here)."""

    def __init__(self, benchmarks=True):
        held = json.loads(HELD.read_text(encoding="utf-8"))
        dev = [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines()]
        near = (set(held["keys"]) | {key(r[f]) for r in dev for f in ("text", "fixed")}) - {""}
        self.windows = {k[i:i + WINDOW] for k in near for i in range(len(k) - WINDOW + 1)}
        self.exact = set(near)
        if benchmarks:
            from .open_set import test_sentences
            self.exact |= test_sentences()
        self.bad_words = set(held["words"]) | {p[1] for p in held["pairs"]}
        self.bad_typos = set(held["misspellings"]) | {p[0] for p in held["pairs"]}
        self.fce_essays = set(held["fce_essays"])

    def clash(self, text):
        k = key(text)
        return k in self.exact or any(k[i:i + WINDOW] in self.windows for i in range(len(k) - WINDOW + 1))


# --- noise -------------------------------------------------------------------------------------------------------------------

def known(w):
    from nitpicky_model.spell import known as k
    return k(w)


REALWORD_MIN = 100  # a real-word slip lands on a lowercase dictionary word seen this often on the web ("dong" 152; not "kew", "arr")


def common(w):
    from nitpicky_model.spell import counts, dictionary
    return w in dictionary()[0] and counts().get(w, 0) >= REALWORD_MIN


def slips(word):
    """Every one-slip form of a lowercase word: (kind, form)."""
    out = []
    for i, c in enumerate(word):
        out += [("key", word[:i] + n + word[i + 1:]) for n in sorted(NEAR.get(c, ()))]
        if i and len(word) >= 4:
            out.append(("drop", word[:i] + word[i + 1:]))
        out.append(("double", word[:i + 1] + c + word[i + 1:]))
        if i + 1 < len(word) and word[i] != word[i + 1]:
            out.append(("transpose", word[:i] + word[i + 1] + word[i] + word[i + 2:]))
    return [(k, f) for k, f in out if f != word]


def words_in(text, guard):
    return [m for m in WORD.finditer(text) if m.group() not in guard.bad_words]


def put(text, m, form):
    return text[:m.start()] + form + text[m.end():]


def inject(kind, text, rng, guard, nxt=None):
    """text with one mistake of kind, or None when the sentence has no place for it."""
    if kind in ("key", "transpose", "drop", "double", "realword"):
        spots = words_in(text, guard)
        rng.shuffle(spots)
        for m in spots[:6]:
            forms = [f for k, f in slips(m.group()) if (k == kind or kind == "realword") and f not in guard.bad_typos]
            forms = [f for f in forms if common(f)] if kind == "realword" else [f for f in forms if not known(f)]
            if forms:
                return put(text, m, rng.choice(forms))
        return None
    if kind == "apostrophe":
        spots = list(CONTRACTION.finditer(text)) + list(re.finditer(r"\b[A-Za-z]{3,}'s\b", text))
        if not spots:
            return None
        m = rng.choice(spots)
        return put(text, m, m.group().replace("'", ""))
    if kind == "lower_i":
        spots = list(re.finditer(r"\bI(?:'m|'ve|'ll|'d)?\b", text))
        if not spots:
            return None
        m = rng.choice(spots)
        out = put(text, m, m.group().lower())
        return out if re.search(r"[A-Z]", out) else None  # all-lowercase text is a style, left alone (the twins)
    if kind == "small":
        spots = [m for m in re.finditer(rf"(?<=\w) ({'|'.join(SMALL)})(?= \w)", text)]
        if not spots:
            return None
        m = rng.choice(spots)
        return text[:m.start()] + text[m.end():]
    if kind == "fused":
        if not nxt or not re.search(r"[.!?]$", text) or len((text + nxt).split()) > 30 or not re.match(r"[A-Z][a-z]", nxt):
            return None
        first = nxt.split()[0]
        second = nxt if not known(first.lower()) or first == "I" else nxt[0].lower() + nxt[1:]
        return rng.choice([text[:-1] + " " + second, text[:-1] + ", " + second])
    raise ValueError(kind)


# --- the widened easy kind --------------------------------------------------------------

def widened_kind(old, new):
    """A real-word slip (one dictionary word for another, 3+ letters, 1-2 letter edits, not only case) or exactly one missing small
    word (to, a, the, want, is) added, nothing else changed."""
    from rapidfuzz.distance import OSA
    o, n = old.split(), new.split()
    if len(n) == len(o) + 1:
        for i, w in enumerate(n):
            if w.lower() in SMALL and n[:i] + n[i + 1:] == o:
                return True
        return False
    if len(o) == 1 and len(n) == 1:
        a, b = o[0], n[0]
        return (a.isalpha() and b.isalpha() and len(a) >= 3 and len(b) >= 3 and a.lower() != b.lower() and known(a) and known(b)
                and 1 <= OSA.distance(a.lower(), b.lower()) <= 2)
    return False


def widen(em):
    """easy_merge's easy_kind with the widening; returns the original to put back."""
    original = em.easy_kind
    em.easy_kind = lambda old, new, before="": original(old, new, before) or widened_kind(old, new)
    return original


def easy_only(src, tgt):
    """Every edit is an easy kind once widened (gector_stage.weak_only, which reads easy_merge.easy_kind)."""
    from nitpicky_eval import easy_merge as em

    from .gector_stage import weak_only
    original = widen(em)
    try:
        return weak_only(src, tgt)
    finally:
        em.easy_kind = original


# --- build -----------------------------------------------------------------------------------------------------------------

def pool(guard, rng):
    """Casual human sentences, deduplicated, none near a dev/test item: Tatoeba 2010-2021 and Stack Exchange edited sentences."""
    from .sources import tatoeba
    seen, out = set(), []
    tat = [t for _, t in tatoeba() if t.isascii() and 3 <= len(t.split()) <= 30]
    se = [json.loads(l)["target"] for l in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    se = [t for t in se if t.isascii() and 5 <= len(t.split()) <= 40 and not re.search(r"[`<>{}\[\]|@#*_=\\]|https?:|www\.", t)]
    for src, texts in (("tatoeba", tat), ("stackexchange", se)):
        for t in texts:
            k = key(t)
            if k and k not in seen and not guard.clash(t):
                seen.add(k)
                out.append((src, t))
    rng.shuffle(out)
    print(f"pool: {len(out)} sentences ({sum(s == 'tatoeba' for s, _ in out)} Tatoeba)", flush=True)
    return out


def wordlist_rows(guard, rng, hosts, used):
    from nitpicky_eval.everyday_flags import channel_pairs
    pairs = [p for p in channel_pairs(True) if p[0] not in guard.bad_typos and p[1] not in guard.bad_words]
    rng.shuffle(pairs)
    by_word = {}
    for h, (src, t) in enumerate(hosts):
        if src == "tatoeba":
            for w in set(re.findall(r"(?<![A-Za-z'-])[a-z]+(?:'[a-z]+)?(?![A-Za-z'-])", t)):
                by_word.setdefault(w, []).append(h)
    rows, per_word = [], Counter()
    for wrong, right in pairs:
        if len(rows) >= WORDLIST_MAX or per_word[right] >= 3:
            continue
        free = [h for h in by_word.get(right, ())[:50] if h not in used]
        if not free:
            continue
        h = rng.choice(free)
        text = hosts[h][1]
        bad = re.sub(rf"(?<![A-Za-z'-]){re.escape(right)}(?![A-Za-z'-])", wrong, text, count=1)
        if bad != text and not guard.clash(bad):
            used.add(h)
            per_word[right] += 1
            rows.append({"input": bad, "target": text, "kind": "ev_wordlist", "source": "tatoeba"})
    print(f"word-list rows: {len(rows)} from {len(pairs)} training pairs", flush=True)
    return rows


def fce_rows(guard):
    from nitpicky_eval.everyday import fce_items
    from nitpicky_model.spell import find
    both = set(find("us").read_text(encoding="utf-8").split()) & set(find("gb").read_text(encoding="utf-8").split())
    rows = [{"input": r["text"], "target": r["fixed"], "kind": f"ev_fce_{r['kind']}", "source": "fce"} for r in fce_items(both)
            if r["doc"] not in guard.fce_essays and not guard.clash(r["text"]) and not guard.clash(r["fixed"])]
    print(f"FCE rows: {len(rows)}", flush=True)
    return rows


def build():
    rng = random.Random(2627)
    guard = Guard()
    hosts = pool(guard, rng)
    used = set()
    total = CURRENT_MIX
    errors_wanted = total - round(total * TWIN_SHARE)
    rows = wordlist_rows(guard, rng, hosts, used) + fce_rows(guard)
    kinds, weights = list(INJECT), list(INJECT.values())
    free = (h for h in range(len(hosts)) if h not in used)
    for h in free:
        if len(rows) >= errors_wanted:
            break
        src, text = hosts[h]
        nxt = hosts[h + 1][1] if h + 1 < len(hosts) and h + 1 not in used else None
        order = rng.choices(kinds, weights, k=4)
        bad, done = None, []
        for k in order:
            bad = inject(k, text, rng, guard, nxt)
            if bad:
                done.append(k)
                break
        if not bad:
            continue
        target = text + " " + nxt if done[0] == "fused" else text
        if done[0] == "fused":
            used.add(h + 1)
        if rng.random() < SECOND_ERROR:
            k2 = rng.choices([k for k in kinds if k != "fused"], [w for k, w in INJECT.items() if k != "fused"])[0]
            again = inject(k2, bad, rng, guard)
            if again and again != target:
                bad, done = again, done + [k2]
        if bad == target or guard.clash(bad) or guard.clash(target):
            continue
        used.add(h)
        rows.append({"input": bad, "target": target, "kind": "ev_" + "+".join(done), "source": src})
    rows = rows[:errors_wanted]
    twins = []
    for i in rng.sample(range(len(rows)), total - len(rows)):
        t = rows[i]["target"]
        lower = rng.random() < LOWER_SHARE
        twins.append({"input": t.lower() if lower else t, "target": t.lower() if lower else t, "kind": "ev_twin_lower" if lower else "ev_twin",
                      "source": rows[i]["source"], "of": i})
    every = rows + twins
    check(every, guard)
    print("rows by kind: " + ", ".join(f"{k} {v}" for k, v in Counter(r["kind"].split("+")[0] for r in every).most_common()), flush=True)
    easy = {i for i, r in enumerate(rows) if easy_only(r["input"], r["target"])}
    b_rows = [r for i, r in enumerate(rows) if i in easy] + [t for t in twins if t["of"] in easy]
    print(f"arm B: {len(easy)} easy-kind rows + {len(b_rows) - len(easy)} twins", flush=True)
    write(OUT / "everyday-pairs.jsonl", [json.dumps(r, ensure_ascii=False) for r in every])
    write(OUT / "everyday-easy-pairs.jsonl", [json.dumps(r, ensure_ascii=False) for r in b_rows])


def write(path, lines):
    Path(path).write_text("".join(l + "\n" for l in lines), encoding="utf-8", newline="\n")


def tag_all(workers=8):
    """Both pair files through Grammarly's preprocess (as gector_stage.tag), in parallel chunks; then the two training mixes."""
    import subprocess

    from nitpicky_eval.grammar import annotator

    from .gector_stage import PREPROCESS, tokens
    nlp = annotator().nlp
    for name, pairs in (("everyday", "everyday-pairs"), ("everyday-easy", "everyday-easy-pairs")):
        rows = [json.loads(l) for l in (OUT / f"{pairs}.jsonl").read_text(encoding="utf-8").splitlines()]
        procs, parts = [], []
        for c in range(workers):
            chunk, stem = rows[c::workers], OUT / f"{name}.part{c}"
            write(f"{stem}.src", [tokens(nlp, r["input"]) for r in chunk])
            write(f"{stem}.tgt", [tokens(nlp, r["target"]) for r in chunk])
            Path(f"{stem}.tagged").unlink(missing_ok=True)
            procs.append(subprocess.Popen([sys.executable, "-X", "utf8", str(PREPROCESS), "-s", f"{stem}.src", "-t", f"{stem}.tgt", "-o", f"{stem}.tagged"]))
            parts.append(stem)
        assert all(p.wait() == 0 for p in procs)
        lines = [l for stem in parts for l in Path(f"{stem}.tagged").read_text(encoding="utf-8").splitlines() if l.strip()]
        for stem in parts:
            for ext in ("src", "tgt", "tagged"):
                Path(f"{stem}.{ext}").unlink()
        write(OUT / f"{name}.train.tagged", lines)
        keep_only = sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in lines)
        print(f"{name}.train.tagged: {len(rows)} pairs, {len(lines)} tagged, {keep_only} all-$KEEP", flush=True)
    for name, base, extra in (("evmain", "web3h", "everyday"), ("web3hg25ev", "web3hg25", "everyday-easy")):
        lines = [l for f in (base, extra) for l in (OUT / f"{f}.train.tagged").read_text(encoding="utf-8").splitlines() if l.strip()]
        random.Random(61).shuffle(lines)
        write(OUT / f"{name}.train.tagged", lines)
        print(f"{name}.train.tagged: {len(lines)} rows", flush=True)


def check(rows, guard):
    """The self-check: no training input or target is a dev/test item or a near-duplicate of one."""
    bad = [r for r in rows if guard.clash(r["input"]) or guard.clash(r["target"])]
    assert not bad, f"{len(bad)} training rows clash with dev/test"


def selftest():
    guard = Guard(benchmarks=False)
    dev = [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines()]
    # every dev item, as written or fixed, and a near-duplicate of a long one (other case, punctuation, a word added at the end)
    assert all(guard.clash(r["text"]) and guard.clash(r["fixed"]) for r in dev)
    long = next(r["fixed"] for r in dev if len(key(r["fixed"])) > 60)
    assert guard.clash(long.upper().replace(",", "") + " Anyway, thanks.")
    assert not guard.clash("My cat sat on a warm blue mat this morning.")
    try:
        check([{"input": dev[0]["text"], "target": dev[0]["fixed"]}], guard)
        raise SystemExit("check() let a dev item through")
    except AssertionError:
        pass
    rng = random.Random(1)
    assert inject("lower_i", "I think I saw Tom.", rng, guard) in ("i think I saw Tom.", "I think i saw Tom.")
    assert inject("lower_i", "I am.", rng, guard) is None  # would leave no capital: all-lowercase is a style
    assert inject("small", "I want to go home.", rng, guard) == "I want go home."
    assert inject("apostrophe", "We don't know.", rng, guard) == "We dont know."
    assert inject("fused", "I'm tired.", rng, guard, "Let's go home.") in ("I'm tired let's go home.", "I'm tired, let's go home.")
    real = inject("realword", "We were doing fine.", rng, guard)
    assert real and real != "We were doing fine." and all(known(w) for w in re.findall(r"[a-z]+", real))
    assert not common("kew") and common("dong")
    typo = inject("transpose", "Literally everyone came.", rng, guard)
    assert typo and not all(known(w) for w in re.findall(r"[a-z]+", typo.lower()))
    assert "dong" in {f for _, f in slips("doing")} and "teh" in {f for _, f in slips("the")}
    assert widened_kind("dong", "doing") and widened_kind("our", "want our") and widened_kind("", "the")
    assert not widened_kind("dog", "Dog") and not widened_kind("our", "really our") and not widened_kind("cach", "catch")
    assert not widened_kind("house", "horse power")
    print("selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "build": build, "tag": tag_all}[sys.argv[1]]()
