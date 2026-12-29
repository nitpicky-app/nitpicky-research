"""Training rows for the real-word slip detector (is this word a slip for another dictionary word?).

Each row is {"text", "slips": [[start, end], ...], "source"}; every other word is "ok". Sources (never everyday dev/test text, the
kinds set, the GitHub Typo Corpus or any commercial tool's output; the Guard on every row):
- FCE train (minus heldout.json's essays) and W&I train, annotator 0: every edit applied except R:SPELL / R:OTHER one-word edits
  whose source is a lowercase dictionary word for another (slip()), which stay in and are labelled;
- Stack Exchange third-party fixes (SE2's deduped rows, data/se2/se-rows.{src,tgt}) the same way; their unchanged rows are clean;
- human real-word pairs from the typo lists' training shares (everyday_flags.channel_pairs(False), the typo a common dictionary
  word) swapped into clean host sentences;
- clean casual human text (Tatoeba 2010-2021, Stack Exchange edited sentences; Reddit and Discord messages of users
  casual_real never samples, Reddit threads with no sampled author; no Twitter, every Twitter user is eligible there): SLIP_SHARE of
  them get one real-word slip from the channel model (data/spell_channel.json), the rest stay clean.
Rows are also kept off casual-real dev and the fiction/casual style sets by text key.

uv run --extra models python -m nitpicky_data.realword_data selftest
uv run --extra models python -m nitpicky_data.realword_data build      (-> data/realword/{train,dev}.jsonl, meta.json)
uv run --extra models python -m nitpicky_data.realword_data clean      (-> data/clean/realword/: no FCE, W&I, Birkbeck or chat
                                                                        messages; the slips drawn with the clean typo table, data/clean/spell_channel.json)
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

OUT = Path("data/realword")
SLIP_SHARE = 0.20      # host sentences that get one injected slip (~1 slip per 70-90 words over the casual rows: native density)
POOL_MAX = 150_000     # Tatoeba + Stack Exchange edited sentences
CHAT_MAX = {"reddit": 40_000, "discord": 30_000}
PER_PAIR_WORD = 3      # human pairs: hosts per correct word
ALPHA = re.compile(r"[a-z]+")


def slip(src, fix, guard, kind="R:SPELL"):
    """A lowercase dictionary word written for another dictionary word: 1-2 edits apart (R:OTHER: 1, learners' word choices are
    mostly further) or a sound-alike pair, not a US/GB variant, no held-out word or misspelling."""
    from rapidfuzz.distance import OSA

    from nitpicky_eval.easy_merge import SOUND
    from nitpicky_eval.everyday_mlm import dialect_swap
    from nitpicky_model.spell import known
    f = fix.lower()
    if not (ALPHA.fullmatch(src) and ALPHA.fullmatch(f)) or src == f or not (known(src) and known(f)):
        return False
    if src in guard.bad_typos or src in guard.bad_words or f in guard.bad_words or dialect_swap(src, f):
        return False
    return OSA.distance(src, f) <= (1 if kind == "R:OTHER" else 2) or any(src in g and f in g for g in SOUND)


def located(toks, idx):
    """detok(toks) and the char spans of toks[i] for i in idx; None when a slip can't be placed one-to-one."""
    from nitpicky_eval.everyday import detok
    text = detok(" ".join(toks))
    spans = []
    for i in idx:
        w = toks[i]
        hits = [m.span() for m in re.finditer(rf"(?<![\w']){w}(?![\w'])", text)]
        if len(hits) != sum(t == w for t in toks):
            return None
        spans.append(list(hits[sum(t == w for t in toks[:i])]))
    return {"text": text, "slips": spans}


def m2_rows(path, guard, held=None):
    from nitpicky_eval.everyday import fce_essay_ids
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    essays = fce_essay_ids(path) if held is not None else [None] * len(blocks)
    for essay, block in zip(essays, blocks):
        if held is not None and (essay is None or f"fce:{essay}" in held):
            continue
        lines = block.split("\n")
        toks = lines[0][2:].split()
        edits, slips = [], []
        for a in lines[1:]:
            span, kind, fix, *_, who = a[2:].split("|||")
            s, e = map(int, span.split())
            if who != "0" or kind == "noop" or s < 0:
                continue
            if kind in ("R:SPELL", "R:OTHER") and e == s + 1 and " " not in fix and slip(toks[s], fix, guard, kind):
                slips.append(s)
            else:
                edits.append((s, e, fix.split()))
        if any(s <= x < max(e, s + 1) for s, e, _ in edits for x in slips):
            continue
        out, idx = list(toks), sorted(slips)
        for s, e, fix in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
            out[s:e] = fix
            idx = [i + len(fix) - (e - s) if i >= e else i for i in idx]
        row = located(out, idx) if out else None
        if row and 3 <= len(row["text"].split()) <= 60:
            yield row


def se_rows(guard):
    src = Path("data/se2/se-rows.src").read_text(encoding="utf-8").splitlines()
    tgt = Path("data/se2/se-rows.tgt").read_text(encoding="utf-8").splitlines()
    for s, t in zip(src, tgt):
        a, b = s.split(), t.split()
        out, idx = list(b), []
        for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "replace" and i2 - i1 == j2 - j1:
                for k in range(i2 - i1):
                    if slip(a[i1 + k], b[j1 + k], guard):
                        out[j1 + k] = a[i1 + k]
                        idx.append(j1 + k)
        row = located(out, idx)
        if row and 3 <= len(row["text"].split()) <= 60:
            yield row


_FORMS = {}


def forms(w, guard):
    """[(form, P(form | w))]: w's real-word slips by the channel model: common lowercase dictionary words one edit away (two-edit
    forms carry little of the channel's mass and cost a lexicon search each) or sound-alikes, no US/GB variant, no held-out
    misspelling."""
    if w not in _FORMS:
        from nitpicky_eval.easy_merge import SOUND
        from nitpicky_eval.everyday_mlm import dialect_swap
        from nitpicky_model.spell import channel_logp, one_edit

        from .everyday_data import common
        cands = one_edit(w) | {c for g in SOUND if w in g for c in g} - {w}
        _FORMS[w] = [(f, math.exp(channel_logp(f, w))) for f in sorted(cands)
                     if ALPHA.fullmatch(f) and common(f) and f not in guard.bad_typos and not dialect_swap(w, f)]
    return _FORMS[w]


def inject(text, rng, guard):
    """One channel-model slip on one of six random words (3+ letters, lowercase, not held out), or None."""
    from .everyday_data import words_in
    spots = words_in(text, guard)
    rng.shuffle(spots)
    opts = [(m, f, p) for m in spots[:6] for f, p in forms(m.group(), guard)]
    if not opts:
        return None
    m, f, _ = rng.choices(opts, [p for _, _, p in opts])[0]
    return {"text": text[:m.start()] + f + text[m.end():], "slips": [[m.start(), m.start() + len(f)]]}


def chat_hosts(rng):
    """Reddit and Discord messages casual_real can never have sampled: users picked() rejects, and (Reddit) threads no picked
    author wrote in; usable() as casual_real filters them; bot authors out."""
    import glob

    import pyarrow.parquet as pq

    from nitpicky_eval import casual_real as cr
    cached = OUT / "chat-hosts.json"
    if cached.exists():
        return [tuple(x) for x in json.loads(cached.read_text(encoding="utf-8"))]
    bad = set()
    for p in sorted(glob.glob(str(cr.CASUAL / "reddit-comments/data/*.parquet"))):
        for batch in pq.ParquetFile(p).iter_batches(columns=["author", "link_id"], batch_size=65536):
            bad |= {link for u, link in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()) if u and cr.picked("reddit", u)}
    out = []
    for source, stream in (("reddit", cr.reddit()), ("discord", cr.discord())):
        got = []
        for u, thread, text, _, _, bot in stream:
            if bot or u is None or cr.picked(source, u) or (thread is not None and thread in bad):
                continue
            text = text.strip()
            if cr.usable(text) is None:
                got.append(text)
            if len(got) >= 3 * CHAT_MAX[source]:
                break
        rng.shuffle(got)
        out += [(source, t) for t in got[:CHAT_MAX[source]]]
        print(f"{source}: {len(got)} usable read, {min(len(got), CHAT_MAX[source])} kept", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(out), encoding="utf-8")
    return out


def build(clean=False):
    from nitpicky_eval import casual_real as cr
    from nitpicky_eval.everyday import key
    from nitpicky_eval.everyday_flags import channel_pairs
    from nitpicky_eval.everyday_mlm import FCE_TRAIN, WI_TRAIN

    from .everyday_data import Guard, common, pool
    rng = random.Random(1128)
    guard = Guard()
    held = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["fce_essays"])
    block = {key(r["text"]) for r in cr.rows_of("dev")} | {key(l) for p in cr.STYLE_SETS if Path(p).exists()
                                                            for l in Path(p).read_text(encoding="utf-8").splitlines()}
    seen, rows, n = set(), [], Counter()

    def add(row, source):
        k = key(row["text"])
        if not k or k in seen or k in block or guard.clash(row["text"]):
            n[source + " dropped"] += 1
            return False
        seen.add(k)
        rows.append({**row, "source": source})
        n[source] += 1
        n[source + " slips"] += len(row["slips"])
        return True

    out = Path("data/clean/realword") if clean else OUT
    if clean:
        from nitpicky_model import spell
        spell.FILES["channel"] = ["spell_channel.json", "data/clean/spell_channel.json"]
    fixes = [("se-fixes", se_rows(guard))] if clean else [("fce", m2_rows(FCE_TRAIN, guard, held)), ("wi", m2_rows(WI_TRAIN, guard)), ("se-fixes", se_rows(guard))]
    for name, it in fixes:
        for row in it:
            add(row, name)
        print(dict(n), flush=True)
    hosts = pool(guard, rng)[:POOL_MAX * 3 // 2] if clean else pool(guard, rng)[:POOL_MAX] + chat_hosts(rng)
    rng.shuffle(hosts)
    by_word, used = defaultdict(list), set()
    for h, (_, t) in enumerate(hosts):
        for w in set(re.findall(r"(?<![A-Za-z'-])[a-z]+(?![A-Za-z'-])", t)):
            by_word[w].append(h)
    pairs = sorted({(t, r) for t, r in channel_pairs(False, clean) if common(t) and slip(t, r, guard)})
    rng.shuffle(pairs)
    per_word = Counter()
    for wrong, right in pairs:
        free = [h for h in by_word.get(right, ())[:50] if h not in used]
        if per_word[right] >= PER_PAIR_WORD or not free:
            continue
        h = rng.choice(free)
        text = hosts[h][1]
        m = re.search(rf"(?<![A-Za-z'-]){right}(?![A-Za-z'-])", text)
        if add({"text": text[:m.start()] + wrong + text[m.end():], "slips": [[m.start(), m.start() + len(wrong)]]}, "pairs-" + hosts[h][0]):
            used.add(h)
            per_word[right] += 1
    for h, (src, t) in enumerate(hosts):
        if h in used:
            continue
        row = inject(t, rng, guard) if rng.random() < SLIP_SHARE else None
        add(row or {"text": t, "slips": []}, src)
    rng.shuffle(rows)
    k = len(rows) // 50
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("dev", rows[:k]), ("train", rows[k:])):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
    words = sum(len(r["text"].split()) for r in rows)
    slips = sum(len(r["slips"]) for r in rows)
    meta = {"rows": len(rows), "slips": slips, "words": words, "words per slip": round(words / max(slips, 1), 1), "counts": n}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


def selftest():
    from types import SimpleNamespace
    guard = SimpleNamespace(bad_words={"held"}, bad_typos=set())
    assert slip("form", "from", guard) and slip("there", "their", guard) and slip("loose", "lose", guard)
    assert not slip("colour", "color", guard) and not slip("Form", "from", guard) and not slip("form", "form", guard)
    assert not slip("big", "large", guard, "R:OTHER") and not slip("hold", "held", guard) and not slip("frm", "from", guard)
    got = located("I want to form a team , not from a team .".split(), [3])
    assert got["text"] == "I want to form a team, not from a team." and got["text"][slice(*got["slips"][0])] == "form", got
    assert located("the cat and the dog".split(), [3])["slips"] == [[12, 15]]
    assert located("do n't do it".split(), [0]) is None  # "do" glued into "don't": can't place it one-to-one
    rng = random.Random(0)
    for _ in range(20):
        r = inject("We walked along the river after dinner yesterday.", rng, guard)
        s, e = r["slips"][0]
        assert r["text"][:s] + r["text"][e:] != r["text"] and r["text"][s:e].isalpha(), r
    print("realword_data selftest ok")


if __name__ == "__main__":
    {"build": build, "clean": lambda: build(clean=True), "selftest": selftest}[sys.argv[1]]()
