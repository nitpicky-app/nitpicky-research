"""Delete-and-restore and confusion-set data on clean casual HUMAN text.

Closed-class deletions (the, to, is, and ...) and confusion-set swaps (their/there ...) on hosts that a strong tagger leaves unchanged;
a corruption is kept only if ERRANT types it as the intended edit AND the LM reads it worse than the original (SmolLM2-135M, log P(original)
- log P(corrupted) >= 1.0). Targets are the writer's own sentences. Stage 1 = 72% no-change, stage 3 = 90% no-change, stage 2 = SE2's own file.
Nothing is trained here.

uv run --extra models python -m nitpicky_data.mc2 selftest            (no models, no data)
uv run --extra models python -m nitpicky_data.mc2 hosts               -> data/mc2/hosts.raw.jsonl   (pools, exclusions)
uv run --extra models python -m nitpicky_data.mc2 clean               -> data/mc2/hosts.clean.jsonl (SE2 tagger leaves them unchanged)
uv run --extra models python -m nitpicky_data.mc2 corrupt             -> data/mc2/rows.{s1,s3,dev}.jsonl, report.json
uv run --extra models python -m nitpicky_data.mc2 build               -> data/job-mc2/ (tagged files, jobs.json), data/mc2/rwd.jsonl
"""
import hashlib
import json
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("data/mc2")
JOB = Path("data/job-mc2")
SEED = 2012
SIZES = {"tatoeba": 45_000, "nt1": 60_000, "se": 30_000}
SPLIT = (("s1", 0.60), ("s3", 0.30), ("dev", 0.05), ("reserve", 0.05))
SHARE = {"s1": 0.28, "s3": 0.10, "dev": 0.28}  # corrupted rows per stage (72% / 90% / 72% no-change)
NEG_SHARE = 0.20            # at least this share of the no-change rows hold a confusion-set word
DELETE_SHARE = 0.60         # of corruptions; the rest are swaps
TWO = 0.20                  # corrupted rows with two corruptions
TRIES = 3                   # candidates tried per host
MARGIN = 1.0                # log P(original) - log P(corrupted), nats
COMMA_CAP = 0.15            # of deletions
CLASSES = {"DET": ("the a an", 669), "PREP": ("to of in on for at with by from about into", 168), "PRON": ("i you he she it we they", 94),
           "VERB": ("is are was were be been am have has had do does did will would can could", 149), "CONJ": ("and that but or", 63),
           "COMMA": (",", 1684)}  # weights: M:* counts of data/eg1/measure.json "se_types" (M:VERB + M:VERB:TENSE for VERB)
TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|,")


def weights():
    """Class weights by native frequency; the comma at most COMMA_CAP of the deletions."""
    w = {k: float(v[1]) for k, v in CLASSES.items()}
    others = sum(v for k, v in w.items() if k != "COMMA")
    w["COMMA"] = min(w["COMMA"], COMMA_CAP / (1 - COMMA_CAP) * others)
    return w


def delete_candidates(text):
    """[(class, start, end, cut, new_text)]: every closed-class token except the sentence's first (and not inside quotes or brackets);
    cut = the (start, end) removed (the word and one neighbouring space; the comma alone)."""
    toks = list(TOKEN.finditer(text))
    out = []
    for n, m in enumerate(toks):
        before = text[:m.start()]
        if n == 0 or before.count('"') % 2 or before.count("(") > before.count(")"):
            continue
        w = m.group().lower()
        for cls, (words, _) in CLASSES.items():
            if w in words.split():
                if cls == "COMMA":
                    cut = (m.start(), m.end())
                elif text[m.end():m.end() + 1] == " ":
                    cut = (m.start(), m.end() + 1)
                elif text[m.start() - 1:m.start()] == " ":
                    cut = (m.start() - 1, m.end())
                else:
                    continue
                out.append((cls, m.start(), m.end(), cut, text[:cut[0]] + text[cut[1]:]))
    return out


def members():
    """{word: [other members]} of the frozen confusion sets (apostrophes straight)."""
    from nitpicky_eval.mc1 import confusion_members
    return {k: sorted(v) for k, v in confusion_members().items()}


def cased(old, new):
    return new.upper() if len(old) > 1 and old.isupper() else new[:1].upper() + new[1:] if old[:1].isupper() else new


def swap_candidates(text, mem):
    """[(word, start, end, replacement, new_text)] for every confusion-set token and every other member of its set."""
    out = []
    for m in TOKEN.finditer(text):
        w = m.group().replace("’", "'")
        for other in mem.get(w.lower(), ()):
            rep = cased(m.group(), other)
            out.append((m.group(), m.start(), m.end(), rep, text[:m.start()] + rep + text[m.end():]))
    return out


def pick_delete(text, rng, w):
    """One deletion candidate drawn by class weight, then uniformly inside the class (None if the host has none)."""
    cand = delete_candidates(text)
    classes = sorted({c[0] for c in cand})
    if not classes:
        return None
    cls = rng.choices(classes, [w[c] for c in classes])[0]
    c = rng.choice([x for x in cand if x[0] == cls])
    return {"op": "delete", "class": cls, "start": c[1], "end": c[2], "word": text[c[1]:c[2]], "replacement": "", "cut": list(c[3]), "new": c[4]}


def pick_swap(text, rng, mem):
    cand = swap_candidates(text, mem)
    if not cand:
        return None
    old, s, e, rep, new = rng.choice(cand)
    return {"op": "swap", "class": "SWAP", "start": s, "end": e, "word": old, "replacement": rep, "cut": [s, e], "new": new}


def candidates(text, rng, w, mem, want):
    """Up to TRIES distinct single corruptions of `want` ("delete" / "swap"; falls back to the other kind when the host has none)."""
    out, seen = [], set()
    for _ in range(TRIES * 3):
        kind = want if (len(out) == 0 or rng.random() < 0.8) else ("swap" if want == "delete" else "delete")
        c = pick_delete(text, rng, w) if kind == "delete" else pick_swap(text, rng, mem)
        if c is None:
            c = pick_swap(text, rng, mem) if kind == "delete" else pick_delete(text, rng, w)
        if c and c["new"] not in seen and c["new"] != text:
            seen.add(c["new"])
            out.append(c)
        if len(out) >= TRIES:
            break
    return out


def combine(text, a, b):
    """Two corruptions of the same original applied together (a, b = candidate dicts on `text`), or None if their cuts touch or sit
    within 3 characters of each other."""
    a, b = sorted((a, b), key=lambda c: c["cut"][0])
    if b["cut"][0] < a["cut"][1] + 3:
        return None
    ins = lambda c: c["replacement"] if c["op"] == "swap" else ""
    return text[:a["cut"][0]] + ins(a) + text[a["cut"][1]:b["cut"][0]] + ins(b) + text[b["cut"][1]:]


def slip_span(corrupted, rep, start):
    """[start, end] of the swapped word in the corrupted text (the first occurrence at or after `start` minus any earlier shift)."""
    i = corrupted.find(rep, max(0, start - 8))
    return [i, i + len(rep)] if i >= 0 else None


# --- hosts ---------------------------------------------------------------------------------------------------------------------

def blocker():
    """(guard, blocked keys, reserved-site hashed keys): every evaluated set's keys (dev halves only; the test halves are never opened)."""
    from nitpicky_eval.everyday import key
    from nitpicky_eval.pf import rows_of

    from . import eg1
    from .everyday_data import Guard
    from .open_set import test_sentences
    guard, keys = Guard(), eg1.protected()
    test_site = set(Path("data/se2/test-site-keys.txt").read_text(encoding="utf-8").split())
    blocked = set().union(*keys.values()) | test_sentences()
    for name in ("dev", "kinds-dev"):
        blocked |= {key(r[f]) for r in rows_of(name) for f in ("text", "fixed")}
    blocked.discard("")
    return guard, blocked, test_site


def hosts():
    from nitpicky_eval.everyday import key

    from .se2 import h
    from .sources import tatoeba
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    guard, blocked, test_site = blocker()
    taken = {key(t) for t in Path("data/se2/se-rows.tgt").read_text(encoding="utf-8").splitlines()}
    pools = {
        "tatoeba": [t for _, t in tatoeba() if t.isascii() and 3 <= len(t.split()) <= 30],
        "nt1": [json.loads(l)["text"] for l in Path("data/nt1/pool.jsonl").read_text(encoding="utf-8").splitlines()],
        "se": [json.loads(l)["text"] for p in sorted(Path("data/se2/unchanged").glob("*.jsonl")) for l in p.read_text(encoding="utf-8").splitlines()],
    }
    pools["se"] = [t for t in pools["se"] if key(t) not in taken]
    seen, out, hits = set(), [], Counter()
    for src, texts in pools.items():
        rng.shuffle(texts)
        got = 0
        for t in texts:
            k = key(t)
            if got >= SIZES[src] or not k or not 3 <= len(t.split()) <= 30 or not t.isascii() or k in seen:
                continue
            if k in blocked or guard.clash(t) or h(k) in test_site:
                hits["protected"] += 1
                continue
            seen.add(k)
            out.append({"source": src, "text": t})
            got += 1
        print(f"{src}: {len(texts)} in pool, {got} kept", flush=True)
    rng.shuffle(out)
    (OUT / "hosts.raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"hosts: {len(out)}, dropped as protected: {hits['protected']}")


# --- casual hosts -------------------------------------------------------------------------------------------
CASUAL_N = 10_000           # hosts a source
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def sliced(source, user):
    """MC2's own deterministic user slice (a quarter of the eligible users)."""
    return int(hashlib.sha256(f"mc2:{source}:{user}".encode()).hexdigest(), 16) % 4 == 0


def picked(source, user):
    """casual_real.picked, copied so that it stays in force while casual() patches the module's own (selftest compares the two)."""
    from nitpicky_eval import casual_real as cr
    return int(hashlib.sha256(f"{source}:{user}".encode()).hexdigest(), 16) % cr.RATE[source] == 0


def eligible(source, user, dev_users=frozenset()):
    """May this user's messages be a casual host? Never a user casual_real's builder could select into dev or test: Reddit / Discord
    drop every `picked` user; Twitter (every user is picked) keeps only users whose half (a hash of the name alone, as half_for) is dev
    and that are not in the built dev half. A test-half user can never pass."""
    from nitpicky_eval.everyday import half_of
    if source == "twitter":
        name = f"twitter:user:{user}"
        return half_of(name) == "dev" and hashlib.sha256(name.encode()).hexdigest()[:12] not in dev_users  # no MC2 slice: Twitter has few users per tweet
    return not picked(source, user) and sliced(source, user)


def casual_stream(source, dev_users):
    """casual_real's own stream for a source, restricted to eligible users (and, for Reddit, to threads no picked user wrote in)."""
    from nitpicky_eval import casual_real as cr
    streams = {"reddit": cr.reddit, "twitter": cr.twitter, "discord": cr.discord}
    bad_threads = set()
    if source == "reddit":  # pass 1: threads a picked user wrote in (the only ones the builder can put in dev or test)
        import glob

        import pyarrow.parquet as pq
        for path in sorted(glob.glob(str(cr.CASUAL / "reddit-comments/data/*.parquet"))):
            for b in pq.ParquetFile(path).iter_batches(columns=["author", "link_id"], batch_size=65536):
                bad_threads |= {l for u, l in zip(b.column(0).to_pylist(), b.column(1).to_pylist()) if u is not None and picked("reddit", u)}
    ok = {}
    for rec in streams[source]():
        u = rec[0]
        if u is None:
            continue
        if u not in ok:
            ok[u] = eligible(source, u, dev_users)
        if ok[u] and rec[1] not in bad_threads:
            yield rec


def casual(n=str(CASUAL_N)):
    """-> data/mc2/hosts.casual.raw.jsonl: {"source", "text"} only (no user, thread, id or time)."""
    from nitpicky_eval import casual_real as cr
    from nitpicky_eval.everyday import key
    guard, blocked, test_site = blocker()
    from .se2 import h
    dev_users = {json.loads(l)["user"] for l in Path("data/casual_real/dev.jsonl").read_text(encoding="utf-8").splitlines()}
    real = cr.picked
    cr.picked = lambda source, user: True  # candidates() keeps `picked` users only: here every streamed user is already eligible (eligible() uses mc2.picked)
    cr.RESERVOIR = 3
    rng, out, seen, drops = random.Random(SEED), [], set(), defaultdict(Counter)
    try:
        for source in ("reddit", "twitter", "discord"):
            t0 = time.time()
            pool = cr.candidates(source, casual_stream(source, dev_users), drops)
            rng.shuffle(pool)
            per_thread, got, kept = Counter(), 0, []
            for r in pool:
                t = r["text"].translate(QUOTES).strip()
                k = key(t)
                if (not t.isascii() or not 3 <= len(t.split()) <= 30 or re.search(r"https?:|www\.|[@#]|\\|[<>]", t) or not k or k in seen
                        or r["thread"] and per_thread[r["thread"]] >= 3):
                    continue
                if k in blocked or guard.clash(t) or h(k) in test_site:
                    drops[source]["protected"] += 1
                    continue
                seen.add(k)
                per_thread[r["thread"]] += bool(r["thread"])
                kept.append({"source": source, "text": t})
                if len(kept) >= int(n):
                    break
            out += kept
            print(f"{source}: {len(pool)} usable candidates, {len(kept)} hosts; users read {drops[source]['users read']} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        cr.picked = real
    rng.shuffle(out)
    (OUT / "hosts.casual.raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"casual hosts: {len(out)}")


CLEAN_PROB = {"": 0.5, ".casual": 0.3}  # error probability of the hidden-error filter by host set


def clean(tag="", batch=2000):
    """Keep a host only if the SE2 tagger proposes nothing on it except case-only edits (error probability 0.5, no keep bias)."""
    from nitpicky_eval.mc import tagger
    rows = [json.loads(l) for l in (OUT / f"hosts{tag}.raw.jsonl").read_text(encoding="utf-8").splitlines()]
    t, kept, t0 = tagger(), [], time.time()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        found = t.correct([r["text"] for r in part], keep_confidence=0.0, min_error_prob=CLEAN_PROB[tag], batch_size=64)
        for r, fixes in zip(part, found):
            if all(r["text"][f["start"]:f["end"]].lower() == f["replacement"].lower() for f in fixes):
                kept.append(r)
        print(f"{i + len(part)}/{len(rows)}: {len(kept)} clean ({time.time() - t0:.0f} s)", flush=True)
    (OUT / f"hosts{tag}.clean.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"clean hosts: {len(kept)} of {len(rows)}; by source {dict(Counter(r['source'] for r in kept))}")


# --- corruption ----------------------------------------------------------------------------------------------------------------

def stage_of(text):
    """Stage of a host by a hash of its text (disjoint stages, no seed dependence)."""
    x = int(hashlib.sha1(text.encode()).hexdigest(), 16) % 1000 / 1000
    acc = 0.0
    for name, share in SPLIT:
        acc += share
        if x < acc:
            return name
    return SPLIT[-1][0]


def lm_ok(items, mc1):
    """items [(original, candidate dict)] -> margins log P(original) - log P(new), batched and cached."""
    texts = [o for o, _ in items] + [c["new"] for _, c in items]
    lp = mc1.lm_logp(texts)
    n = len(items)
    return [lp[i] - lp[n + i] for i in range(n)]


def errant_ok(a, text, cand):
    """ERRANT types the pair as exactly the intended edit(s): a deletion = one M:* edit, a swap = one R:* edit."""
    from nitpicky_data.eg1 import types_of
    got = types_of(a, cand["new"], a.parse(text, True))  # the training pair: input = corrupted, target = the writer's sentence
    ok = len(got) == 1 and got[0].startswith("M:" if cand["op"] == "delete" else "R:")
    return ok, got


def corrupt(tag=""):
    from nitpicky_eval import mc1
    from nitpicky_eval.grammar import annotator
    mc1.CACHE = OUT / "cache"
    mc1.CACHE.mkdir(parents=True, exist_ok=True)
    mem, w, a = members(), weights(), annotator()
    rng = random.Random(SEED)
    hosts_ = [json.loads(l) for l in (OUT / f"hosts{tag}.clean.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {name: [r for r in hosts_ if stage_of(r["text"]) == name] for name, _ in SPLIT}
    report = {"hosts_clean": len(hosts_), "hosts_by_stage": {k: len(v) for k, v in by.items()}, "stages": {}}
    samples = []
    t0 = time.time()
    for stage in ("s1", "s3", "dev"):
        hs = by[stage][:]
        rng.shuffle(hs)
        want_c = round(SHARE[stage] * len(hs))
        rows, rej, used = [], Counter(), set()
        pos = 0
        while sum(1 for r in rows if r["ops"]) < want_c and pos < len(hs):
            chunk = hs[pos:pos + 1500]
            pos += len(chunk)
            plan = []
            for r in chunk:
                kind = "delete" if rng.random() < DELETE_SHARE else "swap"
                plan.append((r, kind, candidates(r["text"], rng, w, mem, kind)))
            flat = [(r["text"], c) for r, _, cs in plan for c in cs]
            margins = iter(lm_ok(flat, mc1)) if flat else iter(())
            for r, kind, cs in plan:
                if sum(1 for x in rows if x["ops"]) >= want_c:
                    break
                good = []
                for c in cs:
                    m = next(margins)
                    if m < MARGIN:
                        rej["LM does not read it worse"] += 1
                        continue
                    ok, got = errant_ok(a, r["text"], c)
                    if not ok:
                        rej["ERRANT type " + ("/".join(got) or "none")[:20]] += 1
                        continue
                    good.append((c, m))
                if not good:
                    rej["no candidate left"] += 1
                    continue
                c, m = good[0]
                text, ops = c["new"], [dict(c, margin=round(m, 2))]
                if len(good) > 1 and rng.random() < TWO:
                    both = combine(r["text"], good[0][0], good[1][0])
                    if both and both != r["text"]:
                        text, ops = both, [dict(good[0][0], margin=round(good[0][1], 2)), dict(good[1][0], margin=round(good[1][1], 2))]
                for o in ops:
                    o.pop("new", None)
                rows.append({"input": text, "target": r["text"], "ops": ops, "source": r["source"], "stage": stage})
                used.add(r["text"])
            print(f"{stage}: {pos}/{len(hs)} hosts tried, {sum(1 for x in rows if x['ops'])}/{want_c} corrupted ({time.time() - t0:.0f} s)", flush=True)
        # no-change rows: the hosts not corrupted; at least NEG_SHARE of them hold a confusion-set word
        n_clean = round(len([x for x in rows if x["ops"]]) * (1 - SHARE[stage]) / SHARE[stage])
        rest = [r for r in hs if r["text"] not in used]
        neg = [r for r in rest if any(TOKEN_LOWER(m_) in mem for m_ in TOKEN.findall(r["text"]))]
        in_neg = {id(r) for r in neg}
        plain = [r for r in rest if id(r) not in in_neg]
        n_neg = min(len(neg), max(round(NEG_SHARE * n_clean), n_clean - len(plain)))
        take = neg[:n_neg] + plain[:n_clean - n_neg]
        rng.shuffle(take)
        rows += [{"input": r["text"], "target": r["text"], "ops": [], "source": r["source"], "stage": stage} for r in take]
        rng.shuffle(rows)
        (OUT / f"rows.{stage}{tag}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        ch = [r for r in rows if r["ops"]]
        report["stages"][stage] = {
            "hosts": len(hs), "rows": len(rows), "corrupted": len(ch), "no_change": len(rows) - len(ch), "no_change_share": round(1 - len(ch) / max(len(rows), 1), 4),
            "no_change_with_confusion_word": sum(1 for r in rows if not r["ops"] and any(TOKEN_LOWER(m_) in mem for m_ in TOKEN.findall(r["input"]))),
            "ops": dict(Counter(o["op"] for r in ch for o in r["ops"])), "classes": dict(Counter(o["class"] for r in ch for o in r["ops"])),
            "two_corruptions": sum(len(r["ops"]) == 2 for r in ch), "by_source": dict(Counter(r["source"] for r in rows)),
            "mean_margin": round(sum(o["margin"] for r in ch for o in r["ops"]) / max(sum(len(r["ops"]) for r in ch), 1), 2), "rejected": dict(rej)}
        samples += [r for r in ch if r["stage"] == stage][:10]
    report["sample_30"] = [{"input": r["input"], "target": r["target"], "ops": [(o["op"], o["class"], o["word"], o["replacement"], o["margin"]) for o in r["ops"]]}
                           for r in random.Random(7).sample(samples, min(30, len(samples)))]
    (OUT / f"report{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_30"}, indent=1))


def TOKEN_LOWER(w):
    return w.replace("’", "'").lower()


# --- build -----------------------------------------------------------------------------------------------------------------------

def tag_parallel(rows, stem, nlp, workers=6):
    """Grammarly's preprocess (the open-source converter) on `workers` chunks at once, as eg1.tag_parallel; row order is not kept."""
    import subprocess

    from .gector_stage import PREPROCESS, tokens
    procs, stems = [], [OUT / f"{stem}.part{c}" for c in range(workers)]
    for c, p in enumerate(stems):
        chunk = rows[c::workers]
        Path(f"{p}.src").write_text("".join(tokens(nlp, r["input"]) + "\n" for r in chunk), encoding="utf-8")
        Path(f"{p}.tgt").write_text("".join(tokens(nlp, r["target"]) + "\n" for r in chunk), encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-X", "utf8", str(PREPROCESS), "-s", f"{p}.src", "-t", f"{p}.tgt", "-o", f"{p}.tagged"]))
    assert all(p.wait() == 0 for p in procs)
    lines = [l for p in stems for l in Path(f"{p}.tagged").read_text(encoding="utf-8").splitlines() if l.strip()]
    for p in stems:
        for ext in ("src", "tgt", "tagged"):
            Path(f"{p}.{ext}").unlink(missing_ok=True)
    return lines


def parts(stage):
    """Every row file of a stage: rows.<stage>.jsonl (the first hosts) and rows.<stage>.casual.jsonl (the casual hosts, if built)."""
    out = []
    for f in (OUT / f"rows.{stage}.jsonl", OUT / f"rows.{stage}.casual.jsonl"):
        if f.exists():
            out += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
    return out


def counts():
    """Per stage and source: rows, corrupted, no-change; written into report.json by build."""
    got = {}
    for stage in ("s1", "s3", "dev"):
        rows = parts(stage)
        by = {}
        for src in sorted({r["source"] for r in rows}):
            rs = [r for r in rows if r["source"] == src]
            by[src] = {"rows": len(rs), "corrupted": sum(bool(r["ops"]) for r in rs), "no_change": sum(not r["ops"] for r in rs)}
        ch = sum(bool(r["ops"]) for r in rows)
        ops = [o for r in rows for o in r["ops"]]
        got[stage] = {"rows": len(rows), "corrupted": ch, "no_change_share": round(1 - ch / max(len(rows), 1), 4),
                      "deletion_share": round(sum(o["op"] == "delete" for o in ops) / max(len(ops), 1), 4), "by_source": by}
    return got


def build():
    from nitpicky_eval.grammar import annotator
    nlp = annotator().nlp
    shutil.rmtree(JOB, ignore_errors=True)
    shutil.copytree("data/job-se2", JOB, ignore=shutil.ignore_patterns("dataset-metadata.json"))
    report = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    for stage in ("s1", "s3", "dev"):
        rows = parts(stage)
        lines = tag_parallel(rows, f"mc2-{stage}", nlp)
        random.Random(SEED).shuffle(lines)
        (JOB / f"mc2.{stage}.tagged").write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["stages"][stage]["tagged"] = len(lines)
        report["stages"][stage]["tagged_all_keep"] = sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in lines)
        print(f"{stage}: {len(lines)} tagged ({report['stages'][stage]['tagged_all_keep']} all-$KEEP)", flush=True)
    # the real-word detector's rows (RWD1 format): swap rows with the slip span, and the no-change rows as clean text
    mem, rwd = members(), []
    for stage in ("s1", "s3"):
        for r in parts(stage):
            if not r["ops"]:
                rwd.append({"text": r["input"], "slips": [], "source": "mc2-clean"})
            elif all(o["op"] == "swap" for o in r["ops"]):
                spans = [slip_span(r["input"], o["replacement"], o["start"]) for o in r["ops"]]
                if all(spans):
                    rwd.append({"text": r["input"], "slips": spans, "source": "mc2-swap"})
    (OUT / "rwd.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rwd), encoding="utf-8")
    report["merged_counts"] = counts()
    report["rwd"] = {"rows": len(rwd), "swap": sum(x["source"] == "mc2-swap" for x in rwd), "clean": sum(x["source"] == "mc2-clean" for x in rwd)}
    jobs = [{"name": "mc2-s1", "base": "gotutiyan/gector-deberta-base-5k", "train": "mc2.s1.tagged", "seed": 10, "epochs": 2, "intermediate": True},
            {"name": "mc2-s2", "base": "mc2-s1-best", "train": "s2.mixed.tagged", "seed": 10, "epochs": 2, "intermediate": True},
            {"name": "mc2", "base": "mc2-s2-best", "train": "mc2.s3.tagged", "seed": 10, "epochs": 1}]
    (JOB / "jobs.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    (JOB / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky-mc2-data", "id": "your-name/nitpicky-mc2-data", "licenses": [{"name": "other"}]}), encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["rwd"]), f"{JOB}: ready (s2.mixed.tagged is made by `mixed`)")


def mixed(limit="0"):
    """Stage 2's file = SE2's training set as job_student.py makes it: the 350,000 vote labels tagged by the same converter, plus
    se2.train.tagged, shuffled with Random(13). `limit` = tag only that many vote labels (a timing sample; the file is then NOT SE2's)."""
    from nitpicky_eval.grammar import annotator
    nlp = annotator().nlp
    labels = [json.loads(l) for l in (JOB / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    if int(limit):
        labels = labels[:int(limit)]
    t0 = time.time()
    pseudo = tag_parallel([{"input": r["input"], "target": r["target"]} for r in labels], "vote", nlp)
    print(f"{len(pseudo)} vote rows tagged in {time.time() - t0:.0f} s", flush=True)
    if int(limit):
        return
    rows = pseudo + (JOB / "se2.train.tagged").read_text(encoding="utf-8").splitlines()
    random.Random(13).shuffle(rows)
    (JOB / "s2.mixed.tagged").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"s2.mixed.tagged: {len(rows)} rows")


def selftest():
    w = weights()
    assert abs(w["COMMA"] / sum(w.values()) - COMMA_CAP) < 1e-9 and w["DET"] == 669
    t = "I went to the shop, and it was open."
    got = {(c[0], t[c[1]:c[2]]) for c in delete_candidates(t)}
    assert ("PREP", "to") in got and ("DET", "the") in got and ("COMMA", ",") in got and ("CONJ", "and") in got and ("VERB", "was") in got
    assert ("PRON", "I") not in got  # never the first word
    news = {c[0]: c[4] for c in delete_candidates(t)}
    assert news["DET"] == "I went to shop, and it was open." and news["COMMA"] == "I went to the shop and it was open."
    assert {c[4] for c in delete_candidates("Is it the end")} == {"Is the end", "Is it end"}
    assert [c[4] for c in delete_candidates("He said \"the end\" now")] == []   # inside quotes
    assert [c[4] for c in delete_candidates("Go to.")] == ["Go."]               # a word before the full stop: the space before it goes
    mem = {"their": ["there", "they're"], "there": ["their", "they're"]}
    sw = swap_candidates("Their dog is over there.", mem)
    assert {(x[0], x[3]) for x in sw} == {("Their", "There"), ("Their", "They're"), ("there", "their"), ("there", "they're")}
    assert cased("Their", "there") == "There" and cased("THEIR", "there") == "THERE" and cased("their", "there") == "there"
    rng = random.Random(1)
    c = candidates(t, rng, w, {}, "delete")
    assert c and all(x["op"] == "delete" and x["new"] != t for x in c) and len({x["new"] for x in c}) == len(c)
    assert candidates("Hello world", rng, w, {}, "swap") == []
    b = pick_swap("Their dog is over there.", random.Random(3), {"their": ["there"], "there": ["their"]})
    assert b and b["new"] != "Their dog is over there." and b["cut"] == [b["start"], b["end"]]
    text = "I went to the shop, and their dog was there."
    d = pick_delete(text, random.Random(5), {**w, "DET": 1e9})
    assert d["class"] == "DET" and d["new"] == "I went to shop, and their dog was there."
    sw = {"op": "swap", "class": "SWAP", "start": 24, "end": 29, "word": "their", "replacement": "there", "cut": [24, 29]}
    assert text[24:29] == "their" and combine(text, d, sw) == "I went to shop, and there dog was there."
    assert combine(text, d, dict(sw, cut=[14, 15])) is None  # too close
    assert slip_span("I went to shop, and there dog.", "there", 24) == [20, 25]
    assert {stage_of(str(i)) for i in range(2000)} == {"s1", "s3", "dev", "reserve"} and stage_of("abc") == stage_of("abc")
    from nitpicky_eval import casual_real as cr
    from nitpicky_eval.everyday import half_of
    for src in cr.RATE:  # the local copy of the builder's user selection must agree with it
        assert all(picked(src, f"u{i}") == cr.picked(src, f"u{i}") for i in range(500)) and any(picked(src, f"u{i}") for i in range(500))
    assert not any(eligible("reddit", f"u{i}") and picked("reddit", f"u{i}") for i in range(500))
    assert not any(eligible("discord", f"u{i}") and picked("discord", f"u{i}") for i in range(500))
    tw = [f"u{i}" for i in range(2000) if eligible("twitter", f"u{i}")]
    assert tw and all(half_of(f"twitter:user:{u}") == "dev" for u in tw)  # no test-half twitter user is ever eligible
    assert not eligible("twitter", tw[0], {hashlib.sha256(f"twitter:user:{tw[0]}".encode()).hexdigest()[:12]})  # a user in casual-real dev is out
    assert "'" == chr(0x2019).translate(QUOTES)
    print("mc2 selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "hosts": hosts, "clean": clean, "corrupt": corrupt, "build": build, "mixed": mixed, "casual": casual}[sys.argv[1]](*sys.argv[2:])
