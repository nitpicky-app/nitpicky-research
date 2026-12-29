"""The commercially clean training data. Every output row carries "src"
(nitpicky_data.clean_sources.ALLOWED) and passes clean_sources.check_rows.

This part: the row filters. C4_200M and teacher rows must look like whole sentences and change at most a quarter of the words (a
pasted advice); teacher labels that flip a negation or a tense are dropped ("doesn't to does should NEVER
ever happen ... same for tense change").
"""
import re
from pathlib import Path

import Levenshtein

from nitpicky_model.edits import negations

PAST_AUX = re.compile(r"\b(?:was|were|had|did)\b", re.I)
PRESENT_AUX = re.compile(r"\b(?:is|are|am|has|have|does|do)\b", re.I)
WORD = re.compile(r"[A-Za-z']+")
END = re.compile(r"[.!?][\"'”’)]*$")


def _ed_swap(a, b):
    """walked <-> walk / walks / walking: a regular past form traded for a present one (ponytail: regular -ed verbs only; irregular
    pasts like went -> go pass, the aux check below still catches was -> is)."""
    a, b = a.lower(), b.lower()
    if not a.endswith("ed") or b.endswith("ed"):
        return False
    stems = {a[:-2], a[:-1]}
    return b in stems or b in {s + "s" for s in stems} or b in {s + "es" for s in stems}


def flips_meaning(src, tgt):
    """A negation added or removed, or a past form swapped for a present one (either way)."""
    if negations(src) != negations(tgt):
        return True
    past = len(PAST_AUX.findall(tgt)) - len(PAST_AUX.findall(src))
    if past * (len(PRESENT_AUX.findall(tgt)) - len(PRESENT_AUX.findall(src))) < 0:
        return True
    a, b = WORD.findall(src), WORD.findall(tgt)
    gone, new = [w for w in a if w not in b], [w for w in b if w not in a]
    return any(_ed_swap(x, y) or _ed_swap(y, x) for x in gone for y in new)


def changed_share(src, tgt):
    a, b = src.split(), tgt.split()
    return Levenshtein.distance(a, b) / max(len(a), len(b), 1)


def c4_ok(src, tgt):
    """A whole-looking sentence: 3-80 words, a capital or digit first, an end mark last (a closing quote may follow), at most 25% of the
    words changed."""
    words = tgt.split()
    return (3 <= len(words) <= 80 and (tgt[:1].isupper() or tgt[:1].isdigit()) and bool(END.search(tgt.rstrip()))
            and changed_share(src, tgt) <= 0.25)


def resample(pool, mix, n, seed=0):
    """n rows of pool whose "etype" shares follow mix (type -> share); a type with too few rows gives all it has and the rest is filled
    from the other types' leftovers, at random. No row twice."""
    import random

    rng = random.Random(seed)
    by = {}
    for r in pool:
        by.setdefault(r["etype"], []).append(r)
    for rows in by.values():
        rng.shuffle(rows)
    out = []
    for t, share in mix.items():
        take = by.get(t, [])[: round(n * share)]
        out += take
        by[t] = by.get(t, [])[len(take):]
    rest = [r for rows in by.values() for r in rows]
    rng.shuffle(rest)
    return out + rest[: n - len(out)]


# ---------------------------------------------------------------- the C4_200M pool, typed by ERRANT (long laptop job, few tokens)
NOT_CLEAN_SOURCES = {"fce", "clang8", "wi", "w&i", "nucle", "lang8", "cweb"}


def script_rows(rows):
    """Rows of the existing pair files (input, target, kind, source) a clean model may train on, as clean rows. Dropped: anything made from
    FCE, W&I, cLang-8 or the typo word lists (Birkbeck and FCE misspellings). Human fixes keep their own source (WikEd; Stack Exchange,
    dated); every other row is our generators' error on a clean sentence, whose target stays that sentence."""
    from nitpicky_data.clean_sources import SE_DUMP
    out = []
    for r in rows:
        kind, source = r.get("kind", ""), (r.get("source") or "").lower()
        if source in NOT_CLEAN_SOURCES or "fce" in kind or "wordlist" in kind or kind in ("g25_human_clang8", "g25_human_wi"):
            continue
        row = {"text": r["input"], "target": r["target"], "kind": kind, "host": source}
        if source == "wiked":
            row["src"] = "wiked"
        elif source.startswith("stackexchange") and kind.startswith("g25_human"):
            row.update(src="stackexchange", dump=SE_DUMP)
        else:
            row["src"] = "script_errors"
        out.append(row)
    return out


def with_unchanged_share(changed, unchanged, share, seed=0):
    """All `changed` rows plus enough of `unchanged` (sampled) for that share of unchanged rows, shuffled."""
    import random
    rng = random.Random(seed)
    want = round(len(changed) * share / (1 - share))
    rows = list(changed) + rng.sample(list(unchanged), min(want, len(unchanged)))
    rng.shuffle(rows)
    return rows


def drop_held(rows, held):
    """Rows whose text or target is a REALEC dev/test sentence (short stock sentences collide by chance) are left out."""
    return [r for r in rows if r.get("text") not in held and r.get("target") not in held]


def write(path, rows):
    """check_rows first: a file a clean model must not see is never written."""
    import json
    from nitpicky_data.clean_sources import check_rows
    check_rows(rows)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


CLEAN = __import__("pathlib").Path("data/clean")
C4_ZIP, C4_SHARD = "data/c4_200m/data.zip", "C4_200M.tsv-00004-of-00010"  # shards 0-3 feed other data


def _etype_worker(pairs):
    """[(src, tgt)] -> [coarse ERRANT type of the first edit, without M:/R:/U:, or None]. One annotator per process."""
    global _ANN
    if "_ANN" not in globals():
        import errant
        _ANN = errant.load("en")
    out = []
    for s, t in pairs:
        try:
            e = _ANN.annotate(_ANN.parse(s), _ANN.parse(t))
            out.append(e[0].type.split(":", 1)[1] if e else None)
        except Exception:
            out.append(None)
    return out


def typed(pairs, procs=12, chunk=500):
    from multiprocessing import Pool

    with Pool(procs) as p:
        return [t for part in p.imap(_etype_worker, [pairs[i:i + chunk] for i in range(0, len(pairs), chunk)]) for t in part]


def build_pool(shard=C4_SHARD, limit=4_000_000, name="c4-pool", chunk=1_000_000):
    """data/clean/<name>.jsonl: filtered, changed C4_200M pairs from an unused shard, each with its ERRANT type, written a million at a time.
    The first pool also writes data/clean/realec-mix.json: REALEC train's type shares (the mix stage 1 is resampled to)."""
    import io
    import json
    import zipfile

    CLEAN.mkdir(parents=True, exist_ok=True)
    if shard == C4_SHARD:
        realec = [json.loads(l) for l in open("data/realec/train.jsonl", encoding="utf-8")]
        rt = [t for t in typed([(r["text"], r["target"]) for r in realec if r["text"] != r["target"]]) if t]
        mix = {t: rt.count(t) / len(rt) for t in sorted(set(rt))}
        (CLEAN / "realec-mix.json").write_text(json.dumps(mix, indent=1), encoding="utf-8")
        print("REALEC mix:", {k: round(v, 3) for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:12]}, flush=True)
    done, pairs = 0, []
    with zipfile.ZipFile(C4_ZIP) as z, io.TextIOWrapper(z.open(shard), encoding="utf-8") as f, \
            open(CLEAN / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as out:
        def flush():
            for (s, t), e in zip(pairs, typed(pairs)):
                if e:
                    out.write(json.dumps({"src": "c4_200m", "text": s, "target": t, "etype": e}, ensure_ascii=False) + "\n")
            print(done, "pairs typed", flush=True)
        for line in f:
            s, _, t = line.rstrip("\n").partition("\t")
            if s != t and c4_ok(s, t):
                pairs.append((s, t))
                done += 1
                if len(pairs) == chunk or done >= limit:
                    flush()
                    pairs = []
                if done >= limit:
                    break
        if pairs:
            flush()
    print("POOLDONE", flush=True)


PAIR_FILES = ["everyday-pairs", "everyday-easy-pairs", "lr-pairs", "weak-pairs", "easy-pairs-big", "easy-pairs", "comma-pairs", "punct-pairs",
              "spell-pairs", "g25-pairs"]
STAGE1_ROWS = 4_000_000
STAGE1_UNCHANGED = 0.15


def _read(path):
    import json
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def teacher_rows(folder=CLEAN / "teacher/bulk", model="gpt-oss-20b"):
    """(changed, unchanged) from the bulk labels: an edit stays only if all 5 answers make it (runs/teacher-choice.json); a changed row
    passes the C4 filters and flips no meaning; an unchanged row is one all 5 answers left exactly as written."""
    import json
    from nitpicky_eval.teacher_choice import plain
    from nitpicky_eval.teacher_score import vote
    k = json.loads(open("runs/teacher-choice.json", encoding="utf-8").read())["k"]
    items = {i["id"]: i["text"] for i in json.loads((folder / "items.json").read_text(encoding="utf-8"))}
    changed, same = [], []
    for r in _read(folder / f"{model}.jsonl"):
        text = items[r["id"]]
        five = [plain(a or text, text) for a in [r["greedy"], *r["samples"]]]
        row = {"src": r["id"].split(":")[0], "teacher": model, "text": text}
        if all(a == text for a in five):
            same.append({**row, "target": text})
            continue
        target = vote(five, text, k)
        if target != text and c4_ok(text, target) and not flips_meaning(text, target):
            changed.append({**row, "target": target})
    return changed, same


def own_rows(items, answers, model="own-12b"):
    """(changed, unchanged) from our own 12B's one answer a sentence. items: [{"id": "ellipse:3", "text"}] or [{"src", "text"}]; answers: [{"id": place in items,
    "greedy"}]. A changed row passes the same checks as the bulk teacher's; a sentence with no answer is left out."""
    changed, same = [], []
    for r in answers:
        text, target = items[r["id"]]["text"], (r.get("greedy") or "").strip()
        it = items[r["id"]]
        row = {"src": it.get("src") or it["id"].split(":")[0], **({"dump": it["dump"]} if "dump" in it else {}), "teacher": model, "text": text, "target": target}
        if target == text:
            same.append(row)
        elif target and c4_ok(text, target) and not flips_meaning(text, target):
            changed.append(row)
    return changed, same


def build(seed=0):
    """stage1, final, final-recall, llm-train and manifest.json in data/clean/ (tagging is a separate step)."""
    import json
    import random
    from collections import Counter
    rng = random.Random(seed)
    is_changed = lambda r: r["text"] != r["target"]

    from nitpicky_data.clean_sources import held_out_texts
    held = held_out_texts()

    def dedupe(rows):
        seen, out = set(), []
        for r in drop_held(rows, held):
            if r["text"] not in seen:
                seen.add(r["text"])
                out.append(r)
        return out

    script = dedupe(script_rows(r for name in PAIR_FILES for r in _read(f"data/job-gector/{name}.jsonl")))
    wiked = [{"src": "wiked", "text": r["input"], "target": r["target"], "kind": "wiked"} for r in _read("data/wiked-train.jsonl")]
    t_changed, t_same = teacher_rows()
    print(f"script {len(script)} ({sum(map(is_changed, script))} changed), wiked {len(wiked)}, teacher {len(t_changed)} changed + {len(t_same)} unchanged",
          flush=True)

    # stage 1: about 4M unique rows, 15% unchanged; C4_200M (resampled to REALEC train's type mix) fills the rest
    others = [r for r in script if is_changed(r)] + wiked + t_changed
    have_same = [r for r in script if not is_changed(r)] + t_same
    want_same = int(STAGE1_ROWS * STAGE1_UNCHANGED)
    pool = _read(CLEAN / "c4-pool.jsonl")
    mix = json.loads((CLEAN / "realec-mix.json").read_text(encoding="utf-8"))
    c4 = resample(pool, mix, STAGE1_ROWS - want_same - len(others), seed=seed)
    used = {r["text"] for r in c4}
    spare = [{"src": "unchanged_c4", "text": r["target"], "target": r["target"]} for r in pool if r["text"] not in used]
    same = have_same + rng.sample(spare, max(0, min(len(spare), want_same - len(have_same))))
    stage1 = dedupe(others + c4 + same)
    rng.shuffle(stage1)
    write(CLEAN / "stage1.jsonl", stage1)

    # final: REALEC train, SE2's strict dated edits, ErAConD, the teacher's rows; 60% unchanged (final-recall: 40%)
    from nitpicky_data.clean_sources import SE_DUMP
    realec = [{"src": "realec", "text": r["text"], "target": r["target"]} for r in _read("data/realec/train.jsonl")]
    se_src = open("data/se2/se-rows.src", encoding="utf-8").read().splitlines()
    se_tgt = open("data/se2/se-rows.tgt", encoding="utf-8").read().splitlines()
    se = [{"src": "stackexchange", "dump": SE_DUMP, "text": s, "target": g} for s, g in zip(se_src, se_tgt)]
    eracond = [{"src": "eracond", "text": r["src"], "target": r["tgt"]} for r in _read("data/eracond/train.jsonl")]
    base = dedupe(realec + se + eracond + t_changed)
    changed = [r for r in base if is_changed(r)]
    spare_same = drop_held([r for r in base if not is_changed(r)] + t_same + [r for r in script if not is_changed(r)], held)
    final = with_unchanged_share(changed, spare_same, 0.60, seed=seed)
    recall = with_unchanged_share(changed, spare_same, 0.40, seed=seed)
    write(CLEAN / "final.jsonl", final)
    write(CLEAN / "final-recall.jsonl", recall)

    # the 12B (L1's size): 100,000 rows, erroneous rows first, 40% unchanged in the last 20,000
    pick = rng.sample(changed, min(len(changed), 92_000))
    head, tail_changed = pick[:80_000], pick[80_000:]
    tail = tail_changed + rng.sample(spare_same, 20_000 - len(tail_changed))
    rng.shuffle(tail)
    llm = [{"src": r["src"], **({"dump": r["dump"]} if "dump" in r else {}), "input": r["text"], "target": r["target"], "text": r["text"]}
           for r in head + tail]
    write(CLEAN / "llm-train.jsonl", llm)

    manifest = {name: dict(Counter(r["src"] for r in rows)) for name, rows in
                [("stage1", stage1), ("final", final), ("final-recall", recall), ("llm-train", llm)]}
    share = lambda rows: round(sum(not is_changed(r) for r in rows) / len(rows), 3)
    manifest["unchanged_share"] = {"stage1": share(stage1), "final": share(final), "final-recall": share(recall),
                                   "llm-train last 20k": share([{"text": r["input"], "target": r["target"]} for r in llm[80_000:]])}
    (CLEAN / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest), flush=True)


def build_stage1b(n=5_000_000, seed=1):
    """data/clean/stage1b.jsonl: n new ordinary rows from c4-pool2, which stage 1 goes on with from clean-s1-best. The same
    recipe as stage 1's C4 part: REALEC's mix of error types, 15% unchanged (corrected sentences of rows not used), none of stage 1's texts."""
    import json
    import random
    from nitpicky_data.clean_sources import held_out_texts
    rng = random.Random(seed)
    with open(CLEAN / "stage1.jsonl", encoding="utf-8") as f:
        old = {hash(json.loads(line)["text"]) for line in f}  # hashes: 4M sentences would take 1 GB more
    pool = {}
    with open(CLEAN / "c4-pool2.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if hash(r["text"]) not in old and len((r["text"] + r["target"]).splitlines()) == 1:  # 82 rows hold a form feed or the like
                pool.setdefault(r["text"], r)
    pool = list(pool.values())
    print(len(pool), "pairs new to stage 1", flush=True)
    mix = json.loads((CLEAN / "realec-mix.json").read_text(encoding="utf-8"))
    same = int(n * STAGE1_UNCHANGED)
    rows = resample(pool, mix, n - same, seed=seed)
    used = {r["text"] for r in rows}
    spare = list({r["target"]: 0 for r in pool if r["text"] not in used and r["target"] not in used and hash(r["target"]) not in old})
    rows += [{"src": "unchanged_c4", "text": t, "target": t} for t in rng.sample(spare, min(same, len(spare)))]
    rows = drop_held(rows, held_out_texts())
    rng.shuffle(rows)
    write(CLEAN / "stage1b.jsonl", rows)
    print("stage1b", len(rows), "rows,", sum(r["text"] == r["target"] for r in rows), "unchanged", flush=True)


def complete_vote(five, text, k=4):
    """The edits at least k of the 5 answers make, or None when most answers want something more: such a target would teach leaving errors in
    (the first clean 12B: 18,145 of 30,782 teacher rows did)."""
    from nitpicky_eval.teacher_score import vote
    target = vote(five, text, k)
    return target if vote(five, text, 3) == target else None


SPACED = __import__("re").compile(r"\w [,.;:!?](\s|$)| n't\b|``| '' ")  # tokenized text: no writer and no app sentence looks like this


def grams(s, n=4):
    w = s.lower().split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def leaked(answer, text, examples):
    """The teacher repeated one of its prompt's examples (a 4-word run of one, absent from the writer's text): 12,266 of the 60,000 bulk items
    have such an answer. `examples`: the grams of every example answer."""
    return bool((grams(answer) & examples) - grams(text))


def n_edits(a, b):
    import difflib
    return sum(o[0] != "equal" for o in difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).get_opcodes())


def family(kind):
    """A script error's family, so no one kind of typo crowds out the run-ons and capitals the first clean 12B never saw."""
    for name, marks in (("runon", ("runon", "fused", "splice")), ("capital", ("cap_", "proper_noun", "lower_i")), ("comma", ("comma", "opener")),
                        ("sound", ("sound",)), ("apostrophe", ("apostrophe", "possessive")), ("agreement", ("agreement",)), ("small", ("small",)),
                        ("realword", ("realword",))):
        if any(m in kind for m in marks):
            return name
    return "typo"


def complete_sources(rng):
    """(realec, teacher, eracond, c4, script, spare): changed rows whose corrections leave little behind, the most-fixed first for REALEC and C4,
    script errors by family, and unchanged rows. For the second 12B stage and the Standard's second final mix."""
    import json
    from nitpicky_eval.teacher_choice import plain
    items = {i["id"]: i["text"] for i in json.loads((CLEAN / "teacher/bulk/items.json").read_text(encoding="utf-8"))}
    # the bulk job's prompt, from the recorded choice: work/job.json belongs to whichever run came last (the 12B's has no examples)
    examples = set().union(*(grams(m["content"]) for m in json.loads(Path("runs/teacher-choice.json").read_text(encoding="utf-8"))["prompt"]
                             if m["role"] == "assistant"))
    assert examples, "no examples in the teacher's prompt: the leak check would pass everything"
    teacher, same = [], []
    for r in _read(CLEAN / "teacher/bulk/gpt-oss-20b.jsonl"):
        text = items[r["id"]]
        five = [a for a in (plain(a or text, text) for a in [r["greedy"], *r["samples"]]) if not leaked(a, text, examples)]
        row = {"src": r["id"].split(":")[0], "teacher": "gpt-oss-20b", "text": text}
        target = complete_vote(five, text) if len(five) >= 4 else None
        if target == text and all(a == text for a in five):
            same.append({**row, "target": text})
        elif target and target != text and c4_ok(text, target) and not flips_meaning(text, target):
            teacher.append({**row, "target": target})
    realec = [{"src": "realec", "text": r["text"], "target": r["target"]} for r in _read("data/realec/train.jsonl") if r["text"] != r["target"]]
    rng.shuffle(realec)
    realec.sort(key=lambda r: n_edits(r["text"], r["target"]) < 2)  # two or more fixes first: the annotator read the whole sentence
    eracond = [{"src": "eracond", "text": r["src"], "target": r["tgt"]} for r in _read("data/eracond/train.jsonl") if r["src"] != r["tgt"]]
    script, spare, c4 = {}, list(same), []
    with open(CLEAN / "stage1.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["src"] == "script_errors" and r["text"] != r["target"]:
                script.setdefault(family(r["kind"]), []).append(r)
            elif r["src"] in ("script_errors", "unchanged_c4") and r["text"] == r["target"]:
                spare.append(r)
            elif r["src"] == "c4_200m" and len(c4) < 60_000 and not flips_meaning(r["text"], r["target"]):
                c4.append(r)
    c4.sort(key=lambda r: n_edits(r["text"], r["target"]) < 2)
    take = {"runon": 2500, "capital": 1500, "realword": 1500, "typo": 1500, "small": 1000, "apostrophe": 800, "sound": 800, "comma": 600}
    script = [r for name, n in take.items() for r in rng.sample(script[name], n)]
    return realec, teacher, eracond, c4, script, spare


def build_llm2(seed=0):
    """data/job-llm/clean2.{train,dev}.jsonl: the 12B's second stage. Plain text only, complete corrections only, no Stack Exchange edits
    (they fix one thing and leave the rest), script errors by family, 18% unchanged."""
    import json
    import random
    from collections import Counter
    from pathlib import Path
    from nitpicky_data.clean_sources import check_rows, held_out_texts
    realec, teacher, eracond, c4, script, spare = complete_sources(random.Random(seed))
    changed = realec[:14_000] + teacher + eracond + c4[:12_000] + script
    held = held_out_texts()
    keep = lambda rows: [r for r in drop_held(rows, held) if not SPACED.search(r["text"]) and not SPACED.search(r["target"])]
    changed, spare = keep(changed), keep(spare)
    by_text = {r["text"]: r for r in changed}
    rows = with_unchanged_share(list(by_text.values()), [r for r in spare if r["text"] not in by_text], 0.18, seed=seed)
    check_rows(rows)
    dev, train = rows[:500], rows[500:]
    for part, some in (("train", train), ("dev", dev)):
        with open(Path("data/job-llm") / f"clean2.{part}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in some:
                f.write(json.dumps({**r, "input": r["text"]}, ensure_ascii=False) + "\n")
    out = {"rows": len(train), "sources": dict(Counter(r["src"] for r in train)), "unchanged": round(sum(r["text"] == r["target"] for r in train) / len(train), 3),
           "edits per changed": round(sum(n_edits(r["text"], r["target"]) for r in train) / sum(r["text"] != r["target"] for r in train), 2)}
    (CLEAN / "manifest-llm2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


def se_rows(strict=True):
    """Every strict fix of the 2024-03-31 Stack Exchange dump (SE3's pool, non-code sites), plain text, as clean rows."""
    from nitpicky_data.clean_sources import SE_DUMP
    return [{"src": "stackexchange", "dump": SE_DUMP, "text": r["input"], "target": r["target"]}
            for r in _read("data/se3/cands.jsonl") if r["dump"] == "2024" and r["strict"]]


def fiction_rows():
    """Unchanged sentences of the 19 novels the fiction check does not use (data/gutenberg/extra); no sentence of the check itself."""
    from pathlib import Path
    from nitpicky_data.gutenberg import normalize, paragraphs, usable
    test = set(Path("eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    out = {}
    for book in sorted(Path("data/gutenberg/extra").glob("*.txt")):
        for par in paragraphs(normalize(book.read_text(encoding="utf-8-sig", errors="replace"))):
            for x in re.split(r'(?<=[.!?])\s+(?=["A-Z])', par):
                if usable(x) and x not in test:
                    out[x] = {"src": "unchanged_gutenberg", "book": book.stem, "text": x, "target": x}
    return list(out.values())


LLM3 = {"realec": 12_000, "stackexchange": 5_000, "script": {"runon": 1800, "capital": 1200, "realword": 1000, "apostrophe": 500, "sound": 500},
        "unchanged": {"unchanged_gutenberg": 8_000, "stackexchange": 5_000, "tatoeba": 3_500, "wikinews": 1_500}}


def build_llm3(seed=0):
    """data/job-llm/clean3.{train,dev}.jsonl: the 12B's third stage. The second one caught enough but changed fiction (no fiction was
    among its unchanged rows) and everyday text too often: 45% unchanged here, 8,000 of them fiction; corrections are people's, REALEC rows it has
    not seen, with two or more fixes first."""
    import json
    import random
    from collections import Counter
    from pathlib import Path
    from nitpicky_data.clean_sources import check_rows, held_out_texts
    from nitpicky_data.realec import is_comment
    rng = random.Random(seed)
    seen = {r["text"] for part in ("train", "dev") for r in _read(f"data/job-llm/clean2.{part}.jsonl")}
    style = {l for f in ("eval_sets/voice_nochange.raw.txt", "data/style_sources/casual_nochange.raw.txt") for l in Path(f).read_text(encoding="utf-8").split("\n")}
    held = held_out_texts() | style
    ok = lambda r: (r["text"] not in seen and r["text"] not in held and r["target"] not in held
                    and not SPACED.search(r["text"]) and not SPACED.search(r["target"]))
    fixes = lambda rows, n: sorted(rng.sample(rows, len(rows)), key=lambda r: n_edits(r["text"], r["target"]) < 2)[:n]
    good = lambda r: ok(r) and r["text"] != r["target"] and c4_ok(r["text"], r["target"]) and not flips_meaning(r["text"], r["target"])
    realec = [{"src": "realec", "text": r["text"], "target": r["target"]} for f in ("train", "more") for r in _read(f"data/realec/{f}.jsonl")
              if not is_comment(r["text"], r["target"])]
    script, same = {}, {}
    with open(CLEAN / "stage1.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["src"] == "script_errors" and ok(r):
                (same.setdefault(r["host"].split(":")[0], []) if r["text"] == r["target"] else script.setdefault(family(r["kind"]), [])).append(r)
    same["unchanged_gutenberg"] = [r for r in fiction_rows() if ok(r)]
    rows = fixes([r for r in realec if good(r)], LLM3["realec"]) + fixes([r for r in se_rows() if good(r)], LLM3["stackexchange"])
    rows += [r for k, n in LLM3["script"].items() for r in rng.sample(script[k], n)]
    rows += [r for k, n in LLM3["unchanged"].items() for r in rng.sample(same[k], n)]
    rows = list({r["text"]: r for r in rows}.values())
    rng.shuffle(rows)
    check_rows(rows)
    dev, train = rows[:500], rows[500:]
    for part, some in (("train", train), ("dev", dev)):
        with open(Path("data/job-llm") / f"clean3.{part}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in some:
                f.write(json.dumps({**r, "input": r["text"]}, ensure_ascii=False) + "\n")
    is_same = lambda r: r["text"] == r["target"]
    out = {"rows": len(train), "changed": dict(Counter(r["src"] for r in train if not is_same(r))), "unchanged": dict(Counter(r["src"] for r in train if is_same(r))),
           "unchanged share": round(sum(map(is_same, train)) / len(train), 3),
           "edits per changed": round(sum(n_edits(r["text"], r["target"]) for r in train) / sum(not is_same(r) for r in train), 2),
           "pools": {"realec": sum(map(good, realec)), "fiction": len(same["unchanged_gutenberg"])}}
    (CLEAN / "manifest-llm3.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


GOOD_TEXT = 1_000_000


def good_text(seed=0):
    """data/clean/good/items.jsonl: 1M real sentences for our own clean 12B to correct, as their writers left them. All the
    student essays and the Stack Exchange sentences someone later fixed, the rest from other Stack Exchange posts. Shuffled, so the first
    100,000 and 350,000 have the same mix as the whole."""
    import json
    import random
    from collections import Counter
    from pathlib import Path
    from nitpicky_data.clean_sources import SE_DUMP, held_out_texts
    from training.launch_teacher import essay_sentences
    from nitpicky_data.se3 import blocked_by, blockers, garbage, leaks
    rng, bl, leaky, gone = random.Random(seed), blockers(), leaks(), Counter()
    held, out = held_out_texts(), {}
    tested = lambda t: (why := blocked_by(t, bl)) not in ("", "SE2/web3h") and not gone.update([why])  # in one of our test sets; SE2 rows are fine

    def add(src, texts, limit=None, **more):
        n = 0
        for t in texts:
            if 4 <= len(t.split()) <= 60 and t not in held and t not in out and not SPACED.search(t) and any(c.isalpha() for c in t) and not tested(t):
                out[t] = {"src": src, **more, "text": t}
                n += 1
                if n == limit:
                    break
        print(src, n, flush=True)
    add("ellipse", essay_sentences("data/ellipse/ELLIPSE_Final_github_train.csv", "full_text", "text_id_kaggle", 10 ** 9, 1))
    add("persuade", essay_sentences("data/persuade/persuade_corpus_2.0_train.csv", "full_text", "essay_id_comp", 10 ** 9, 2))
    add("realec", (r["text"] for r in _read("data/realec/more-text.jsonl")))
    add("stackexchange", (r["text"] for r in se_rows()), dump=SE_DUMP)
    spare = [r for p in sorted(Path("data/se3/unchanged").glob("*.jsonl")) for r in _read(p)]  # the 2024 dump
    rng.shuffle(spare)
    add("stackexchange", (r["text"] for r in spare if not leaky(r) and not garbage(r["text"])), GOOD_TEXT - len(out), dump=SE_DUMP)
    rows = list(out.values())
    rng.shuffle(rows)
    (CLEAN / "good").mkdir(exist_ok=True)
    with open(CLEAN / "good/items.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({"id": k, **r}, ensure_ascii=False) + "\n" for k, r in enumerate(rows))
    print("left out, in a test set:", dict(gone), flush=True)
    print(len(rows), dict(Counter(r["src"] for r in rows)), "first 100k:", dict(Counter(r["src"] for r in rows[:100_000])), flush=True)


def build_good(folder):
    """data/clean/good.jsonl: the good rows, our 12B's answers to good/items.jsonl in that file's order, so the first 100,000 and
    350,000 stand for smaller sets. Unchanged rows stay at their natural share."""
    items, answers = _read(CLEAN / "good/items.jsonl"), sorted(_read(f"{folder}/own-12b.jsonl"), key=lambda r: r["id"])
    from nitpicky_data.clean_sources import held_out_texts
    changed, same = own_rows(items, answers)
    place = {it["text"]: k for k, it in enumerate(items)}
    rows = sorted((r for r in drop_held(changed + same, held_out_texts()) if len((r["text"] + r["target"]).splitlines()) == 1), key=lambda r: place[r["text"]])
    write(CLEAN / "good.jsonl", rows)
    print("good", len(rows), "rows,", len(changed), "changed,", len(same), "unchanged, of", len(answers), "answers", flush=True)


def build_final2(seed=0):
    """data/clean/final2.jsonl: the Standard's last stage again without the rows that taught caution (the first one: 13% recall at 57% precision).
    Teacher rows only when complete, all of REALEC's changed rows, a sample of Stack Exchange's one-fix edits, C4_200M rows with several fixes,
    script errors by family, 40% unchanged as final-recall."""
    import json
    import random
    from collections import Counter
    from nitpicky_data.clean_sources import held_out_texts
    rng = random.Random(seed)
    realec, teacher, eracond, c4, script, spare = complete_sources(rng)
    se = [r for r in _read(CLEAN / "final-recall.jsonl") if r["src"] == "stackexchange"]
    changed = realec + teacher + eracond + c4[:20_000] + script + rng.sample([r for r in se if r["text"] != r["target"]], 20_000)
    spare += [r for r in se if r["text"] == r["target"]]
    held = held_out_texts()
    by_text = {r["text"]: r for r in drop_held(changed, held)}
    rows = with_unchanged_share(list(by_text.values()), [r for r in drop_held(spare, held) if r["text"] not in by_text], 0.40, seed=seed)
    write(CLEAN / "final2.jsonl", rows)
    out = {"rows": len(rows), "changed": dict(Counter(r["src"] for r in by_text.values())), "unchanged": dict(Counter(r["src"] for r in rows if r["text"] == r["target"]))}
    (CLEAN / "manifest-final2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


FINAL3 = {"stackexchange": 90_000, "script": {"runon": 8000, "capital": 4000, "realword": 3000, "typo": 2000, "small": 1500, "apostrophe": 1500, "sound": 1500,
                                             "comma": 1000}, "unchanged": 0.55, "fiction": 40_000}


def build_final3(seed=0, own=None, name="final3"):
    """own: a fetched folder of our 12B's answers to the bulk sentences, which then take the place of gpt-oss's rows (the pilot, Step 3).
    data/clean/final3.jsonl: the Standard's last stage from the first mix, which beat the second at every cutoff: every usable
    REALEC correction once, the larger Stack Exchange set, complete teacher rows, script errors by family; 55% unchanged with novels among them."""
    import json
    import random
    from collections import Counter
    from nitpicky_data.clean_sources import held_out_texts
    from nitpicky_data.realec import is_comment
    rng = random.Random(seed)
    realec, teacher, eracond, _, _, spare = complete_sources(rng)
    if own:
        teacher, left = own_rows(json.loads((CLEAN / "teacher/bulk/items.json").read_text(encoding="utf-8")), _read(f"{own}/own-12b.jsonl"))
        spare = [r for r in spare if r["src"] not in ("ellipse", "persuade")] + left
    realec = [r for r in realec if not is_comment(r["text"], r["target"])]
    realec += [{"src": "realec", "text": r["text"], "target": r["target"]} for r in _read("data/realec/more.jsonl") if r["text"] != r["target"]]
    script = {}
    for r in _read(CLEAN / "stage1.jsonl"):
        if r["src"] == "script_errors" and r["text"] != r["target"]:
            script.setdefault(family(r["kind"]), []).append(r)
    se = [r for r in se_rows() if not flips_meaning(r["text"], r["target"])]
    changed = realec + teacher + eracond + rng.sample(se, min(FINAL3["stackexchange"], len(se)))
    changed += [r for k, n in FINAL3["script"].items() for r in rng.sample(script[k], min(n, len(script[k])))]
    held = held_out_texts()
    by_text = {r["text"]: r for r in drop_held(changed, held)}
    fiction = rng.sample(drop_held(fiction_rows(), held), FINAL3["fiction"])
    want = round(len(by_text) * FINAL3["unchanged"] / (1 - FINAL3["unchanged"])) - len(fiction)
    others = {r["text"]: r for r in drop_held(spare, held) if r["text"] not in by_text}
    by_src = {}
    for r in others.values():
        by_src.setdefault(r.get("host") or r["src"], []).append(r)
    same, each = list(fiction), sorted(by_src.values(), key=len)  # an equal share from each source, the smaller ones whole
    for k, pool in enumerate(each):
        take = min(len(pool), (want - (len(same) - len(fiction))) // (len(each) - k))
        same += rng.sample(pool, take)
    rows = [*by_text.values(), *same]
    rng.shuffle(rows)
    write(CLEAN / f"{name}.jsonl", rows)
    out = {"rows": len(rows), "changed": dict(Counter(r["src"] for r in by_text.values())), "unchanged": dict(Counter(r.get("host") or r["src"] for r in same))}
    (CLEAN / f"manifest-{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


def easy_rows(rows, twin_share=0.30, seed=0):
    """The easy tagger: the changed rows whose every edit is an easy kind (everyday_data.easy_only, as G25's arm B), plus
    unchanged rows for twin_share of the result."""
    from nitpicky_data.everyday_data import easy_only
    changed = [r for r in rows if r["text"] != r["target"] and easy_only(r["text"], r["target"])]
    return with_unchanged_share(changed, [r for r in rows if r["text"] == r["target"]], twin_share, seed=seed)


def build_easy(seed=0):
    """data/clean/easy.jsonl from final.jsonl and stage 1's script rows (the clean sources the rest uses)."""
    import json
    rows = _read(CLEAN / "final.jsonl") + [r for r in _read(CLEAN / "stage1.jsonl") if r["src"] == "script_errors"]
    out = easy_rows(rows, seed=seed)
    write(CLEAN / "easy.jsonl", out)
    print("easy", len(out), json.dumps(dict(__import__("collections").Counter(r["src"] for r in out))), flush=True)


def lre_rows(easy, pairs):
    """Light's lre1 rows (lr_data.py: Tatoeba and Stack Exchange text, injected real-word slips and capitals mistakes) that easy lacks, each once."""
    have, out = {r["text"] for r in easy}, []
    for r in pairs:
        if r["input"] not in have:
            have.add(r["input"])
            out.append({"text": r["input"], "target": r["target"], "kind": r["kind"], "host": r["source"], "src": "script_errors"})
    return out


def build_easy2(seed=0):
    """data/clean/easy2.jsonl: easy.jsonl plus the rest of the lre1 rows; easy_only had dropped its capitals rows (clean Light)."""
    import random
    from nitpicky_data.clean_sources import held_out_texts
    easy = _read(CLEAN / "easy.jsonl")
    new = drop_held(lre_rows(easy, _read("data/job-gector/lr-pairs.jsonl")), held_out_texts())
    rows = easy + new
    random.Random(seed).shuffle(rows)
    write(CLEAN / "easy2.jsonl", rows)
    print("easy2", len(rows), "rows,", len(new), "new,", sum(r["text"] != r["target"] for r in new), "of them changed", flush=True)


def _tag_chunk(job):
    """One chunk through gector_stage.tag (spaCy tokens, then Grammarly's Apache 2.0 converter) into data/clean/tag/."""
    import json
    from nitpicky_data import gector_stage as g
    from nitpicky_eval.grammar import annotator
    name, lines = job
    g.OUT = CLEAN / "tag"
    rows = [{"input": r["text"], "target": r["target"]} for r in map(json.loads, lines)]
    g.tag(rows, name, annotator().nlp)
    return name


def tag(names=("final", "final-recall", "stage1"), chunk=100_000, procs=12):
    """data/clean/<name>.train.tagged for each built file, in row order."""
    from concurrent.futures import ProcessPoolExecutor
    (CLEAN / "tag").mkdir(parents=True, exist_ok=True)
    for name in names:
        lines = (CLEAN / f"{name}.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")  # not splitlines: a form feed inside a sentence is no line end
        jobs = [(f"{name}.{k:03d}", lines[i:i + chunk]) for k, i in enumerate(range(0, len(lines), chunk))]
        with ProcessPoolExecutor(procs) as pool:
            done = list(pool.map(_tag_chunk, jobs))
        with open(CLEAN / f"{name}.train.tagged", "w", encoding="utf-8", newline="\n") as out:
            for part in done:
                out.write((CLEAN / "tag" / f"{part}.tagged").read_text(encoding="utf-8"))
        print(name, len(lines), "rows tagged", flush=True)


def complete(text, answer, fixes):
    """The human's answer plus the teachers' fixes (changes() of text) it misses. A fix that overlaps or touches one of the human's is the same spot
    fixed twice ("the Internet"), so it is left out unless it only changes punctuation and overlaps nothing."""
    from nitpicky_eval.ensemble import changes, pieces
    from nitpicky_eval.teacher_score import _apply
    p, mine = pieces(text), changes(text, answer)
    bare = lambda s: "".join(c for c in s if c.isalnum())

    def fits(a, b, new):
        marks_only = bare(new) == bare("".join(p[a:b]))
        for x, y, _ in mine:
            if (a < y and x < b) or (a, b) == (x, y):
                return False
            if not marks_only and not "".join(p[min(b, y):max(a, x)]).strip():
                return False
        return True

    return _apply(text, [*mine, *(f for f in fixes if fits(*f))])


def partial(line):
    """A tagged row whose human corrector left mistakes in: the words they left alone get <PAD>, which the trainer gives no loss (GECToR's
    modeling.py turns it into -100 for both heads). The row teaches only the fixes the human made."""
    return line.replace("SEPL|||SEPR$KEEP", "SEPL|||SEPR<PAD>")


def build_partial(name="pilot", sources=("realec", "stackexchange")):
    """data/clean/<name>-partial.train.tagged: <name>'s rows in the same order, the changed rows of the sources with incomplete answers made partial
    (of the openers without a comma, REALEC's humans leave 41% and Stack Exchange's 51%; the voted ELLIPSE answers 11%)."""
    import json
    from collections import Counter
    n = Counter()
    with open(CLEAN / f"{name}.jsonl", encoding="utf-8") as rows, open(CLEAN / f"{name}.train.tagged", encoding="utf-8") as tags, \
            open(CLEAN / f"{name}-partial.train.tagged", "w", encoding="utf-8", newline="\n") as out:
        for row, line in zip(rows, tags, strict=True):
            r = json.loads(row)
            words = "".join(x.split("SEPL|||SEPR")[0] for x in line.split()[1:])
            assert words == "".join(r["text"].split()), (words[:80], r["text"][:80])  # the tagged row is this row
            masked = r["src"] in sources and r["text"] != r["target"]
            n[r["src"], masked] += 1
            out.write(partial(line) if masked else line)
    print(dict(n), flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["pool"]:
        build_pool()
    if sys.argv[1:] == ["pool2"]:  # 5M new ordinary rows
        build_pool("C4_200M.tsv-00005-of-00010", 6_500_000, "c4-pool2")
    if sys.argv[1:] == ["build"]:
        build()
    if sys.argv[1:] == ["easy"]:
        build_easy()
    if sys.argv[1:] == ["easy2"]:
        build_easy2()
        tag(["easy2"], chunk=100_000, procs=3)
    if sys.argv[1:] == ["final3"]:
        build_final3()
    if sys.argv[1:] == ["stage1b"]:
        build_stage1b()
    if sys.argv[1:2] == ["good"]:  # good FOLDER: the 12B's fetched answers to good/items.jsonl
        build_good(sys.argv[2])
    if sys.argv[1:2] == ["pilot"]:  # pilot FOLDER: final3 with our 12B's labels in place of gpt-oss's
        build_final3(own=sys.argv[2], name="pilot")
    if sys.argv[1:] == ["partial"]:
        build_partial()
    if sys.argv[1:] == ["good-text"]:
        good_text()
    if sys.argv[1:] == ["llm3"]:
        build_llm3()
    if sys.argv[1:] == ["final2"]:
        build_final2()
    if sys.argv[1:2] == ["tag"]:
        tag(*([sys.argv[2:]] if sys.argv[2:] else []))
