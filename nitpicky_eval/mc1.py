"""Free gates on top of the Standard tier's output (laptop CPU, inference only, dev sets only).

Arms (frozen): T per-tag thresholds, G closed-class insert gate (SmolLM2-135M margin), C confusion-set fill-mask check agreeing
with the RWD1 detector. Each arm only ADDS edits to Standard's final output. Parameters are chosen per fold and applied to the other
fold (cross-fit); the scored output is the two out-of-fold applications together.

uv run --extra models python -m nitpicky_eval.mc1 selftest
uv run --extra models python -m nitpicky_eval.mc1 prep <set>       (reference outputs, tagger proposals, LM margins, confusion scores)
uv run --extra models python -m nitpicky_eval.mc1 score            (the pass rule -> runs/mc1.json)
"""
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

from .mc import CLOSED, by_word, confusion_sets, dev_only, fold_of, mcnemar

REPL_WORDS = set(CLOSED) | set("at by with from into about over under between through during before after against among within without "
                               "this these those my your his her its our their some any no each every i you he she we they me him them us who which what".split())
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
T_GRID = (0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
G_GRID = ((0.05, 0.10, 0.20), (0.0, 0.5, 1.0, 1.5, 2.0, 3.0))
C_GRID = ((1.0, 1.5, 2.3, 3.0), (0.02, 0.05, 0.10, 0.30))
LM = "HuggingFaceTB/SmolLM2-135M-Instruct"
CACHE = Path("runs/mc1-cache")
CHUNK_WORDS = 60


def chunks(text):
    """[(start, end)] of pieces of at most CHUNK_WORDS words, cut at sentence ends (the tagger reads about 80 word pieces)."""
    cuts, last = [], 0
    for m in re.finditer(r"[.!?]+[\"')\]]*\s+|\n+", text):
        cuts.append((last, m.end()))
        last = m.end()
    cuts.append((last, len(text)))
    out, cur = [], None
    for s, e in cuts:
        if cur and len(text[cur[0]:e].split()) <= CHUNK_WORDS:
            cur = (cur[0], e)
        else:
            if cur:
                out.append(cur)
            cur = (s, e)
    if cur:
        out.append(cur)
    return [(s, e) for s, e in out if text[s:e].strip()]


def tagged(texts, budget=None):
    """{text: [[chunk start, [[word start, end, {append: {w: p}}, {replace: {w: p}}], ...]], ...]} from the SE2 tagger's full softmax
    (closed words only, p >= 0.02), cached on disk per text."""
    from .mc import tagger
    path = CACHE / "tags.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if not todo:
        return cache
    t, cfg, torch = tagger(), tagger().config, tagger().torch
    app = {i: l[len("$APPEND_"):].lower() for i, l in cfg.id2label.items() if l.startswith("$APPEND_") and l[len("$APPEND_"):].lower() in CLOSED}
    rep = {i: l[len("$REPLACE_"):].lower() for i, l in cfg.id2label.items() if l.startswith("$REPLACE_") and l[len("$REPLACE_"):].lower() in REPL_WORDS}
    jobs = [(x, s, e) for x in todo for s, e in chunks(x)]
    t0, res = time.time(), {x: [] for x in todo}
    for k in range(0, len(jobs), 32):
        batch = jobs[k:k + 32]
        words = [[(w, a, b) for w, a, b in t.words(x[s:e])] for x, s, e in batch]
        enc = t.tok([["$START"] + [w[0] for w in ws] for ws in words], return_tensors="pt", max_length=cfg.max_length, padding="longest",
                    truncation=True, is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with torch.no_grad():
            labels, _ = t.logits(enc["input_ids"], enc["attention_mask"])
            probs = torch.softmax(labels, dim=-1).cpu()
        for i, ((x, s, e), ws) in enumerate(zip(batch, words)):
            ids, first = enc.word_ids(i), {}
            for j, w in enumerate(ids):
                if w is not None and w not in first:
                    first[w] = j
            rows = []
            for n, (w, a, b) in enumerate(ws):
                if n + 1 not in first:
                    continue
                pr = probs[i, first[n + 1]]  # $APPEND tags sit on the word BEFORE the gap: this word's tag appends after it
                rows.append([s + a, s + b, {w_: round(v, 4) for w_, v in by_word(pr, app, 0.02).items()},
                             {w_: round(v, 4) for w_, v in by_word(pr, rep, 0.02).items()}])
            res[x].append([s, rows])
        if time.time() - t0 > (budget or 1e9):
            break
    cache.update({x: v for x, v in res.items() if v or not x.strip()})
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def changed_words(src, out):
    """Character spans in out that are not in a block both texts share (words Standard changed or added)."""
    a, b = list(WORD.finditer(src)), list(WORD.finditer(out))
    keep = set()
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, [m.group().lower() for m in a], [m.group().lower() for m in b], autojunk=False).get_opcodes():
        if tag == "equal":
            keep.update(range(j1, j2))
    return {m.span() for j, m in enumerate(b) if j not in keep}


def proposals(src, out, tags):
    """Every tagger proposal on Standard's output: {"kind": "app"|"rep", "s", "e", "w", "p", "chunk": (cs, ce)}, one best per position."""
    from .everyday_mlm import skipped
    moved = changed_words(src, out)
    words = [(m.span(), m.group()) for m in WORD.finditer(out)]
    res = []
    for cs, rows in tags:
        ce = max((r[1] for r in rows), default=cs)
        for s, e, app, rep in rows:
            w = out[s:e]
            if (s, e) in moved or skipped(out, s, e) or not WORD.fullmatch(w):
                continue
            after = next((v for (a, b), v in words if a >= e), "")
            if app:
                best = max(app, key=app.get)
                if best.lower() not in (w.lower(), after.lower()):
                    res.append({"kind": "app", "s": s, "e": e, "w": best, "p": app[best], "chunk": [cs, ce]})
            if rep and w.lower() in REPL_WORDS:
                best = max(rep, key=rep.get)
                if best.lower() != w.lower():
                    res.append({"kind": "rep", "s": s, "e": e, "w": best, "p": rep[best], "chunk": [cs, ce]})
    return res


def insert_text(out, pr):
    """The proposal applied to out: (new text, edit start, new chunk end offset delta)."""
    w, s, e = pr["w"], pr["s"], pr["e"]
    if pr["kind"] == "app":
        add = w if w == "," else " " + w
        return out[:e] + add + out[e:]
    cased = w[:1].upper() + w[1:] if out[s:e][:1].isupper() else w
    return out[:s] + cased + out[e:]


_LM = {}


def lm_logp(texts, batch=16):
    """Sum of token log-probabilities of each text under SmolLM2-135M (with a BOS-like start), cached by text."""
    path = CACHE / "lm.json"
    cache = _LM.setdefault("c", json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if todo:
        if "m" not in _LM:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.set_num_threads(16)
            _LM["m"] = (AutoTokenizer.from_pretrained(LM, local_files_only=True), AutoModelForCausalLM.from_pretrained(LM, local_files_only=True).eval(), torch)
        tok, model, torch = _LM["m"]
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        order = sorted(todo, key=len)
        for k in range(0, len(order), batch):
            part = order[k:k + batch]
            enc = tok([(tok.bos_token or tok.eos_token) + x for x in part], return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                lp = model(**enc).logits.float().log_softmax(-1)
            tgt = enc["input_ids"][:, 1:]
            got = lp[:, :-1].gather(-1, tgt[..., None])[..., 0] * enc["attention_mask"][:, 1:]
            for x, v in zip(part, got.sum(-1).tolist()):
                cache[x] = round(v, 4)
        path.write_text(json.dumps(cache), encoding="utf-8")
    return [cache[t] for t in texts]


def margins(src_outs):
    """For every 'app' proposal with p >= 0.05 of each (src, out): the LM log-probability margin (with the word - without) on the
    proposal's chunk. Returns {(out, s, e, w): margin}."""
    keys, with_, without = [], [], []
    for out, props in src_outs:
        for pr in props:
            if pr["kind"] == "app" and pr["p"] >= 0.05:
                cs, ce = pr["chunk"]
                new = insert_text(out, pr)
                delta = len(new) - len(out)
                keys.append((out, pr["s"], pr["e"], pr["w"]))
                without.append(out[cs:ce])
                with_.append(new[cs:ce + delta])
    a, b = lm_logp(with_), lm_logp(without)
    return {k: round(x - y, 4) for k, x, y in zip(keys, a, b)}


# --- the confusion-set arm ------------------------------------------------------------------------------------------------------

def confusion_members():
    mem = {}
    for g in confusion_sets():
        for w in g:
            mem.setdefault(w.replace("’", "'"), set()).update(x for x in g if x != w)
    return mem


def conf_proposals(src, out):
    """Every confusion-set word of Standard's output with its members' fill-mask margins: [{"s","e","w","cands":[[member, margin]], "det"}].
    margin = MLM log-probability of the member minus the written word, at the same slot (everyday_mlm's scoring, k masks per piece count)."""
    from . import everyday_mlm as m
    mem = confusion_members()
    moved = changed_words(src, out)
    spans = [(x.start(), x.end()) for x in WORD.finditer(out) if x.group().lower().replace("’", "'") in mem and (x.start(), x.end()) not in moved
             and not m.skipped(out, x.start(), x.end())]
    if not spans:
        return []
    tok = m.mlm()[0]
    enc = tok(out, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    lead = lambda a: tok.convert_ids_to_tokens(ids[a]).startswith("Ġ")
    jobs, seqs, items = [], [], []
    for s, e in spans:
        t = [i for i, (a, b) in enumerate(offs) if a < e and s < b and b > a]
        if not t or offs[t[0]][0] != s or offs[t[-1]][1] != e:
            continue
        a, b = t[0], t[-1] + 1
        w = out[s:e].replace("’", "'")
        cands = {c: m.encode((" " if lead(a) else "") + c) for c in mem[w.lower()]}
        cands = {c: p for c, p in cands.items() if 0 < len(p) <= m.MAX_K}
        item = {"s": s, "e": e, "w": out[s:e], "orig": ids[a:b], "cands": cands}
        items.append(item)
        for k in sorted({b - a} | {len(p) for p in cands.values()}):
            jobs.append((len(items) - 1, k))
            seqs.append(m.windowed(ids, a, b, [tok.mask_token_id] * k))
    res = dict(zip(jobs, m.run(seqs)))
    score = lambda lp, p: sum(float(lp[j, t]) for j, t in enumerate(p))
    dets = m.rw_probs(out, [(it["s"], it["e"]) for it in items]) if items else {}
    return [{"s": it["s"], "e": it["e"], "w": it["w"], "det": dets.get((it["s"], it["e"]), 0.0),
             "cands": [[c, round(score(res[(n, len(p))], p) - score(res[(n, len(it["orig"]))], it["orig"]), 4)] for c, p in it["cands"].items()]}
            for n, it in enumerate(items)]


# --- applying a setting ------------------------------------------------------------------------------------------------------

def clash(x, y):
    """Two (start, end) edits overlap; an insertion (start == end) clashes with a span only strictly inside it, and with another insertion at the same spot."""
    (s, e), (a, b) = x, y
    if s == e:
        return a < s < b or (a == b == s)
    if a == b:
        return s < a < e
    return s < b and a < e


def apply_edits(out, edits):
    """edits: [(start, end, replacement)], later ones dropped where they clash with an earlier one; applied right to left."""
    keep = []
    for s, e, r in sorted(edits, key=lambda x: (x[0], x[1])):
        if not any(clash((s, e), (a, b)) for a, b, _ in keep):
            keep.append((s, e, r))
    for s, e, r in sorted(keep, reverse=True):
        out = out[:s] + r + out[e:]
    return out


def edits_of(out, props, conf, margin_of, setting):
    """The extra edits of a setting {"app": t, "rep": t, "g": (t_low, m) or None, "c": (tau, d) or None} on one output."""
    edits = []
    for pr in props:
        if pr["kind"] == "app":
            use = (setting.get("g") and pr["p"] >= setting["g"][0] and margin_of.get((out, pr["s"], pr["e"], pr["w"]), -99) >= setting["g"][1]) \
                or (setting.get("app") is not None and pr["p"] >= setting["app"])
            if use:
                edits.append((pr["e"], pr["e"], pr["w"] if pr["w"] == "," else " " + pr["w"]))
        elif setting.get("rep") is not None and pr["p"] >= setting["rep"]:
            w = pr["w"]
            edits.append((pr["s"], pr["e"], w[:1].upper() + w[1:] if out[pr["s"]:pr["e"]][:1].isupper() else w))
    if setting.get("c"):
        tau, d = setting["c"]
        for it in conf:
            if it["det"] >= d and it["cands"]:
                c, mg = max(it["cands"], key=lambda x: x[1])
                if mg >= tau:
                    edits.append((it["s"], it["e"], c[:1].upper() + c[1:] if it["w"][:1].isupper() else c))
    return apply_edits(out, edits)


def selftest():
    assert chunks("One two. Three four five.") == [(0, 25)]
    long = " ".join(["Word"] * 40) + ". " + " ".join(["Word"] * 40) + "."
    assert len(chunks(long)) == 2
    assert apply_edits("I went school", [(6, 6, " to")]) == "I went to school"
    assert apply_edits("abc", [(0, 1, "x"), (0, 1, "y")]) == "xbc" and apply_edits("abc", [(1, 1, "X"), (0, 3, "Y")]) == "Y"
    assert apply_edits("abc", [(0, 3, "Y"), (1, 1, "X")]) == "Y" and apply_edits("ab", [(1, 1, "X"), (1, 1, "Z")]) == "aXb"
    pr = {"kind": "app", "s": 2, "e": 6, "w": "to", "p": 0.4, "chunk": [0, 13]}
    assert insert_text("I went school", pr) == "I went to school" and insert_text("I went school", {**pr, "w": ","}) == "I went, school"
    pr = {"kind": "rep", "s": 0, "e": 1, "w": "an", "p": 0.4, "chunk": [0, 5]}
    assert insert_text("A dog", pr) == "An dog"
    out = "I went school"
    props = [{"kind": "app", "s": 2, "e": 6, "w": "to", "p": 0.4, "chunk": [0, 13]}]
    assert edits_of(out, props, [], {}, {"app": 0.3}) == "I went to school"
    assert edits_of(out, props, [], {}, {"app": 0.5}) == out
    assert edits_of(out, props, [], {(out, 2, 6, "to"): 1.0}, {"app": 0.9, "g": (0.2, 0.5)}) == "I went to school"
    assert edits_of(out, props, [], {(out, 2, 6, "to"): 0.1}, {"g": (0.2, 0.5)}) == out
    conf = [{"s": 0, "e": 5, "w": "Their", "det": 0.5, "cands": [["there", 3.0], ["they're", 1.0]]}]
    assert edits_of("Their is a dog", [], conf, {}, {"c": (2.3, 0.1)}) == "There is a dog"
    assert edits_of("Their is a dog", [], conf, {}, {"c": (3.1, 0.1)}) == "Their is a dog"
    assert edits_of("Their is a dog", [], conf, {}, {"c": (2.3, 0.9)}) == "Their is a dog"
    mem = confusion_members()
    assert "there" in mem["their"] and "you're" in mem["your"] and "an" in mem["and"]
    dev_only("kinds-dev")
    print("mc1 selftest ok")



# --- preparing a set: Standard's output, tagger proposals, LM margins, confusion scores ---------------------------------------------

def load(name):
    """A prepared dev set: rows, Standard's final outputs, tagger proposals, LM margins {(out, s, e, w): m}, confusion scores."""
    from .mc import tier_outputs
    rows, pairs, outs = tier_outputs("std", dev_only(name))
    d = json.loads((CACHE / f"prep.{name}.json").read_text(encoding="utf-8"))
    assert d["outs"] == outs, "the reference outputs changed: delete the cache"
    return {"name": name, "rows": rows, "outs": outs, "props": d["props"], "conf": d["conf"], "marg": {(k[0], k[1], k[2], k[3]): k[4] for k in d["marg"]}}


def prep(name, budget=100000):
    t0 = time.time()
    from .mc import tier_outputs
    rows, pairs, outs = tier_outputs("std", dev_only(name))
    tags = tagged(outs)
    print(f"{name}: {len(outs)} texts tagged ({time.time() - t0:.0f} s)", flush=True)
    props = [proposals(src, out, tags.get(out, [])) for (src, _), out in zip(pairs, outs)]
    marg = margins(list(zip(outs, props)))
    print(f"{name}: {len(marg)} LM margins ({time.time() - t0:.0f} s)", flush=True)
    conf = []
    for i, ((src, _), out) in enumerate(zip(pairs, outs)):
        conf.append(conf_proposals(src, out))
        if i % 500 == 499:
            print(f"{name}: confusion {i + 1}/{len(outs)} ({time.time() - t0:.0f} s)", flush=True)
    (CACHE / f"prep.{name}.json").write_text(json.dumps({"outs": outs, "props": props, "marg": [[*k, v] for k, v in marg.items()], "conf": conf}), encoding="utf-8")
    print(f"{name}: prepared ({time.time() - t0:.0f} s)")


# --- the pass rule ----------------------------------------------------------------------------------------------------------------

T_APP = tuple(sorted(T_GRID, reverse=True))  # every grid runs from the most conservative setting to the loosest: ties go to the first
T_REP = T_APP
G_PAIRS = tuple((tl, m) for tl in sorted(G_GRID[0], reverse=True) for m in sorted(G_GRID[1], reverse=True))
C_PAIRS = tuple((tau, d) for tau in sorted(C_GRID[0], reverse=True) for d in sorted(C_GRID[1], reverse=True))
STAGES = {"T": ("app", T_APP, lambda t: {"app": t}), "Trep": ("rep", T_REP, lambda t: {"rep": t}),
          "G": ("g", G_PAIRS, lambda p: {"g": p}), "C": ("c", C_PAIRS, lambda p: {"c": p})}
# missing words are fitted on kinds-dev missing (APPEND tags), real-word on everyday dev real-word (REPLACE tags, confusion sets)
ARMS = {"missing": {"T": ("T",), "G": ("G",), "T+G": ("T", "G")}, "realword": {"T": ("Trep",), "C": ("C",), "T+C": ("Trep", "C")}}
_V = {}


def judge_one(out, text, fixed):
    from .everyday import norm
    from .github_typo import verdict
    k = (out, text, fixed)
    if k not in _V:
        _V[k] = (verdict(out, text, fixed) == "fixed") if text != fixed else (norm(out) != norm(text))  # error row: fixed; twin: alarm
    return _V[k]


def stats(D, kind, setting_of, fold=None):
    """{"fixed": ids of error rows fixed, "alarm": ids of twins changed, "n", "m"} over the kind's rows (one fold, or all)."""
    st = {"fixed": set(), "alarm": set(), "n": 0, "m": 0}
    for r, out, props, conf in zip(D["rows"], D["outs"], D["props"], D["conf"]):
        if r["kind"] != kind or (fold is not None and fold_of(r) != fold):
            continue
        o = edits_of(out, props, conf, D["marg"], setting_of(r))
        err = r["text"] != r["fixed"]
        st["n" if err else "m"] += 1
        if judge_one(o, r["text"], r["fixed"]):
            st["fixed" if err else "alarm"].add(r["id"])
    return st


def pct(st):
    return 100 * len(st["fixed"]) / st["n"], 100 * len(st["alarm"]) / st["m"]


def fit(D, kind, fold, stages, ok=None, slack=0.0):
    """Greedy over the arm's stages: each picks, on the fold, the grid point with the best kind score (R - A) subject to A <= the
    reference's A on that fold (+ slack) and the stage's own constraint ok(setting); the first of equal points wins (grids run
    conservative to loose); "off" is always allowed."""
    base = {}
    for name in stages:
        key, grid, build = STAGES[name]
        ref = pct(stats(D, kind, lambda r: {}, fold))[1]
        best, score = {}, None
        for p in (None,) + tuple(grid):
            s = {**base, **(build(p) if p is not None else {})}
            if p is not None and ok and key == "g" and not ok(s):
                continue
            R, A = pct(stats(D, kind, lambda r: s, fold))
            if A > ref + slack + 1e-9:
                continue
            if score is None or R - A > score + 1e-9:
                best, score = s, R - A
        base = best
    return base


def casual_gate(Dc, limit=0.5):
    """The margin calibration of the pass rule: a setting may add at most `limit` points of changed messages on casual-real dev."""
    from .everyday import norm
    memo = {}
    ref = sum(norm(o) != norm(r["text"]) for r, o in zip(Dc["rows"], Dc["outs"]))

    def ok(s):
        k = json.dumps(s, sort_keys=True)
        if k not in memo:
            n = sum(norm(edits_of(o, p, c, Dc["marg"], s)) != norm(r["text"]) for r, o, p, c in zip(Dc["rows"], Dc["outs"], Dc["props"], Dc["conf"]))
            memo[k] = 100 * (n - ref) / len(Dc["rows"]) <= limit
        return memo[k]
    return ok


def evaluate(D, kind, S):
    """Out-of-fold result of the settings S[f] (fitted on fold f, applied to the other fold) against the reference: the frozen tests 1-4."""
    from .everyday_kinds import rule
    ref = stats(D, kind, lambda r: {})
    out = stats(D, kind, lambda r: S[1 - fold_of(r)])
    (R0, A0), (R1, A1) = pct(ref), pct(out)
    b, c = len(out["fixed"] - ref["fixed"]), len(ref["fixed"] - out["fixed"])
    b2, c2 = len(out["alarm"] - ref["alarm"]), len(ref["alarm"] - out["alarm"])
    folds = []
    for f in (0, 1):
        r0, r1 = pct(stats(D, kind, lambda r: {}, f)), pct(stats(D, kind, lambda r: S[1 - f], f))
        folds.append(round(r1[0] - r0[0], 2))
    gain = (R1 - A1) - (R0 - A0)
    passes, _, bar = rule(gain, ref["n"], ref["m"], b, c, b2, c2)
    p = mcnemar(b, c)
    tests = {"1 R gain >= 4.0 and McNemar p < 0.05": R1 - R0 >= 4.0 and p < 0.05, "2 matched precision (A <= A_ref + 0.5)": A1 <= A0 + 0.5,
             "3 both folds R gain >= 2.0": min(folds) >= 2.0, f"4 kind-score gain >= bar {bar:.2f}": passes}
    return {"R_ref": round(R0, 2), "R": round(R1, 2), "A_ref": round(A0, 2), "A": round(A1, 2), "R_gain": round(R1 - R0, 2), "kind_gain": round(gain, 2),
            "b": b, "c": c, "p": round(p, 4), "b2_new_alarms": b2, "c2_restored": c2, "fold_R_gains": folds, "bar": round(bar, 2),
            "items": ref["n"], "twins": ref["m"], "tests": tests, "verdict": "PASS-DEV (guards pending)" if all(tests.values()) else "FAIL"}


def score(slack="0"):
    t0, res = time.time(), {"rule": "MC1 pass rule", "selection_slack": float(slack), "arms": {}, "fits": {}}
    from .everyday import score as ev_score
    Dk, De, Dc = load("kinds-dev"), load("dev"), load("casual-real-dev")
    ref = ev_score({r["id"]: o for r, o in zip(De["rows"], De["outs"])}, De["rows"])
    refk = ev_score({r["id"]: o for r, o in zip(Dk["rows"], Dk["outs"])}, Dk["rows"])
    res["reference"] = {"dev score": round(ref["score"], 2), "dev kinds": {k: round(v["fixed"] - v["false_alarm"], 2) for k, v in ref["kinds"].items()},
                        "kinds-dev missing": round(refk["kinds"]["missing"]["fixed"] - refk["kinds"]["missing"]["false_alarm"], 2)}
    print("reference", res["reference"], flush=True)
    assert abs(ref["score"] - 57.08) < 0.01 and abs(res["reference"]["kinds-dev missing"] - 3.17) < 0.01, "the reference is not reproduced"
    ok, slack = casual_gate(Dc), float(slack)
    for kind, D in (("missing", Dk), ("realword", De)):
        for arm, stages in ARMS[kind].items():
            S = [fit(D, kind, f, stages, ok, slack) for f in (0, 1)]
            res["fits"][f"{kind} {arm}"] = {"fold0 params": S[0], "fold1 params": S[1], "all": fit(D, kind, None, stages, ok, slack)}
            res["arms"][f"{kind} {arm}"] = got = evaluate(D, kind, S)
            print(kind, arm, json.dumps({k: v for k, v in got.items() if k != "tests"}), [k for k, v in got["tests"].items() if not v], f"{time.time() - t0:.0f} s", flush=True)
    Path("runs/mc1.json" if not slack else f"runs/mc1-slack{slack:g}.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")


def curve():
    """Supplementary (not the frozen text): every grid point of every stage alone, on the whole set, no constraint: fixed gain and new twin
    alarms (items), so the cross-fit's choice can be read against what each setting does. -> runs/mc1-curve.json"""
    out = {}
    for kind, name in (("missing", "kinds-dev"), ("realword", "dev")):
        D = load(name)
        ref = stats(D, kind, lambda r: {})
        for st, (key, grid, build) in STAGES.items():
            if (kind == "missing") != (key in ("app", "g")) and not (kind == "realword" and key in ("rep", "c")):
                continue
            for p in grid:
                s = build(p)
                got = stats(D, kind, lambda r: s)
                out[f"{kind} {st} {p}"] = {"fixed_gain": len(got["fixed"] - ref["fixed"]), "lost": len(ref["fixed"] - got["fixed"]),
                                           "new_alarms": len(got["alarm"] - ref["alarm"]), "n": ref["n"], "m": ref["m"]}
                print(kind, st, p, out[f"{kind} {st} {p}"], flush=True)
    Path("runs/mc1-curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"selftest": selftest, "prep": prep, "score": score, "curve": curve}[sys.argv[1]](*sys.argv[2:])
