"""A pass after Standard + the masked-LM check (everyday_mlm CHOSEN) that turns a
comma doing a full stop's job into a full stop + capital ("Thanks for your letter, it was great..." -> "...letter. It was...").

- The run-on model (data/punct/model, the one runons.py uses) reads the text with its marks taken out, as it was trained; at each
  ", " between two plain words its p(full stop) + p(question) is the splice score. Optionally, unmarked spots in short text too
  (fused run-ons under runons.py's 25 words), at their own threshold.
- Clause check (spaCy en_core_web_sm): the part before the spot (from the last sentence end) and the part after (to the next) are
  parsed alone; each must have a verb root with a subject and no subordinator ("If you come, ..." stays), or with c["imperative"]
  an imperative ("Write soon, tell me...").
The pass is cached per set (runs/everyday-commas.<set>.json); the knobs are tuned on dev without re-running the models.

uv run --extra models python -m nitpicky_eval.everyday_commas propose dev|voice|casual|bea19-dev|conll14 [lo hi]
uv run --extra models python -m nitpicky_eval.everyday_commas tune            (dev only)
uv run --extra models python -m nitpicky_eval.everyday_commas score '<knobs>'  (dev + benchmarks + style + the pass rule)
python -m nitpicky_eval.test_everyday_commas                                  (self-check, no models)
"""
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

from . import everyday_mlm as mlm

PLAIN = re.compile(r"[A-Za-z][A-Za-z']*")
END = re.compile(r"[.!?][\"')\]]*$")
QUOTE = re.compile(r"[\"“”‘’]|(?<!\w)'|'(?!\w)")
FLOOR = 0.2  # fused spots below this splice score are not parsed or cached (comma spots always are)
SUBORD = {"if", "when", "because", "although", "though", "while", "since", "unless", "whether", "as", "after", "before", "until",
          "once", "whereas", "so", "and", "but", "or", "which", "who", "where"}
SUBJ = {"nsubj", "nsubjpass", "expl", "csubj"}
ADVERBS = {"then", "however", "therefore", "so", "otherwise", "instead", "also", "thus", "still", "yet", "now"}
DEFAULT = {"t_comma": 0.5, "t_fused": 1.01, "clause": True, "imperative": False, "quotes": False, "min_left": 2, "min_right": 2,
           "score": "stop", "cut": False, "thanks": False, "lower": False, "adverbs": True}
CHOSEN = {**DEFAULT, "t_comma": 0.6, "t_fused": 0.9, "imperative": True, "score": "cap", "cut": True, "thanks": True,
          "adverbs": False}  # tuned on everyday dev
CHOSEN_C = {**DEFAULT, "score": "cap", "cut": True, "adverbs": False, "min_cut": 3, "t_comma": 0.0, "clause": True, "imperative": False,
            "thanks": True, "t_fused": 0.9, "t_judge": 0.1}  # EV10c: the judge; min_cut from its training rows, the rest tuned on dev
CHOSEN_D = {**CHOSEN_C, "no_parallel": True}  # EV10d: the parallel guard, chosen on the fresh check set
# CS2: CHOSEN_D read with the v2 judge (JUDGE_CS2); t_judge chosen on everyday dev with the fresh sides
# <= 5.0%. The consolidated tiers run it after the MLM (consolidate.COMMAS; nitpicky_eval/cs2.apply).
CS2 = {**CHOSEN_D, "t_judge": 0.5}


@lru_cache(maxsize=1)
def runon_model():
    import torch
    from nitpicky_model.runons import RunOns
    torch.set_num_threads(8)  # the test machine is shared
    return RunOns()


@lru_cache(maxsize=1)
def nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


def spots(words):
    """Word indexes k where a mark could go after words[k]: (k, "comma") if words[k] ends in one comma between two plain words,
    (k, "fused") if words[k] and words[k + 1] are plain words with nothing between."""
    out = []
    for k in range(len(words) - 1):
        w, nxt = words[k], words[k + 1]
        if not PLAIN.match(nxt):
            continue
        if w.endswith(",") and not w.endswith(",,") and PLAIN.fullmatch(w[:-1]):
            out.append((k, "comma"))
        elif PLAIN.fullmatch(w):
            out.append((k, "fused"))
    return out


def clause(doc):
    """'main' if the parse has a verb root with a subject and no subordinator in front, 'imperative' if its root is a bare verb
    that starts it, else None."""
    roots = [t for t in doc if t.dep_ == "ROOT"]
    if len(roots) != 1 or not doc:
        return None
    r = roots[0]
    if doc[0].lower_ in SUBORD or any(c.dep_ == "mark" for c in r.children):
        return None
    if r.pos_ in ("VERB", "AUX") and any(c.dep_ in SUBJ for c in r.children):
        return "main"
    if r.pos_ == "VERB" and r.tag_ == "VB" and r.i == 0:
        return "imperative"
    return None


def propose(text):
    """Every spot whose splice score reaches FLOOR: {k, kind, stop, q, left, right} (q = p(question) > p(full stop))."""
    words = text.split()
    cands = spots(words)
    if not cands:
        return []
    bare = [re.sub(r"\W+$", "", w) or w for w in words]
    probs = runon_model().scores(bare)
    out = []
    for k, kind in cands:
        p = probs[k]
        stop = p[2] + p[3]
        if kind == "fused" and stop < FLOOR:
            continue
        cap = stop  # the same spot with the next word capitalized: the model learned stops mostly before capitals
        if kind == "comma" and bare[k + 1][:1].islower():
            q = runon_model().scores(bare[:k + 1] + [bare[k + 1][0].upper() + bare[k + 1][1:]] + bare[k + 2:])[k]
            cap = q[2] + q[3]
        lo = max([j + 1 for j in range(k) if END.search(words[j])], default=0)
        hi = next((j + 1 for j in range(k + 1, len(words)) if END.search(words[j])), len(words))
        clo = max([j + 1 for j in range(lo, k) if words[j].endswith(",")], default=lo)  # the same, cut at the next comma out
        chi = next((j + 1 for j in range(k + 1, hi) if words[j].endswith(",")), hi)
        left, right = " ".join(words[lo:k + 1]).rstrip(","), " ".join(words[k + 1:hi])
        cleft, cright = " ".join(words[clo:k + 1]).rstrip(","), " ".join(words[k + 1:chi]).rstrip(",")
        out.append({"k": k, "kind": kind, "stop": stop, "cap": cap, "comma": p[1], "q": p[3] > p[2], "lower": not re.search("[A-Z]", text), "left": clause(nlp()(left)), "right": clause(nlp()(right)),
                    "cleft": clause(nlp()(cleft)), "cright": clause(nlp()(cright)), "thanks": cleft.lower().startswith("thank"),
                    "next": words[k + 1].lower(),
                    "nl": k + 1 - lo, "nr": hi - k - 1, "quote": bool(QUOTE.search(" ".join(words[lo:hi])))})
    return out


def apply_decisions(text, prop, c):
    """The text with the knobs' splices fixed: the comma (or nothing) after words[k] becomes . or ?, the next word capitalized."""
    words = text.split()
    ok = {"main"} | ({"imperative"} if c["imperative"] else set())
    done = False
    for s in sorted(prop, key=lambda s: s["k"]):
        need = c["t_comma"] if s["kind"] == "comma" else c["t_fused"]
        p = s[c["score"]] if s["kind"] == "comma" else s["stop"]
        if p < need or s["nl"] < c["min_left"] or s["nr"] < c["min_right"] or (s["quote"] and not c["quotes"]):
            continue
        if (s["lower"] and not c["lower"]) or (s["next"] in ADVERBS and not c["adverbs"]):
            continue  # all-lowercase chat is left alone, as the tier does
        left, right = (s["cleft"], s["cright"]) if c["cut"] else (s["left"], s["right"])
        left = "main" if c["thanks"] and s["thanks"] else left
        if c["clause"] and not (left in ok and right in ok):
            continue
        if s["kind"] == "comma" and c.get("t_judge") is not None and s.get("judge", 0.0) < c["t_judge"]:
            continue  # the splice judge (EV10c) says keep
        if c.get("no_parallel") and s.get("par"):
            continue  # "nothing is proved, nothing is known": the second side repeats the first's opening word
        if c.get("that_sub") and s["next"] == "that":
            continue  # 'that' read as a subordinator again (EV10 dropped it after a dev miss)
        if s.get("cut_min", 99) < c.get("min_cut", 0):
            continue  # each side, cut at the neighbouring commas, needs min_cut words (3: chosen on the judge's training rows)
        k = s["k"]
        words[k] = words[k].rstrip(",") + ("?" if s["q"] else ".")
        nxt = words[k + 1]
        if nxt[:1].islower():
            words[k + 1] = nxt[0].upper() + nxt[1:]
        done = True
    return " ".join(words) if done else text


# --- sets: the reference tier's outputs (Standard + MLM CHOSEN) are this pass's inputs

def reference(name):
    if name.startswith("fresh-"):  # EV10d's fresh check set: raw correct lines, as if the tier left them alone
        return [(s, s) for s in Path(f"data/splice/{name}.txt").read_text(encoding="utf-8").splitlines()]
    return mlm.outputs(name, mlm.CHOSEN)


def cache(name):
    return Path(f"runs/everyday-commas.{name}.json")


def propose_set(name, lo=0, hi=None, limit=600):
    """Resumable and time-limited (limit seconds), so a call stays short on the shared laptop."""
    path = cache(name)
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    t0, n = time.time(), 0
    for _, ref in reference(name)[int(lo):int(hi) if hi else None]:
        if ref in done:
            continue
        done[ref] = propose(ref)
        n += 1
        if time.time() - t0 > float(limit):
            break
    path.write_text(json.dumps(done), encoding="utf-8")
    left = sum(ref not in done for _, ref in reference(name))
    print(f"{name}: {n} new in {time.time() - t0:.0f} s; {len(done)} cached, {left} left")


@lru_cache(maxsize=8)
def props_of(name):
    props = json.loads(cache(name).read_text(encoding="utf-8"))
    jpath = judge_cache(name)
    if jpath.exists():  # the judge's p and the parallel-repeat flag merged into each comma spot
        for ref, got in json.loads(jpath.read_text(encoding="utf-8")).items():
            for s in props.get(ref, []):
                if str(s["k"]) in got:
                    s["judge"], s["par"], s["cut_min"] = got[str(s["k"])]
    return props


# --- the splice judge (EV10c): training/job_splice.py's model on each cached comma spot

JUDGE = Path("data/splice/model")
JUDGE_CS2 = Path("data/splice/model-cs2")  # CS2: the judge retrained with real splice fixes (nitpicky_data.splice_data build2)


def judge_cache(name):
    return Path(f"runs/everyday-commas.judge.{name}.json")


def sides(words, k):
    """(left, right) as the judge was trained: the sentence up to the comma after words[k] (comma left out) and the rest of it."""
    lo = max([j + 1 for j in range(k) if END.search(words[j])], default=0)
    hi = next((j + 1 for j in range(k + 1, len(words)) if END.search(words[j])), len(words))
    return " ".join(words[lo:k + 1]).rstrip(","), " ".join(words[k + 1:hi])


def parallel(left, right):
    a = left.split(", ")[-1].split()
    return bool(a) and a[0].lower() == right.split()[0].lower()


def judge_set(name, batch=64):
    judge_cache(name).write_text(json.dumps(judged(json.loads(cache(name).read_text(encoding="utf-8")), batch)), encoding="utf-8")


def judged(props, batch=64):
    """{text: {k: [judge p, parallel repeat, shorter comma-cut side]}} for every comma spot in props ({text: propose(text)})."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(8)  # the test machine is shared
    tok = AutoTokenizer.from_pretrained(JUDGE)
    model = AutoModelForSequenceClassification.from_pretrained(JUDGE).eval()
    jobs = []
    for ref, prop in props.items():
        words = ref.split()
        jobs += [(ref, s["k"], *sides(words, s["k"])) for s in prop if s["kind"] == "comma"]
    out, t0 = {}, time.time()
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        enc = tok([j[2] for j in chunk], [j[3] for j in chunk], truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.inference_mode():
            ps = model(**enc).logits.softmax(-1)[:, 1].tolist()
        for (ref, k, l, r), q in zip(chunk, ps):
            out.setdefault(ref, {})[str(k)] = [q, parallel(l, r), min(len(l.split(", ")[-1].split()), len(r.split(", ")[0].split()))]
    print(f"{len(jobs)} comma spots judged in {time.time() - t0:.0f} s")
    return out


def outputs(name, c):
    props = props_of(name)
    return [(src, apply_decisions(ref, props[ref], c)) for src, ref in reference(name)]


def dev_score(c):
    from .everyday import score
    rs = mlm.rows()
    return score({r["id"]: o for r, (_, o) in zip(rs, outputs("dev", c))}, rs)


OFF = {**DEFAULT, "t_comma": 1.01, "t_fused": 1.01}


def tune():
    import itertools
    print("reference:", mlm.kinds_line(dev_score(OFF)))
    g = {"t_comma": [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01], "t_fused": [0.9, 0.95, 1.01], "imperative": [False, True],
         "min_left": [2, 3, 4], "min_right": [2, 3, 4], "score": ["stop", "cap"], "cut": [False, True], "thanks": [False, True],
         "adverbs": [True, False]}
    res = sorted(((dev_score({**DEFAULT, **dict(zip(g, v))})["score"], dict(zip(g, v))) for v in itertools.product(*g.values())),
                 key=lambda x: -x[0])
    for s, k in res[:12]:
        print(f"{s:.2f}", json.dumps(k))
    print("best:", mlm.kinds_line(dev_score({**DEFAULT, **res[0][1]})))


def tune_judge():
    """EV10c, dev only. min_cut 3 and no parallel guard are fixed by the judge's training rows, not tuned here."""
    import itertools
    print("reference:", mlm.kinds_line(dev_score(OFF)))
    base = {**DEFAULT, "score": "cap", "cut": True, "adverbs": False, "min_cut": 3}
    g = {"t_judge": [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98], "t_comma": [0.0, 0.3, 0.5, 0.6, 0.8], "clause": [True, False],
         "imperative": [False, True], "thanks": [False, True], "t_fused": [0.9, 1.01]}
    res = sorted(((dev_score({**base, **dict(zip(g, v))})["score"], dict(zip(g, v))) for v in itertools.product(*g.values())),
                 key=lambda x: -x[0])
    for s, k in res[:15]:
        print(f"{s:.2f}", json.dumps(k))
    print("best:", mlm.kinds_line(dev_score({**base, **res[0][1]})))


def score_setting(knobs):
    from .everyday import norm
    from .everyday_12b import bench_score
    c = {**DEFAULT, **(json.loads(knobs) if isinstance(knobs, str) else knobs)}
    rs = mlm.rows()
    base, got = dev_score(OFF), dev_score(c)
    print("reference:", mlm.kinds_line(base))
    print("+ commas: ", mlm.kinds_line(got))
    outs = dict(zip([r["id"] for r in rs], [o for _, o in outputs("dev", c)]))
    refs = dict(zip([r["id"] for r in rs], [o for _, o in reference("dev")]))
    for r in rs:
        if norm(outs[r["id"]]) != norm(refs[r["id"]]):
            tag = "TWIN" if r["text"] == r["fixed"] else ("FIXED" if norm(outs[r["id"]]) == norm(r["fixed"]) else "edit")
            print(f"  {tag} {r['id']} ({r['kind']}): {outs[r['id']]}")
    bench = {}
    for b in mlm.BENCHES:
        ps, memo = outputs(b, c), {}
        bench[b] = bench_score(b, [s for s, _ in ps], [o for _, o in ps], memo)
        ref = bench_score(b, [s for s, _ in ps], [o for _, o in reference(b)], memo)
        print(f"{b}: reference {ref:.2f} -> {bench[b]:.2f} ({sum(o != r for (_, o), (_, r) in zip(ps, reference(b)))} texts changed)",
              flush=True)
    d, B, C, F, K = got["score"], bench["bea19-dev"], bench["conll14"], bench["voice"], bench["casual"]
    bar = 49.31 if c.get("t_judge") is not None else 50.31  # EV10c's bar for the judge, EV10/EV10b's otherwise
    caps = (4.00, 4.85) if c.get("no_parallel") else (3.20, 3.99)  # EV10d: the style rule (reference + 1.0, <= 5.0)
    default = d >= bar and B >= 55.56 and C >= 58.70 and F <= caps[0] and K <= caps[1]
    optin = c.get("t_judge") is None and d >= 51.31 and B >= 55.56 and C >= 58.70 and F <= 5.0 and K <= 5.0
    print("RULE:", "DEFAULT PASS" if default else "OPT-IN PASS" if optin else "NEITHER")
    with open("runs/everyday-commas.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"knobs": c, "dev": d, "kinds": got["kinds"], "false_alarm": got["false_alarm"], "bench": bench,
                             "rule": "default" if default else "opt-in" if optin else "neither"}) + "\n")


def score_test():
    """The test half, ONCE, for the adopted EV10d setting: hash checked; the reference tier's test outputs are EV8's (Standard through
    the built CLI + the MLM at its CHOSEN knobs, both saved); this pass and the judge run on them; both are scored."""
    from .everyday import OUT, TEST_SHA, score, sha256
    path = OUT / "test.jsonl"
    assert sha256(path) == TEST_SHA, "the test half changed"
    rs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    std = json.loads(Path("runs/everyday-mlm.test-standard.json").read_text(encoding="utf-8"))
    mprops = json.loads(mlm.cache("test").read_text(encoding="utf-8"))
    ref = {r["id"]: mlm.apply_decisions(std[r["id"]], mprops[std[r["id"]]], mlm.CHOSEN) for r in rs}
    assert abs(score(ref, rs)["score"] - json.loads(Path("runs/everyday-mlm.test.result.json").read_text(encoding="utf-8"))["mlm"]["score"]) < 1e-9
    cache("test").write_text(json.dumps({o: propose(o) for o in dict.fromkeys(ref.values())}), encoding="utf-8")
    props_of.cache_clear()
    judge_set("test")
    props = props_of("test")
    mine = {i: apply_decisions(o, props[o], CHOSEN_D) for i, o in ref.items()}
    a, b = score(ref, rs), score(mine, rs)
    print("test reference:", mlm.kinds_line(a))
    print("test + commas: ", mlm.kinds_line(b))
    Path("runs/everyday-commas.test.result.json").write_text(json.dumps({"reference": a, "commas": b, "knobs": CHOSEN_D}), encoding="utf-8")


if __name__ == "__main__":
    {"propose": propose_set, "tune": tune, "score": score_setting, "judge": judge_set, "tune_judge": tune_judge, "test": score_test}[sys.argv[1]](*sys.argv[2:])
