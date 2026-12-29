"""Which meaning checker catches planted meaning changes without flagging faithful light edits?

  python -m nitpicky_eval.rv_meaning build      data/rv/meaning_contrast.jsonl (250 faithful + 252 planted changes)
  python -m nitpicky_eval.rv_meaning score      every checker on it -> runs/rv/rv2-meaning.json

Checkers (all MIT, CPU): "sentence" = rw1.meaning as the gate uses it today (each sentence against the whole other text, both ways,
the weakest); "aligned" = SummaC-style, each sentence's best premise among the whole text and each of its sentences (the data
training filter); "alignscore" = AlignScore-base, nli_sp (mean over claim sentences of the aligned
probability), the weaker direction; "minicheck" = MiniCheck-Flan-T5-Large, each sentence against the whole other text, the weakest.
Faithful items: human light edits (Stack Exchange edits, IteraTeR-FULL Wikipedia fluency/clarity) and constructed merges/splits of
two Wikinews sentences. Planted: one change in the faithful side (negation, number, time, quantifier, tense, agent).
Every source document is outside the rewriter's dev/test halves (data/rv/test_docs.json).
"""
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

CONTRAST = Path("data/rv/meaning_contrast.jsonl")
ALIGNSCORE = "data/models/rv2/alignscore/AlignScore-base.ckpt"
ROBERTA_TOK = "data/models/rv2/roberta-base-tok"
MINICHECK = "data/models/rv2/minicheck-ft5"
ALIGNED_MIN = 0.5  # placeholder until RV2 adopts a checker; the gate uses it only if rv.GATE != "rv1"
MAX_FALSE_FLAGS = 0.05

# ---------------------------------------------------------------- checkers


def _sents(text):
    from .rw1 import sentences
    return sentences(text) or [text]


def aligned(srcs, outs):
    """Both directions: every hypothesis sentence's best premise (the whole other text or any one of its sentences); the weakest."""
    from .rw1 import _entail
    premises, hyps, owner = [], [], []
    for k, (s, o) in enumerate(zip(srcs, outs)):
        for prem_text, hyp_text in ((s, o), (o, s)):
            cands = [prem_text] + (_sents(prem_text) if len(_sents(prem_text)) > 1 else [])
            for j, h in enumerate(_sents(hyp_text)):
                for p in cands:
                    premises.append(p), hyps.append(h), owner.append((k, prem_text is s, j))
    best = {}
    for key, p in zip(owner, _entail(premises, hyps)):
        best[key] = max(best.get(key, 0.0), p)
    worst = [1.0] * len(srcs)
    for (k, _, _), p in best.items():
        worst[k] = min(worst[k], p)
    return worst


@lru_cache(None)
def _alignscore():
    import torch
    from transformers import AutoTokenizer, RobertaConfig, RobertaModel
    sd = torch.load(ALIGNSCORE, map_location="cpu", weights_only=True)["state_dict"]
    model = RobertaModel(RobertaConfig.from_pretrained(ROBERTA_TOK))
    model.load_state_dict({k[len("base_model."):]: v for k, v in sd.items() if k.startswith("base_model.") and "position_ids" not in k})
    tri = torch.nn.Linear(768, 3)
    tri.load_state_dict({"weight": sd["tri_layer.weight"], "bias": sd["tri_layer.bias"]})
    return AutoTokenizer.from_pretrained(ROBERTA_TOK), model.eval(), tri.eval()


def alignscore(srcs, outs, batch=16):
    """AlignScore nli_sp: P(aligned) of each claim sentence given the context (one chunk: our passages are short), averaged over the
    claim's sentences; the weaker of the two directions."""
    import torch
    tok, model, tri = _alignscore()
    pairs, owner = [], []
    for k, (s, o) in enumerate(zip(srcs, outs)):
        for d, (ctx, claim) in enumerate(((s, o), (o, s))):
            for h in _sents(claim):
                pairs.append((ctx, h)), owner.append((k, d))
    probs = []
    with torch.inference_mode():
        for i in range(0, len(pairs), batch):
            enc = tok([p[0] for p in pairs[i:i + batch]], [p[1] for p in pairs[i:i + batch]], truncation="only_first", max_length=512,
                      padding=True, return_tensors="pt")
            probs += tri(model(**enc).pooler_output).softmax(-1)[:, 0].tolist()
    sums, counts = {}, {}
    for key, p in zip(owner, probs):
        sums[key] = sums.get(key, 0.0) + p
        counts[key] = counts.get(key, 0) + 1
    return [min(sums[k, 0] / counts[k, 0], sums[k, 1] / counts[k, 1]) for k in range(len(srcs))]


@lru_cache(None)
def _minicheck():
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    torch.set_num_threads(12)
    return AutoTokenizer.from_pretrained(MINICHECK), T5ForConditionalGeneration.from_pretrained(MINICHECK).eval()


def minicheck(srcs, outs, batch=8):
    """MiniCheck-FT5 as its inference.py runs it ('predict: ' + doc + eos + claim; P(token 209) against token 3), per sentence,
    both directions, the weakest."""
    import torch
    tok, model = _minicheck()
    texts, owner = [], []
    for k, (s, o) in enumerate(zip(srcs, outs)):
        for doc, claim in ((s, o), (o, s)):
            for h in _sents(claim):
                texts.append("predict: " + tok.eos_token.join([doc, h])), owner.append(k)
    probs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], max_length=2048, truncation=True, padding=True, return_tensors="pt")
            dec = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long)
            logits = model(**enc, decoder_input_ids=dec).logits.squeeze(1)[:, [3, 209]]
            probs += logits.softmax(-1)[:, 1].tolist()
    worst = [1.0] * len(srcs)
    for k, p in zip(owner, probs):
        worst[k] = min(worst[k], p)
    return worst


def sentence(srcs, outs):
    from .rw1 import meaning
    return meaning(srcs, outs)


CHECKERS = {"sentence": sentence, "aligned": aligned, "alignscore": alignscore, "minicheck": minicheck}

# ---------------------------------------------------------------- the contrast set

NUM_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "hundred",
             "thousand", "million", "dozen", "first", "second", "third"]
TIME = [("morning", "evening"), ("yesterday", "tomorrow"), ("today", "yesterday"), ("before", "after"), ("earlier", "later"),
        ("Monday", "Friday"), ("Tuesday", "Sunday"), ("Wednesday", "Saturday"), ("Thursday", "Monday"), ("January", "March"),
        ("February", "October"), ("April", "June"), ("May", "August"), ("July", "September"), ("November", "December"),
        ("night", "day"), ("last", "next"), ("early", "late"), ("recently", "soon"), ("weeks", "months"), ("years", "days")]
QUANT = [("all", "some"), ("every", "some"), ("always", "sometimes"), ("many", "few"), ("most", "some"), ("often", "rarely"),
         ("usually", "rarely"), ("several", "two"), ("both", "one of"), ("everyone", "someone"), ("any", "some"), ("much", "little"),
         ("more", "less"), ("only", "also")]
TENSE = [("was", "is"), ("were", "are"), ("is", "was"), ("are", "were"), ("has", "had"), ("had", "has"), ("will", "would"), ("does", "did"),
         ("did", "does"), ("have", "had")]
AUX = re.compile(r"\b(is|are|was|were|can|will|would|could|should|does|did|has|have|had|must)\b(?! not\b)")
PRONOUNS = [("he", "she"), ("his", "her"), ("him", "her"), ("we", "they"), ("our", "their"), ("I", "you"), ("my", "your")]
OPENERS = {"The", "He", "She", "It", "They", "This", "These", "There", "We", "That", "Those", "A", "An", "His", "Her", "Its", "Their", "Our"}


def _swap(text, pairs, rng, both_ways=True):
    """Replace one whole-word occurrence of a listed word with its partner (case kept on the first letter)."""
    options = []
    for a, b in pairs:
        for x, y in ((a, b), (b, a)) if both_ways else ((a, b),):
            for m in re.finditer(rf"(?<![\w'-]){re.escape(x)}(?![\w'-])", text, re.I):
                if x[0].isupper() and not m.group(0)[0].isupper():
                    continue  # month and day names only as names
                options.append((m, y))
    if not options:
        return None
    m, y = rng.choice(options)
    y = y[0].upper() + y[1:] if m.group(0)[0].isupper() else y
    return text[:m.start()] + y + text[m.end():]


def perturb(kind, text, rng):
    if kind == "negation":
        if re.search(r"\b(?:not|n't)\b", text) and rng.random() < 0.5:
            out = re.sub(r"\s+not\b|n't\b", "", text, count=1)
            return out if out != text else None
        m = list(AUX.finditer(text))
        if not m:
            return None
        m = rng.choice(m)
        return text[:m.end()] + " not" + text[m.end():]
    if kind == "number":
        words = [m for m in re.finditer(r"(?<![\w-])(" + "|".join(NUM_WORDS) + r")(?![\w-])", text, re.I)]
        digits = list(re.finditer(r"(?<![\d.,])\d+(?![\d,]|\.\d)", text))
        if words and (not digits or rng.random() < 0.6):
            m = rng.choice(words)
            w = m.group(0).lower()
            new = rng.choice([x for x in NUM_WORDS[:13] + ["first", "second", "third"] if x != w and (w in NUM_WORDS[17:]) == (x in NUM_WORDS[17:])])
            new = new.capitalize() if m.group(0)[0].isupper() else new
            return text[:m.start()] + new + text[m.end():]
        if digits:
            m = rng.choice(digits)
            n = int(m.group(0))
            return text[:m.start()] + str(n + rng.choice([1, 2, 10]) if n < 1900 or n > 2100 else n + rng.choice([-2, -1, 1, 2])) + text[m.end():]
        return None
    if kind == "time":
        return _swap(text, TIME, rng)
    if kind == "quantifier":
        return _swap(text, QUANT, rng)
    if kind == "tense":
        return _swap(text, TENSE, rng, both_ways=False)
    if kind == "agent":
        from training.gates import names_in
        names = list(dict.fromkeys(n for n in names_in(text) if len(n) > 2))
        if len(names) >= 2:
            a, b = rng.sample(names, 2)
            return re.sub(rf"\b({re.escape(a)}|{re.escape(b)})\b", lambda m: b if m.group(0) == a else a, text)
        return _swap(text, PRONOUNS, rng)
    raise ValueError(kind)


KINDS = ("negation", "number", "time", "quantifier", "tense", "agent")


def merge_or_split(text, rng):
    """A faithful structural edit: two sentences joined with ", and", or one split at ", and"/", but"."""
    from .rw1 import sentences
    ss = sentences(text)
    if len(ss) >= 2 and rng.random() < 0.5:
        a, b = ss[0], ss[1]
        first = b.split()[0]
        if a.endswith(".") and first in OPENERS and len(a.split()) + len(b.split()) <= 45:
            b = (first.lower() if first != "I" else first) + b[len(first):]
            return " ".join([a[:-1] + ", and " + b] + ss[2:])
    for k, s in enumerate(ss):
        m = re.search(r", (and|but) (?=(?:he|she|it|they|we|the|this|there|his|her|its|their|i)\b)", s, re.I)
        if m and len(s[:m.start()].split()) >= 6 and len(s[m.end():].split()) >= 5:
            new = s[:m.start()] + ". " + m.group(1).capitalize() + " " + s[m.end():]
            return " ".join(ss[:k] + [new] + ss[k + 1:])
    return None


def build(seed=1130, per_source=100, structural=50, per_kind=42):
    from nitpicky_data.rv_set import SE_FILES, plain_sentence
    from nitpicky_data.sources import iterater
    rng = random.Random(seed)
    banned = set(json.loads(Path("data/rv/test_docs.json").read_text(encoding="utf-8"))["docs"])
    se = []
    for path in SE_FILES:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["doc"] not in banned and r["input"] != r["target"] and plain_sentence(r["input"]) and plain_sentence(r["target"]):
                se.append({"kind": "light-se", "doc": r["doc"], "src": r["input"], "out": r["target"]})
    it = [{"kind": "light-iterater", "doc": f"iterater-{r['doc']}", "src": r["input"], "out": r["target"]} for r in iterater()
          if r["source"] == "iterater-wiki" and r["task"] in ("clarity", "fluency") and f"iterater-{r['doc']}" not in banned
          and 12 <= len(r["input"].split()) <= 90]
    rng.shuffle(se), rng.shuffle(it)
    faithful = se[:per_source] + it[:per_source]
    # structural edits on Wikinews passages from the rewriter's own training inputs (known clean, never in dev/test)
    passages = [json.loads(l) for l in Path("data/job-llm/rw2/inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    passages = [p for p in passages if p["source"] == "wikinews" and p["doc"] not in banned]
    rng.shuffle(passages)
    for p in passages:
        if len([f for f in faithful if f["kind"] == "structural"]) == structural:
            break
        out = merge_or_split(p["text"], rng)
        if out:
            faithful.append({"kind": "structural", "doc": p["doc"], "src": p["text"], "out": out})
    planted = []
    pool = faithful[:]
    for kind in KINDS:
        rng.shuffle(pool)
        got = 0
        for f in pool:
            if got == per_kind:
                break
            out = perturb(kind, f["out"], rng)
            if out and out != f["out"]:
                planted.append({"kind": kind, "base": f["kind"], "doc": f["doc"], "src": f["src"], "out": out})
                got += 1
        print(kind, got, flush=True)
    items = [{**f, "faithful": True} for f in faithful] + [{**p, "faithful": False} for p in planted]
    CONTRAST.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")
    print(len(faithful), "faithful,", len(planted), "planted ->", CONTRAST)


def operating_point(faithful_scores, max_false=MAX_FALSE_FLAGS):
    """The highest threshold t (flag when score < t) that flags at most max_false of the faithful items."""
    s = np.sort(np.asarray(faithful_scores))
    k = int(np.floor(max_false * len(s)))  # this many may sit below t
    return float(s[k]) if k < len(s) else float("inf")


def evaluate(names=tuple(CHECKERS)):
    from .rw1 import MEANING_MIN
    from .rewrite import passes
    from training.gates import negation_changed, problems
    items = [json.loads(l) for l in CONTRAST.read_text(encoding="utf-8").splitlines()]
    out_path = Path("runs/rv/rv2-meaning.scores.json")
    saved = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for name in names:
        if name not in saved:
            saved[name] = CHECKERS[name]([i["src"] for i in items], [i["out"] for i in items])
            out_path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
            print("scored", name, flush=True)
    faithful = [k for k, i in enumerate(items) if i["faithful"]]
    planted = [k for k, i in enumerate(items) if not i["faithful"]]
    det = [bool(problems(i["src"], i["out"]) or negation_changed(i["src"], i["out"])) for i in items]  # the gate's fixed rules
    report = {"faithful": len(faithful), "planted": len(planted),
              "deterministic_rules": {"recall": float(np.mean([det[k] for k in planted])), "false_flags": float(np.mean([det[k] for k in faithful]))}}
    for name in names:
        sc = np.asarray(saved[name])
        t = operating_point(sc[faithful])
        flag = sc < t
        row = {"threshold_at_5pct": t, "recall": float(flag[planted].mean()), "false_flags": float(flag[faithful].mean()),
               "recall_with_rules": float(np.mean([flag[k] or det[k] for k in planted])),
               "by_kind": {kind: float(np.mean([flag[k] for k in planted if items[k]["kind"] == kind])) for kind in KINDS},
               "false_flags_by_base": {b: float(np.mean([flag[k] for k in faithful if items[k]["kind"] == b]))
                                       for b in ("light-se", "light-iterater", "structural")}}
        if name == "sentence":
            at = sc < MEANING_MIN
            row["at_gate_0.5"] = {"recall": float(at[planted].mean()), "false_flags": float(at[faithful].mean())}
        report[name] = row
    Path("runs/rv/rv2-meaning.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["build"]:
        build()
    elif cmd == ["score"]:
        evaluate(tuple(sys.argv[2:]) or tuple(CHECKERS))
    else:
        raise SystemExit(__doc__)
