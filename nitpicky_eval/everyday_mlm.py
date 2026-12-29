"""Distilroberta-base reads each text after the shipped Standard tier.

- Real-word slips: a free lowercase word ("free" = Standard didn't change it; spell.py's guards for handles, links, code, quotes,
  chat) is masked; candidates are lexicon words 1-2 edits away (spell.py's OSA search) plus the sound-alike sets. Each is scored as
  the sum of its pieces' log-probabilities with as many masks as it has pieces, the original word the same way; with the
  noisy-channel prior (log P(typo | word), data/spell_channel.json) it must beat the original by a threshold.
- Missing words: one <mask> at each gap between two free words; the likeliest word of a closed list must reach a probability and
  the neighbours' masked scores must rise by a margin with it in.
The MLM pass is cached per set (runs/everyday-mlm.<set>.json: every candidate that beats the original, every insert), so the knobs
are tuned on dev without re-running the model.

uv run --extra models python -m nitpicky_eval.everyday_mlm propose dev [lo hi]   (then voice, casual, bea19-dev, conll14)
uv run --extra models python -m nitpicky_eval.everyday_mlm tune                      (dev only)
uv run --extra models python -m nitpicky_eval.everyday_mlm score '<knobs json>'      (dev + benchmarks + style + the rule)
uv run --extra models python -m nitpicky_eval.everyday_mlm test [k/n]                (the test half, ONCE, for the adopted setting)
uv run --extra models python -m nitpicky_eval.everyday_mlm export                    (ONNX fp32 + int8 in data/onnx/mlm)
uv run --extra models python -m nitpicky_eval.everyday_mlm speed 40 torch|fp32|int8
Missing small words (EV11, knob "mw"; off in CHOSEN):
uv run --no-sync python -m nitpicky_eval.everyday_mlm prior                          (data/insert_prior.json from training shares)
uv run --extra models python -m nitpicky_eval.everyday_mlm gaps dev 580              (gap pass, resumable slices; then the other sets)
uv run --extra models python -m nitpicky_eval.everyday_mlm score '{..., "mw": true, "p_prior": 0.1, "p_mlm": 0.9, "d_mw": null}'
Insert head (EV11b, knob "head"; off in CHOSEN; model in data/insert/head from training/job_insert.py):
uv run --extra models python -m nitpicky_eval.everyday_mlm head dev 580              (head pass, resumable slices)
"""
import difflib
import hashlib
import json
import math
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

from nitpicky_model import rules, spell

from .easy_merge import QUOTES, SOUND, WORD
from .everyday import SLANG, norm

MODEL = "distilroberta-base"
CLOSED = ("to", "a", "an", "the", "want", "is", "are", "was", "be", "have", "of", "for", "it", "I", "you", "that", "and", "in", "on")
CHAT2 = {"rn", "bc", "ty", "np", "af", "ur", "yw", "fr", "ig", "ik", "nm", "tf", "wb", "gg"}  # two-letter chat
SKIP = spell.CHAT | spell.INFORMAL_PIECES | set(re.search(r"\((lol\|[^)]*)\)", SLANG.pattern)[1].split("|")) | CHAT2
URL = re.compile(r"\S*://\S+|www\.\S+|\S+@\S+\.\w+")
QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”')  # quoted stretches (no insert slot inside)
LOWER = re.compile(r"[a-z]+(?:'[a-z]+)?")
TITLE = re.compile(r"[A-Z][a-z]+")
MAX_K = 3          # pieces a candidate may have
INS_FLOOR = 0.02   # an insert is looked at (neighbour passes) only from this probability
WINDOW = 200       # tokens either side of a slot in long texts
DEV = Path("data/everyday/dev.jsonl")
STD = Path("runs/everyday-cli.dev.json")
TIER = Path("runs/everyday-mlm.tier.json")  # the shipped tier's outputs on the benchmarks and style sets (everyday_12b.bench_sets)
BENCHES = ("voice", "casual", "bea19-dev", "conll14")
DEFAULT = {"t_real": 3.0, "t_unknown": 3.0, "w_ch": 1.0, "cand_min": 100, "max_d": 2, "min_len": 2, "starts": False,
           "p_ins": 0.5, "d_ins": 1.0}
CHOSEN = {**DEFAULT, "t_real": 8, "t_unknown": 5, "cand_min": 10, "p_ins": 0.2, "d_ins": 15}  # tuned on everyday dev
# CHOSEN + precision blocks on real chat (mp_blocks). CHOSEN stays as it was so running
# harnesses (SE2, N12, everyday_layers, pf) keep comparing like for like.
MP1 = {**CHOSEN, "acronym": 3, "plural": True, "t_risky": 9, "t_d2": 7}
# Knobs rw_gate (a real-word candidate fires only at a slip probability
# >= rw_gate), rw_hi / rw_t (from rw_hi the margin is rw_t, not t_real); off unless set. Props need rw_props() first.
RW_HEAD = Path("data/realword/head")
RWD1 = {**MP1, "rw_gate": 0.02, "rw_hi": 0.1, "rw_t": 2}  # RWD1; MP1 and CHOSEN unchanged
# The adopted setting: RWD1, which holds MP1's knobs. CHOSEN, MP1 and RWD1 stay by name so
# recorded results reproduce. Its rw_* knobs read the detector's probabilities: props go through rw_props() first.
# BF1 fix 4: + keep, a dictionary word the main tagger keeps with p >= 0.98 is left (needs
# spell.context_model set up: everyday_t6.adopted() / an arm's setup). RWD1 stays by name.
BF1 = {**RWD1, "keep": 0.98}
ADOPTED = BF1
# Standard-browser's MLM. ADOPTED's knobs without the
# insert pass ("ins": False), read through BM1's exact gates (nitpicky_eval/bm1.gate: same outputs, far fewer MLM rows) and the fp16
# graphs data/onnx/bm2/{mlm,detector}.f16.onnx (328 MB, fp32 compute). Python only; not ported.
BROWSER = {**BF1, "ins": False}


@lru_cache(maxsize=20000)
def candidates(w):
    """Lowercase lexicon words within 2 edits of w (OSA, as flag 13 searches), plus w's sound-alikes: {word: distance}."""
    from rapidfuzz import process
    from rapidfuzz.distance import OSA
    keys = spell.lexicon()
    found = {c: d for key, d, _ in process.extract(w.replace("'", ""), spell.lexicon_keys(), scorer=OSA.distance, score_cutoff=2, limit=None)
             for c in keys[key]}
    for group in SOUND:
        if w in group:
            found.update({c: 1 for c in group if " " not in c})
    found.pop(w, None)
    return {c: OSA.distance(w, c) for c in found}


def skipped(text, s, e):
    """spell.py / easy_merge.spelling_edits' guards: handles, tags, paths, links, inline code, quoted words, chat words, digits
    or identifiers glued on, dialect apostrophes."""
    w = text[s:e]
    on = rules.ON  # rule toggles: the same guards as the spelling layer, each switched off alone
    if on["chat-words"] and w.lower() in SKIP or not w.isascii():
        return True
    if on["inline-code"] and any(a <= s < b for a, b in (m.span() for m in re.finditer(r"`[^`]*`", text))) or on["identifiers"] and any(
            a <= s < b for a, b in (m.span() for m in URL.finditer(text))):
        return True
    if spell.FLAGS["quoted"] and s > 0 and text[s - 1] in QUOTES and text[e:e + 1] in QUOTES:
        return True
    before, after = text[max(0, s - 1):s], text[e:e + 2]
    return bool(on["identifiers"] and (before and (before in "@#/\\.:_-" or before.isdigit()) or after[:1].isdigit() or after[:1] == "_"
                or (after[:1] in "@/.-" and after[1:2].isalnum())) or on["dropped-g"] and after[:1] in ("'", "’"))


def free_spans(src, std):
    """Words of Standard's output it didn't change (as (start, end) in std) and the insert slots between two such words:
    [(left span, right span)]. A slot is ONE space in std and in src (Standard deleting a comma makes none; no newlines or space
    runs), and passes the real-word path's guards (skipped: code, links, handles, chat words) on both words, outside quotes."""
    a, b = list(WORD.finditer(src)), list(WORD.finditer(std))
    free = []  # per equal block: [(src span, std span)]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [m.group() for m in a], [m.group() for m in b], autojunk=False).get_opcodes():
        if tag == "equal":
            free.append([(a[i1 + k].span(), b[j1 + k].span()) for k in range(j2 - j1)])
    words = [y for block in free for _, y in block]
    quoted = [m.span() for m in QUOTED.finditer(std)]
    gaps = [(l, r) for block in free for (sl, l), (sr, r) in zip(block, block[1:])
            if std[l[1]:r[0]] == " " and src[sl[1]:sr[0]] == " " and not skipped(std, *l) and not skipped(std, *r)
            and not any(q0 < l[1] and r[0] < q1 for q0, q1 in quoted)]
    return words, gaps


# --- the model pass

@lru_cache(maxsize=1)
def mlm():
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForMaskedLM.from_pretrained(MODEL).eval()
    torch.set_num_threads(16)  # the test machine's 16 cores (6 + 8 + 2): 0.8 s against 1.1 s at 8 on an 18-word sentence
    return tok, model, torch


@lru_cache(maxsize=200000)
def encode(text):
    return tuple(mlm()[0].encode(text, add_special_tokens=False))


def run(seqs, batch=64):
    """Log-probabilities at each sequence's <mask> slots: [tensor (masks, vocab)]."""
    tok, model, torch = mlm()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    got = {}
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        n = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), n), tok.pad_token_id)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            att[r, :len(seqs[i])] = 1
        with torch.no_grad():  # the vocabulary head only at the masks (it is most of the cost over every position)
            hidden = model.roberta(input_ids=ids, attention_mask=att).last_hidden_state
            rows, cols = (ids == tok.mask_token_id).nonzero(as_tuple=True)
            lp = model.lm_head(hidden[rows, cols]).log_softmax(-1)
        for r, i in enumerate(idx):
            got[i] = lp[rows == r]
    return [got[i] for i in range(len(seqs))]


def windowed(ids, a, b, fill):
    """ids with tokens a:b replaced by fill, cut to WINDOW tokens either side in long texts (<s> and </s> kept)."""
    seq = ids[:a] + fill + ids[b:]
    if len(seq) <= 512:
        return seq
    lo, hi = max(1, a - WINDOW), min(len(seq) - 1, a + len(fill) + WINDOW)
    return [ids[0]] + seq[lo:hi] + [ids[-1]]


def propose(text, words, gaps, has_caps=True, real_words=True):
    """Every real-word candidate that beats the original in the MLM alone, and every closed-list insert from INS_FLOOR.
    real_words: True (every word of words), or the spans to look at (words still maps the gaps' neighbours).
    Order a port must keep: each word's candidates are cut to the 20 best by MLM score HERE, before apply_decisions' filters
    (cand_min, max_d, min_len, dialect_swap), so a candidate ranked 21st never fires even when the ones above it are filtered out."""
    if text[:1].islower():  # the first word has no space before it, and in lowercase its pieces are those of a word's middle ("hope": "h", "ope")
        on = lambda sp: (sp[0] + 1, sp[1] + 1)
        got = propose(" " + text, [on(w) for w in words], [(on(l), on(r)) for l, r in gaps], has_caps, real_words if isinstance(real_words, bool) else [on(w) for w in real_words or []])
        return {"real": [{**x, "s": x["s"] - 1, "e": x["e"] - 1} for x in got["real"]], "ins": [{**x, "pos": x["pos"] - 1} for x in got["ins"]]}
    tok = mlm()[0]
    enc = tok(text, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    span = {}  # word (s, e) -> token span, when the tokens cover exactly the word
    for s, e in words:
        t = [i for i, (a, b) in enumerate(offs) if a < e and s < b and b > a]
        if t and offs[t[0]][0] == s and offs[t[-1]][1] == e:
            span[(s, e)] = (t[0], t[-1] + 1)
    lead = lambda a: tok.convert_ids_to_tokens(ids[a]).startswith("Ġ")
    pieces = lambda c, a: encode((" " if lead(a) else "") + c)
    jobs, seqs = [], []

    def ask(key, seq):
        jobs.append(key)
        seqs.append(seq)

    real = []
    for s, e in (words if real_words is True else real_words or []):
        w = text[s:e]
        start = not re.search(r"\w", text[:s]) or re.search(r"[.!?][\"')\]]*\s+$", text[:s])
        cls = "real" if LOWER.fullmatch(w) and spell.known(w) else "unknown" if LOWER.fullmatch(w) else \
            "start" if start and TITLE.fullmatch(w) else None
        if cls is None or (s, e) not in span or skipped(text, s, e) or len(w) < 2 or spell.term(w) or spell.irregular(w):
            continue
        a, b = span[(s, e)]
        cased = (lambda c: c[:1].upper() + c[1:]) if cls == "start" else (lambda c: c)
        cands = {cased(c): (d, pieces(cased(c), a)) for c, d in candidates(w.lower()).items()}
        cands = {c: v for c, v in cands.items() if len(v[1]) <= MAX_K}
        ks = {b - a} | {len(p) for _, p in cands.values()}
        item = {"s": s, "e": e, "w": w, "cls": cls, "orig_ids": ids[a:b], "cands": cands, "ks": sorted(ks)}
        real.append(item)
        for k in item["ks"]:
            ask(("real", len(real) - 1, k), windowed(ids, a, b, [tok.mask_token_id] * k))
    closed = {w: encode(" " + w) for w in CLOSED}
    closed = {w: p[0] for w, p in closed.items() if len(p) == 1 and (w != "I" or has_caps)}
    gap_items = []
    for l, r in gaps:
        if l in span and r in span and lead(span[r][0]):
            gap_items.append({"pos": r[0], "l": span[l], "r": span[r]})
            ask(("gap", len(gap_items) - 1), windowed(ids, span[r][0], span[r][0], [tok.mask_token_id]))
    res = dict(zip(jobs, run(seqs)))
    score = lambda lp, p: sum(float(lp[j, t]) for j, t in enumerate(p))
    out_real = []
    for n, item in enumerate(real):
        orig = score(res[("real", n, len(item["orig_ids"]))], item["orig_ids"])
        better = []
        for c, (d, p) in item["cands"].items():
            m = score(res[("real", n, len(p))], p)
            if m > orig:
                better.append([c, m, d, spell.channel_logp(item["w"].lower(), c.lower()), spell.counts().get(c.lower(), 0)])
        out_real.append({"s": item["s"], "e": item["e"], "w": item["w"], "cls": item["cls"], "orig": orig,
                         "cands": sorted(better, key=lambda x: -x[1])[:20]})
    # inserts: the best closed-list word, then the neighbours' masked scores with and without it
    ins, seqs2, jobs2 = [], [], []
    for n, g in enumerate(gap_items):
        lp = res[("gap", n)][0]
        w, t = max(closed.items(), key=lambda kv: float(lp[kv[1]]))
        if math.exp(float(lp[t])) < INS_FLOOR:
            continue
        (la, lb), (ra, rb) = g["l"], g["r"]
        with_w = ids[:ra] + [t] + ids[ra:]
        for name, seq, (a, b) in (("lo", ids, (la, lb)), ("ro", ids, (ra, rb)), ("li", with_w, (la, lb)), ("ri", with_w, (ra + 1, rb + 1))):
            jobs2.append((len(ins), name, seq[a:b]))
            seqs2.append(windowed(seq, a, b, [tok.mask_token_id] * (b - a)))
        ins.append({"pos": g["pos"], "w": w, "lp": float(lp[t])})
    nb = {}
    for (i, name, p), lp in zip(jobs2, run(seqs2)):
        nb[(i, name)] = score(lp, p)
    for i, item in enumerate(ins):
        item["delta"] = nb[(i, "li")] + nb[(i, "ri")] - nb[(i, "lo")] - nb[(i, "ro")]
        item.update({x: nb[(i, x)] for x in ("lo", "ro", "li", "ri")})
    return {"real": out_real, "ins": ins}


# --- decisions (cheap; tuned on dev)

@lru_cache(maxsize=1)
def dialects():
    """(US-only, British-only) words of SCOWL's two large lists. A word in only one of them is the writer's dialect and left alone
    (on dev the MLM turned "marvellous" into "marvelous" and "dreamt" into "dreamed")."""
    us, gb = (set(spell.find(n).read_text(encoding="utf-8").split()) for n in ("us", "gb"))
    return us - gb, gb - us


# US/GB spelling rules (SCOWL's variant lists aren't on disk): two words one rule apart, one of them in only one dialect's list,
# are a variant pair ("practice" / "practise", "licence" / "license", "tyre" / "tire").
VARIANTS = (("our", "or"), ("re", "er"), ("is", "iz"), ("ys", "yz"), ("ll", "l"), ("c", "s"), ("mme", "m"), ("ogue", "og"),
            ("ae", "e"), ("oe", "e"), ("ey", "y"), ("y", "i"), ("t", "ed"))


def variant(w, c):
    return any(w[:i] + y + w[i + len(x):] == c for a, b in VARIANTS for x, y in ((a, b), (b, a)) for i in range(len(w)) if w.startswith(x, i))


def dialect_swap(w, c):
    """A dialect-only word changed to anything outside its dialect, or one member of a US/GB variant pair into the other (either way:
    "practice" -> "practise" too, though both are British)."""
    us, gb = dialects()
    w, c = w.lower(), c.lower()
    return (w in gb and c not in gb) or (w in us and c not in us) or (bool({w, c} & (us | gb)) and variant(w, c))


# MP1: knobs off unless set (CHOSEN sets none). Each looks at the word's BEST
# candidate after CHOSEN's filters and, when it objects, leaves the word alone (it never falls back to a runner-up: blocking
# "animes" -> "anime" must not give "animes" -> "times").
VOWEL = re.compile(r"[aeiouy]")


def mp_blocks(item, gap, c, d, k):
    """acronym = n: a lowercase word of n letters or fewer with no vowel ("dlc", "js", "wk", "mr"), known or not, is an acronym or
    chat; plural: the best guess only drops the word's plural -s / -es ("sausages" -> "sausage", "animes" -> "anime"); t_risky: a
    best guess that is risky by PF1's rule (spell.risky: a new first letter or 3+ changes) needs this margin; t_d2: a two-edit guess
    on a word outside the dictionary needs this margin."""
    w = item["w"].lower()
    return bool(k.get("acronym") and item["w"].islower() and len(w) <= k["acronym"] and not VOWEL.search(w)
                or k.get("plural") and (w == c.lower() + "es" or w == c.lower() + "s" and not w.endswith("ss"))  # "yess" isn't one
                or k.get("t_risky") is not None and gap < k["t_risky"] and spell.risky(w, c.lower())
                or k.get("t_d2") is not None and item["cls"] == "unknown" and d >= 2 and gap < k["t_d2"])


def corrected(text, item, k):
    """RWD2 (knob "cr_t"; item["cr"]: corrector.scores of the word): the corrector's best candidate, if it beats the typed word by cr_t and passes the same fences as the
    masked model's: cand_min, max_d, dialect, mp_blocks, the main tagger's "keep". cr_meaning: never a pronoun or a tense for another (either can be what was meant)."""
    from rapidfuzz.distance import OSA

    from nitpicky_data.reword_rows import guess
    w, r = item["w"], item["cr"]
    ok = [(v - r["own"], c) for c, v in r["cands"].items() if spell.counts().get(c, 0) >= k["cand_min"] and OSA.distance(w, c) <= k["max_d"]
          and len(w) >= k["min_len"] and not dialect_swap(w, c)]
    gap, c = max(ok, default=(-99.0, None))
    if gap < k["cr_t"] or k.get("cr_meaning") and guess(w, c) or mp_blocks(item, gap, c, OSA.distance(w, c), {**k, "t_risky": k.get("cr_risky")}):
        return None
    return None if k.get("keep") is not None and spell.keep_prob(text, item["s"]) >= k["keep"] else c


def apply_decisions(text, prop, k):
    """The text with the knobs' edits applied: per word the best candidate by MLM + w_ch * channel, if it beats the original by
    t_real (t_unknown for words outside the dictionary; starts only with k["starts"]); inserts with p >= p_ins and delta >= d_ins
    that don't touch a replaced word."""
    edits = []
    for item in prop["real"] if rules.ON["real-words"] else []:  # rule "real-words" off: no word is replaced
        if item["cls"] == "start" and not k["starts"]:
            continue
        if item["cls"] == "real" and k.get("cr_t") is not None and "cr" in item:
            if c := corrected(text, item, k):
                edits.append((item["s"], item["e"], c))
            continue
        need = k["t_unknown"] if item["cls"] in ("unknown", "start") else k["t_real"]
        if item["cls"] == "real" and k.get("rw_gate") is not None:  # RWD1: the slip detector's probability (rw_props puts it in)
            if item.get("rw", 0.0) < k["rw_gate"]:
                continue
            if k.get("rw_hi") is not None and item.get("rw", 0.0) >= k["rw_hi"]:
                need = k["rw_t"]
        ok = [(m + k["w_ch"] * ch - item["orig"], c, d) for c, m, d, ch, f in item["cands"]
              if f >= k["cand_min"] and d <= k["max_d"] and len(item["w"]) >= k["min_len"] and not dialect_swap(item["w"], c)]
        if ok and max(ok)[0] >= need and not mp_blocks(item, *max(ok), k) and not (
                k.get("keep") is not None and item["cls"] == "real" and spell.keep_prob(text, item["s"]) >= k["keep"]):
            # BF1 fix 4 ("keep"): a dictionary word the main tagger keeps with p >= keep stays; on web text the MLM turned rare
            # real words into common ones ("pleats" -> "plates", "escapee" -> "escape"). Reads spell.context_model (Standard's main).
            edits.append((item["s"], item["e"], max(ok)[1]))
    # An insert at pos sits between the left word (it ends at pos - 1: slots are one space, free_spans) and the right word (starts
    # at pos); it is dropped when either was replaced. Capitalized words ("I") never go into text without capitals.
    touched = {p for s, e, _ in edits for p in (s, e)}
    caps = any(ch.isupper() for ch in text)
    for item in prop["ins"] if k.get("ins", True) and rules.ON["missing-words"] else []:  # BM2: BROWSER has no insert pass
        if item["lp"] >= math.log(k["p_ins"]) and item["delta"] >= k["d_ins"] and item["pos"] not in touched and item["pos"] - 1 not in touched:
            edits.append((item["pos"], item["pos"], item["w"] + " "))
    done = {s for s, e, _ in edits if s == e}
    for g in prop.get("gaps", []) if k.get("mw") else []:  # EV11: inserts the training-data prior and the MLM agree on
        if g["pos"] in touched or g["pos"] - 1 in touched or g["pos"] in done:
            continue
        w = gap_choice(g, k, prop.get("t12", frozenset()))
        w = "I" if w == "i" else w
        if w and (caps or w.islower()):
            edits.append((g["pos"], g["pos"], w + " "))
    done = {s for s, e, _ in edits if s == e}
    mlm_at = {g["pos"]: g["lp"] for g in prop.get("gaps", [])}
    for g in prop.get("head", []) if k.get("head") else []:  # EV11b: the insert head's word, from t_head (never a neighbour's copy);
        w, p = g["top"][0] if g["top"] else (None, 0)       # with head_mlm, the MLM must give that word head_mlm or more there too
        agree = (not k.get("head_mlm") or mlm_at.get(g["pos"], {}).get(w, -99.0) >= math.log(k["head_mlm"])) and \
            (not k.get("head_12b") or (g["l"], w, g["r"]) in prop.get("t12", ()))  # head_12b: the 12B inserted it there too
        cased = "I" if w == "i" else w
        if p >= k["t_head"] and agree and w not in (g["l"], g["r"]) and not {g["pos"], g["pos"] - 1} & touched and g["pos"] not in done \
                and (caps or cased.islower()):
            edits.append((g["pos"], g["pos"], cased + " "))
    curly = "’" in text and "'" not in text  # a candidate's apostrophe follows the text's
    for s, e, r in sorted(edits, reverse=True):
        text = text[:s] + (r.replace("'", "’") if curly else r) + text[e:]
    return text


# --- sets

def rows():
    return [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines()]


def pairs(name):
    """[(source, the shipped tier's output)] for dev or one of BENCHES."""
    if name == "dev":
        std = json.loads(STD.read_text(encoding="utf-8"))["outputs"]
        return [(r["text"], std[r["id"]]) for r in rows()]
    if name == "test" or name.startswith("kinds-"):  # EV12: the kinds set's halves, and the everyday test half (hash checked)
        from .everyday_kinds import pairs_of
        return pairs_of(name)
    if not TIER.exists():
        from .everyday_12b import bench_sets
        TIER.write_text(json.dumps({b: [list(x) for x in zip(i, t)] for b, (i, t, _) in bench_sets().items()}), encoding="utf-8")
    return [tuple(x) for x in json.loads(TIER.read_text(encoding="utf-8"))[name]]


# Caches: {"header": what made them, "entries": {key(src, std): result}}. Keyed by the source too: every pass reads only the words
# free_spans(src, std) leaves free, so an item and its twin with the same Standard output need their own entries. A cache whose header
# differs (pass version, backend, the set's Standard outputs) is refused, never mixed.
VERSION = 2  # (src, std) keys, slots one space in both texts, insert guards, the head per sentence
OLD = Path("runs/prefix-2026-11-27")  # the pre-fix caches ({std: result}); per-word and per-slot results are carried over from them


def key(src, std):
    return json.dumps([src, std])


def sha(path, n=16):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def made_by(name):
    """The Standard that made the set's outputs: the CLI slices' provenance (dev), the EV12 sidecar, or the Python tier (benchmarks)."""
    if name == "dev":
        got = {json.dumps({k: p[k] for k in ("binary_sha256", "commit")}) for f in Path("runs").glob("everyday-cli.dev.*.json")
               if (p := json.loads(f.read_text(encoding="utf-8")).get("provenance"))}
        return [json.loads(x) for x in sorted(got)]
    if name in BENCHES:
        return "Python tier: everyday_12b.bench_sets -> " + str(TIER)
    side = Path(f"runs/kinds-cli.{name}.provenance.json")
    return json.loads(side.read_text(encoding="utf-8")) if side.exists() else "unrecorded"


def header(name, backend):
    std = hashlib.sha256(json.dumps(pairs(name)).encode()).hexdigest()
    return {"version": VERSION, "backend": backend, "standard": {"pairs_sha256": std, "made_by": made_by(name)}}


def mlm_backend():
    return f"{MODEL} " + ("onnx" if SESSION else "torch fp32")


def load(path, head):
    if not path.exists():
        return {}
    got = json.loads(path.read_text(encoding="utf-8"))
    if got.get("header") != head:
        raise SystemExit(f"{path}: stale cache, made by {json.dumps(got.get('header'))[:300]}, not {json.dumps(head)[:300]}; "
                         "move it away and run the pass again")
    return got["entries"]


def save(path, head, entries):
    path.write_text(json.dumps({"header": head, "entries": entries}), encoding="utf-8")


def old(path):
    p = OLD / path.name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def cache(name):
    return Path(f"runs/everyday-mlm.{name}.json")


def propose_set(name, lo=0, hi=None):
    path, head = cache(name), header(name, mlm_backend())
    done, prev = load(path, head), old(path)
    todo = pairs(name)[int(lo):int(hi) if hi else None]
    t0, n = time.time(), 0
    for src, std in todo:
        k = key(src, std)
        if k in done:
            continue
        words, gaps = free_spans(src, std)
        # a word's result depends on the text and its span alone, so a pre-fix result for the same span is exact
        have = {(r["s"], r["e"]): r for r in prev.get(std, {}).get("real", [])}
        got = propose(std, words, gaps, has_caps=any(ch.isupper() for ch in std), real_words=[w for w in words if w not in have])
        got["real"] = sorted(got["real"] + [have[w] for w in words if w in have], key=lambda r: r["s"])
        done[k] = got
        n += 1
        if n % 200 == 0:
            save(path, head, done)
            print(f"{name}: {n} in {time.time() - t0:.0f} s", flush=True)
    save(path, head, done)
    print(f"{name}: {n} new texts in {time.time() - t0:.0f} s ({(time.time() - t0) / max(n, 1) * 1000:.0f} ms a text); {len(done)} cached")


@lru_cache(maxsize=8)
def props_of(name):
    return load(cache(name), header(name, mlm_backend()))


def outputs(name, knobs):
    ps = pairs(name)
    keys = [key(src, std) for src, std in ps]
    props = props_of(name)
    if knobs.get("mw"):
        gaps = gaps_of(name)
        t12 = twelve_b(name) if knobs.get("agree12b") or knobs.get("or12b") is not None else [""] * len(ps)
        props = {k: {**props[k], "gaps": gaps[k], "t12": inserted_words(src, o)} for k, (src, _), o in zip(keys, ps, t12)}
    if knobs.get("head"):
        heads, gaps = head_of(name), (gaps_of(name) if knobs.get("head_mlm") else {})
        props = {k: {**props[k], "head": heads[k], **({"gaps": gaps[k]} if gaps else {})} for k in keys}
        if knobs.get("head_12b"):
            props = {k: {**props[k], "t12": inserted_words(src, o)} for k, (src, _), o in zip(keys, ps, twelve_b(name))}
    return [(src, apply_decisions(std, props[k], knobs)) for k, (src, std) in zip(keys, ps)]


def dev_score(knobs):
    from .everyday import score
    rs = rows()
    got = score({r["id"]: o for r, (_, o) in zip(rs, outputs("dev", knobs))}, rs)
    return got


def kinds_line(got):
    k = got["kinds"]
    return (f"dev {got['score']:.2f} fixed {got['fixed']:.1f} wrong {got['wrong']:.1f} FA {got['false_alarm']:.1f} | "
            + " ".join(f"{n} {k[n]['fixed']:.1f}/{k[n]['false_alarm']:.1f}" for n in k))


def tune():
    """Dev only, in two stages: the real-word knobs with inserts off, then the insert knobs on the best of those."""
    import itertools
    off = {**DEFAULT, "t_real": 99, "t_unknown": 99, "p_ins": 1.01}
    print("Standard alone:", kinds_line(dev_score(off)))

    def grid(base, g):
        out = []
        for vals in itertools.product(*g.values()):
            k = {**base, **dict(zip(g, vals))}
            out.append((dev_score(k)["score"], k))
        return sorted(out, key=lambda x: -x[0])
    real = grid(off, {"t_real": [1, 2, 3, 4, 5, 6, 8, 99], "t_unknown": [2, 3, 5, 8, 99], "w_ch": [0, 0.5, 1.0], "cand_min": [10, 100, 1000],
                      "max_d": [1, 2], "min_len": [2, 3, 4], "starts": [False, True]})
    for s, k in real[:8]:
        print(f"real {s:.2f}", json.dumps(k))
    best = real[0][1]
    ins = grid(best, {"p_ins": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01], "d_ins": [-2, 0, 2, 4, 6, 8, 10, 15]})
    for s, k in ins[:8]:
        print(f"ins {s:.2f}", json.dumps(k))
    print("best:", kinds_line(dev_score(ins[0][1])))
    Path("runs/everyday-mlm.tune.json").write_text(json.dumps({"real": real[:100], "ins": ins[:100]}), encoding="utf-8")


# pass rules: (default dev bar, opt-in dev bar, BEA dev floor, CoNLL floor); fiction <= 3.20 / casual <= 3.99 by default,
# both <= 5.0 opt-in. EV8 vs the shipped tier; EV11 (missing small words, knob "mw") vs Standard + MLM (CHOSEN).
RULES = {"EV8": (47.94, 49.94, 55.56, 58.54), "EV11": (50.31, 51.31, 55.56, 58.70)}
# EV11b (knob "head", or "mw" with the 12B for the desktop opt-in): dev bars, floors, then (fiction, casual) caps default / opt-in
EV11B = {"default": 49.31, "desktop": 48.81, "bea": 55.56, "conll": 58.70, "style": (4.00, 4.85), "style_optin": (10.0, 10.0)}


def score_setting(knobs):
    from .everyday_12b import bench_score
    knobs = {**DEFAULT, **(json.loads(knobs) if isinstance(knobs, str) else knobs)}
    rs = rows()
    got = dev_score(knobs)
    base = dev_score({**DEFAULT, "t_real": 99, "t_unknown": 99, "p_ins": 1.01})
    print("Standard:", kinds_line(base))
    print("+ MLM:   ", kinds_line(got))
    outs = dict(zip([r["id"] for r in rs], [o for _, o in outputs("dev", knobs)]))
    for r in rs:
        if r["source"] == "owner" and r["id"] in ("owner-1", "owner-4", "owner-7", "owner-10", "owner-1-ok", "owner-4-ok", "owner-7-ok"):
            print(f"  {r['id']}: {outs[r['id']]!r}")
    owner = [r for r in rs if r["source"] == "owner" and r["text"] != r["fixed"]]
    print("owner fixed:", sum(norm(outs[r["id"]]) == norm(r["fixed"]) for r in owner), "of", len(owner),
          "| owner twins changed:", [r["id"] for r in rs if r["source"] == "owner" and r["text"] == r["fixed"] and norm(outs[r["id"]]) != norm(r["text"])])
    memo, bench = {}, {}
    for b in BENCHES:
        ps = outputs(b, knobs)
        bench[b] = bench_score(b, [s for s, _ in ps], [o for _, o in ps], memo)
        std = bench_score(b, [s for s, _ in ps], [t for _, t in pairs(b)], memo)
        ref = f" | CHOSEN {bench_score(b, [s for s, _ in ps], [o for _, o in outputs(b, CHOSEN)], memo):.2f}" if knobs.get("mw") else ""
        print(f"{b}: Standard {std:.2f} -> {bench[b]:.2f}{ref}", flush=True)
    d, B, C, F, K = got["score"], bench["bea19-dev"], bench["conll14"], bench["voice"], bench["casual"]
    dev_bar, optin_bar, bea_bar, conll_bar = RULES["EV11" if knobs.get("mw") else "EV8"]
    default = d >= dev_bar and B >= bea_bar and C >= conll_bar and F <= 3.20 and K <= 3.99
    optin = d >= optin_bar and B >= bea_bar and C >= conll_bar and F <= 5.0 and K <= 5.0
    print("RULE:", "DEFAULT PASS" if default else "OPT-IN PASS" if optin else "NEITHER")
    if knobs.get("head") or knobs.get("mw"):
        r = EV11B
        floors = B >= r["bea"] and C >= r["conll"]
        ok_d = floors and d >= r["default"] and F <= r["style"][0] and K <= r["style"][1]
        ok_o = floors and d >= r["desktop"] and F <= r["style_optin"][0] and K <= r["style_optin"][1]
        print("EV11b RULE:", "DEFAULT PASS" if ok_d else "DESKTOP OPT-IN PASS (if it needs the 12B)" if ok_o else "NEITHER")
    entry = {"knobs": knobs, "dev": got["score"], "kinds": got["kinds"], "false_alarm": got["false_alarm"], "bench": bench,
             "rule": "default" if default else "opt-in" if optin else "neither"}
    with open("runs/everyday-mlm.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def score_test(part=None):
    """The test half, scored ONCE for the adopted setting: its hash checked, Standard's outputs through the built CLI
    (part "k/n": one slice, saved, so each call is short), the MLM pass on them (cached), then both scored with CHOSEN."""
    from nitpicky_model.rust_engine import CLI as BUILT
    from .everyday import OUT, TEST_SHA, extension_outputs, score, sha256
    path = OUT / "test.jsonl"
    assert sha256(path) == TEST_SHA, "the test half changed"
    rs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    std_path = Path("runs/everyday-mlm.test-standard.json")
    std = json.loads(std_path.read_text(encoding="utf-8")) if std_path.exists() else {}
    if part:
        k, n = map(int, part.split("/"))
        lo, hi = len(rs) * k // n, len(rs) * (k + 1) // n
        outs, _, provenance = extension_outputs([r["text"] for r in rs[lo:hi]], cli=BUILT)
        std.update({r["id"]: o for r, o in zip(rs[lo:hi], outs)})
        std_path.write_text(json.dumps(std), encoding="utf-8")
        print(f"test rows {lo}-{hi}: Standard done ({provenance['commit'][:7]})")
        return
    assert len(std) == len(rs), f"{len(std)} Standard outputs for {len(rs)} rows"
    path, head = cache("test"), header("test", mlm_backend())
    done = load(path, head)
    t0 = time.time()
    for r in rs:
        s, k = std[r["id"]], key(r["text"], std[r["id"]])
        if k not in done:
            done[k] = propose(s, *free_spans(r["text"], s), has_caps=any(ch.isupper() for ch in s))
            if len(done) % 200 == 0:
                save(path, head, done)
            if time.time() - t0 > 500:  # resumable; nothing is scored until every text has its MLM pass
                save(path, head, done)
                print(f"MLM pass: {len(done)} texts cached, run again")
                return
    save(path, head, done)
    mine = {r["id"]: apply_decisions(std[r["id"]], done[key(r["text"], std[r["id"]])], CHOSEN) for r in rs}
    a, b = score(std, rs), score(mine, rs)
    print("test Standard:", kinds_line(a))
    print("test + MLM:   ", kinds_line(b))
    Path("runs/everyday-mlm.test.result.json").write_text(json.dumps({"standard": a, "mlm": b, "knobs": CHOSEN}), encoding="utf-8")


# --- missing small words (EV11): an insert prior from human GEC training data

PRIOR = Path("data/insert_prior.json")
FCE_TRAIN = Path("data/everyday/sources/fce/fce/m2/fce.train.gold.bea19.m2")
WI_TRAIN = Path("data/wi_locness/wi+locness/m2/ABC.train.gold.bea19.m2")
CLANG8 = Path("data/train/clang8.train.jsonl")
TOKS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+|\S")
PRIOR_FLOOR = 0.002  # gap_choice never takes a word below this prior (p_prior is tuned from here up)
N_EXT = 80  # the prior's most-inserted one-piece words: the MLM is asked about each of them at every gap


def merged(toks):
    """M2 tokens -> [(word, first index, last index)], clitics ("n't", "'s") glued back so "do n't" reads as "don't"."""
    out = []
    for i, t in enumerate(toks):
        if out and (t.lower() == "n't" or (t[:1] == "'" and t[1:].isalpha())):
            out[-1] = (out[-1][0] + t, out[-1][1], i)
        else:
            out.append((t, i, i))
    return out


def count_pairs(words, gaps, ins, pairs):
    """words [lowercase token]; gaps {i: inserted word before words[i]}; counts word-word neighbours and one-word inserts."""
    for i in range(1, len(words)):
        l, r = words[i - 1], words[i]
        if WORD.fullmatch(l) and WORD.fullmatch(r):
            pairs[(l, r)] += 1
            if i in gaps:
                ins[(l, r)][gaps[i]] += 1


def build_prior():
    """data/insert_prior.json: one-word inserts between two words, counted on FCE train (minus everyday's held-out essays), W&I
    train (annotator 0, M: edits) and cLang-8 train (word-level diff), with how often each word pair stands side by side in the
    learners' text. Never everyday dev/test, the GitHub Typo Corpus or any tool's outputs."""
    from collections import Counter, defaultdict
    from .everyday import fce_essay_ids
    held = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["fce_essays"])
    ins, pairs, n = defaultdict(Counter), Counter(), Counter()
    for path in (FCE_TRAIN, WI_TRAIN):
        blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
        essays = fce_essay_ids(path) if path == FCE_TRAIN else [None] * len(blocks)
        for essay, block in zip(essays, blocks):
            if path == FCE_TRAIN and (essay is None or f"fce:{essay}" in held):
                continue
            lines = block.split("\n")
            toks = lines[0][2:].split()
            ws = merged(toks)
            starts = {f: k for k, (_, f, _) in enumerate(ws)}
            gaps = {}
            for a in lines[1:]:
                span, kind, fix, *_, who = a[2:].split("|||")
                s, e = map(int, span.split())
                if who == "0" and kind.startswith("M:") and s == e and s in starts and WORD.fullmatch(fix):
                    gaps[starts[s]] = fix.lower()
            count_pairs([w.lower() for w, _, _ in ws], gaps, ins, pairs)
            n[path.name] += 1
    for line in CLANG8.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        a, b = TOKS.findall(r["input"].lower()), TOKS.findall(r["target"].lower())
        gaps = {}
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag == "insert" and j2 - j1 == 1 and WORD.fullmatch(b[j1]):
                gaps[i1] = b[j1]
        count_pairs(a, gaps, ins, pairs)
        n["clang8"] += 1
    keep = {k for k, c in ins.items() if sum(c.values()) >= 1}
    out = {"sentences": n, "ins": {f"{l} {r}": dict(c) for (l, r), c in ins.items() if (l, r) in keep},
           "pairs": {f"{l} {r}": c for (l, r), c in pairs.items() if (l, r) in keep}}
    left, right, total = defaultdict(Counter), defaultdict(Counter), Counter()
    for (l, r), c in pairs.items():  # how often each word is a left / right neighbour at all (the backoff's denominators)
        total[("L", l)] += c
        total[("R", r)] += c
    for (l, r), c in ins.items():
        for w, k in c.items():
            left[l][w] += k
            right[r][w] += k
    out["left"] = {l: [total[("L", l)], dict(c)] for l, c in left.items()}
    out["right"] = {r: [total[("R", r)], dict(c)] for r, c in right.items()}
    words = Counter()
    for c in ins.values():
        words.update(c)
    out["words"] = dict(words.most_common())
    out["n_pairs"] = sum(pairs.values())
    PRIOR.write_text(json.dumps(out), encoding="utf-8")
    print(n, f"{len(out['ins'])} word pairs with an insert; top words:", list(words.most_common(30)))


@lru_cache(maxsize=1)
def prior():
    return json.loads(PRIOR.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def insert_prior(l, r, smooth=2.0):
    """{word: P(word inserted between l and r)}: the pair's own counts, smoothed toward P(w | l) P(w | r) / P(w) (capped at 1)."""
    P = prior()
    l, r = l.lower(), r.lower()
    key = f"{l} {r}"
    own, n = P["ins"].get(key, {}), P["pairs"].get(key, 0)
    nl, cl = P["left"].get(l, [0, {}])
    nr, cr = P["right"].get(r, [0, {}])
    out = {}
    for w in set(own) | (set(cl) & set(cr)):
        pw = P["words"][w] / P["n_pairs"]
        back = min(1.0, (cl.get(w, 0) / nl) * (cr.get(w, 0) / nr) / pw) if nl and nr else 0.0
        out[w] = (own.get(w, 0) + smooth * back) / (n + smooth)
    return out


@lru_cache(maxsize=1)
def ext_words():
    """{prior word: its one RoBERTa piece}: the N_EXT words inserted most often in the training data that are one piece."""
    out = {}
    for w in prior()["words"]:
        p = encode(" I" if w == "i" else " " + w)
        if len(p) == 1:
            out[w] = p[0]
        if len(out) == N_EXT:
            return out
    return out


def gap_choice(g, k, t12=frozenset()):
    """The word to insert at a gap, or None: the MLM's probability >= p_mlm, the prior >= p_prior, (if d_mw is set) the
    neighbours' masked scores rise by d_mw with it in, and (with agree12b) the 12B inserted it there too (t12, inserted_words);
    the best by MLM log-probability + log prior. With or12b set, a word the 12B inserted there also passes on its own if the MLM gives
    it or12b or more (0: any word the 12B inserted). Never a copy of a neighbour ("very [very] much", "as [as] well")."""
    pr = insert_prior(g["l"], g["r"])
    ok = [(lp + math.log(pr[w]), w) for w, lp in g["lp"].items()
          if pr.get(w, 0) >= max(k["p_prior"], PRIOR_FLOOR) and lp >= math.log(k["p_mlm"]) and (k.get("d_mw") is None or g["d"].get(w, -99) >= k["d_mw"])
          and (not k.get("agree12b") or (g["l"], w, g["r"]) in t12)]
    if k.get("or12b") is not None:
        ok += [(g["lp"].get(w, -99.0) - 99, w) for l, w, r in t12 if (l, r) == (g["l"], g["r"]) and
               (k["or12b"] == 0 or g["lp"].get(w, -99.0) >= math.log(k["or12b"]))]  # ranked below the prior path's words
    ok = [x for x in ok if x[1] not in (g["l"], g["r"])]
    return max(ok)[1] if ok else None


def propose_gaps(text, gaps):
    """At each gap between two free words: the MLM's log-probability of every ext_words() word (from 1e-4), and the neighbours'
    masked-score rise with the word in for its three likeliest words (from 0.01, prior from PRIOR_FLOOR)."""
    tok = mlm()[0]
    enc = tok(text, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    def span(s, e):
        t = [i for i, (a, b) in enumerate(offs) if a < e and s < b and b > a]
        return (t[0], t[-1] + 1) if t and offs[t[0]][0] == s and offs[t[-1]][1] == e else None
    ext = ext_words()
    items, seqs = [], []
    for l, r in gaps:
        ls, rs = span(*l), span(*r)
        if ls and rs and tok.convert_ids_to_tokens(ids[rs[0]]).startswith("Ġ"):
            items.append({"pos": r[0], "l": text[l[0]:l[1]].lower(), "r": text[r[0]:r[1]].lower(), "ls": ls, "rs": rs})
            seqs.append(windowed(ids, rs[0], rs[0], [tok.mask_token_id]))
    jobs, seqs2 = [], []
    for g, lp in zip(items, run(seqs)):
        lp = lp[0]
        g["lp"] = {w: round(float(lp[t]), 3) for w, t in ext.items() if float(lp[t]) >= math.log(1e-4)}
        pr = insert_prior(g["l"], g["r"])  # the neighbour passes only where the prior could let the word in (they are the cost)
        top = [w for w in sorted(g["lp"], key=lambda w: -g["lp"][w]) if g["lp"][w] >= math.log(0.01) and pr.get(w, 0) >= PRIOR_FLOOR][:3]
        (la, lb), (ra, rb) = g.pop("ls"), g.pop("rs")
        for name, seq, (a, b) in ([("lo", ids, (la, lb)), ("ro", ids, (ra, rb))] if top else []) + [
                (x + w, ids[:ra] + [ext[w]] + ids[ra:], ab) for w in top for x, ab in (("li", (la, lb)), ("ri", (ra + 1, rb + 1)))]:
            jobs.append((g, name, seq[a:b]))
            seqs2.append(windowed(seq, a, b, [tok.mask_token_id] * (b - a)))
        g["d"] = {w: 0.0 for w in top}
    nb = {}
    for (g, name, p), lp in zip(jobs, run(seqs2)):
        nb[(id(g), name)] = sum(float(lp[j, t]) for j, t in enumerate(p))
    for g in items:
        g["d"] = {w: round(nb[(id(g), "li" + w)] + nb[(id(g), "ri" + w)] - nb[(id(g), "lo")] - nb[(id(g), "ro")], 3) for w in g["d"]}
    return items


@lru_cache(maxsize=8)
def twelve_b(name):
    """[the 12B's raw answer on each source of pairs(name)]: dev from EV7's saved answers (sentence by sentence, as
    everyday_12b.per_text rebuilds them), the benchmarks and style sets from the probe's saved outputs (L1, same order)."""
    from . import everyday_12b as x
    if name == "dev" or name == "test" or name.startswith("kinds-"):  # EV12's sets: only the texts the 12B was asked (kinds_12b)
        from .everyday_diagnose import sentences
        answers = {}
        for f in Path("runs").glob("everyday-12b.*-*.json" if name == "dev" else f"kinds-12b.{name}.*-*.json"):
            answers.update(json.loads(f.read_text(encoding="utf-8"))["answers"])
        texts = [src for src, _ in pairs(name)]
        return [x.per_text(t, p, answers, None) for t, p in zip(texts, sentences(texts))]
    from .__main__ import read_lines
    out = [x.first_line(p) for p in read_lines(Path(f"runs/llm-probe-gemma4-12b.{name}.txt"))]
    assert len(out) == len(pairs(name)), name
    return out


def inserted_words(src, hyp):
    """{(left, word, right)}: one-word inserts between two words of src that hyp makes (lowercase)."""
    a, b = [w.lower() for w in TOKS.findall(src)], [w.lower() for w in TOKS.findall(hyp)]
    return {(a[i1 - 1], b[j1], a[i1]) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if tag == "insert" and j2 - j1 == 1 and 0 < i1 < len(a) and WORD.fullmatch(b[j1])}


# --- EV11b: the insert head (training/job_insert.py; distilroberta-base fine-tuned on nitpicky_data/insert_data.py's rows)

HEAD_DIR = Path("data/insert/head")


@lru_cache(maxsize=1)
def insert_head():
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    model = AutoModelForTokenClassification.from_pretrained(HEAD_DIR, dtype=torch.float32).eval()
    torch.set_num_threads(16)
    return AutoTokenizer.from_pretrained(HEAD_DIR), model, json.loads((HEAD_DIR / "head.json").read_text(encoding="utf-8"))["classes"], torch


def by_sentence(gaps, parts):
    """[(start, sentence, its slots)] for the sentences of parts ([(start, sentence)]) with a slot inside (none spans two)."""
    out = [(a, s, [g for g in gaps if a <= g[0][0] and g[1][1] <= a + len(s)]) for a, s in parts]
    return [x for x in out if x[2]]


def head_gaps(text, gaps, parts):
    """At each slot between two free words: the head's three likeliest words for the slot before the right word, [[word, p]].
    One sentence at a time (parts: as the tier cuts the text, everyday_diagnose.sentences), at max_length 128, as it was trained."""
    tok, model, classes, torch = insert_head()
    out = []
    for start, sent, mine in by_sentence(gaps, parts):
        assert text[start:start + len(sent)] == sent, (text, start, sent)
        enc = tok(sent, truncation=True, max_length=128, return_offsets_mapping=True)
        at = {start + a: i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > a}
        with torch.no_grad():
            p = model(input_ids=torch.tensor([enc["input_ids"]])).logits[0].softmax(-1)
        for l, r in mine:
            if r[0] in at:
                top = p[at[r[0]], 1:].topk(3)
                out.append({"pos": r[0], "l": text[l[0]:l[1]].lower(), "r": text[r[0]:r[1]].lower(), "none": round(float(p[at[r[0]], 0]), 4),
                            "top": [[classes[i], round(float(v), 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())]})
    return out


@lru_cache(maxsize=1)
def rw_head():
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    model = AutoModelForTokenClassification.from_pretrained(RW_HEAD, dtype=torch.float32).eval()
    return AutoTokenizer.from_pretrained(RW_HEAD), model, torch


def rw_probs(text, spans):
    """{(s, e): the detector's slip probability at the word's first piece} for word spans of text (one forward, max_length 512)."""
    tok, model, torch = rw_head()
    enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True)
    at = {}
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b > a:
            at.setdefault(a + 1 if text[a:a + 1] == " " else a, i)
    with torch.no_grad():
        p = model(input_ids=torch.tensor([enc["input_ids"]])).logits[0].float().softmax(-1)[:, 1]
    return {(s, e): round(float(p[at[s]]), 5) for s, e in spans if s in at}


def rw_props(prop, probs):
    """prop with each real-word item's detector probability ("rw"; probs {"s,e": p}, missing = 0)."""
    return {**prop, "real": [{**it, "rw": probs.get(f"{it['s']},{it['e']}", 0.0)} if it["cls"] == "real" else it for it in prop["real"]]}


def head_cache(name):
    return Path(f"runs/everyday-mlm.{name}.head.json")


def head_backend():
    return f"{HEAD_DIR} {sha(HEAD_DIR / 'model.safetensors')} torch fp32, per sentence, max_length 128"


def head_set(name, budget=580):
    """The head pass over a set, cached and resumable (one forward per sentence; sentences cut 500 texts at a time)."""
    from .everyday_diagnose import sentences
    path, head = head_cache(name), header(name, head_backend())
    done = load(path, head)
    todo = list(dict.fromkeys(p for p in pairs(name) if key(*p) not in done))
    t0, n = time.time(), 0
    for i in range(0, len(todo), 500):
        chunk = todo[i:i + 500]
        for (src, std), parts in zip(chunk, sentences([std for _, std in chunk])):
            done[key(src, std)] = head_gaps(std, free_spans(src, std)[1], parts)
            n += 1
        save(path, head, done)
        if time.time() - t0 > float(budget):
            break
    print(f"{name}: {n} texts in {time.time() - t0:.0f} s; {len(done)} cached, {len(todo) - n} left")


@lru_cache(maxsize=8)
def head_of(name):
    return load(head_cache(name), header(name, head_backend()))


def gaps_cache(name):
    return Path(f"runs/everyday-mlm.{name}.gaps.json")


def gaps_backend():
    return f"{mlm_backend()}, prior {sha(PRIOR)}"


def gaps_set(name, budget=600):
    """The gap pass over a set, cached and resumable: stops after `budget` seconds (run again to continue)."""
    path, head = gaps_cache(name), header(name, gaps_backend())
    done, prev = load(path, head), old(path)
    t0, n = time.time(), 0
    for src, std in pairs(name):
        k = key(src, std)
        if k in done:
            continue
        gaps = free_spans(src, std)[1]
        have = {g["pos"]: g for g in prev.get(std, [])}  # a slot's result depends on the text alone: pre-fix ones are exact
        done[k] = sorted(propose_gaps(std, [g for g in gaps if g[1][0] not in have]) + [have[r[0]] for _, r in gaps if r[0] in have],
                         key=lambda g: g["pos"])
        n += 1
        if time.time() - t0 > float(budget):
            break
    save(path, head, done)
    left = sum(key(*p) not in done for p in pairs(name))
    print(f"{name}: {n} texts in {time.time() - t0:.0f} s; {len(done)} cached, {left} left")


@lru_cache(maxsize=8)
def gaps_of(name):
    return load(gaps_cache(name), header(name, gaps_backend()))


ONNX = Path("data/onnx/mlm")
SESSION = {}  # {"sess": onnxruntime session}: run() asks it instead of torch


def export():
    """distilroberta-base as one ONNX graph, (ids, mask, rows, cols) -> log-probabilities at the masks, fp32 and int8 (dynamic,
    per-channel, as nitpicky_model.onnx_export does). Exported in its own process (the export disturbs the torch model)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tok, model, torch = mlm()

    class AtMasks(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, att, rows, cols):
            pos = att.cumsum(1) * att + self.m.config.pad_token_id  # RoBERTa's positions, given so the trace keeps them dynamic
            hidden = self.m.roberta(input_ids=ids, attention_mask=att, position_ids=pos, token_type_ids=ids * 0).last_hidden_state
            return self.m.lm_head(hidden[rows, cols]).log_softmax(-1)

    ONNX.mkdir(parents=True, exist_ok=True)
    # The vocabulary head shares the word embeddings; quantized per channel, the shared weight broke the embedding's shape, so the
    # head gets its own copy (int8 +~38 MB).
    model.lm_head.decoder.weight = torch.nn.Parameter(model.roberta.embeddings.word_embeddings.weight.detach().clone())
    batch = tok(["We don't <mask> our model.", "A <mask> one."], padding=True, return_tensors="pt")  # padded, so the mask path is traced
    ids, att = batch["input_ids"], batch["attention_mask"]
    rows, cols = (ids == tok.mask_token_id).nonzero(as_tuple=True)
    torch.onnx.export(AtMasks(model), (ids, att, rows, cols), str(ONNX / "model.onnx"),
                      input_names=["input_ids", "attention_mask", "rows", "cols"], output_names=["logprobs"],
                      dynamic_axes={"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}, "rows": {0: "m"}, "cols": {0: "m"},
                                    "logprobs": {0: "m"}}, opset_version=17, dynamo=False)
    quantize_dynamic(ONNX / "model.onnx", ONNX / "model.int8.onnx", weight_type=QuantType.QInt8, per_channel=True)
    for f in ("model.onnx", "model.int8.onnx"):
        print(f, f"{(ONNX / f).stat().st_size / 1e6:.0f} MB")


def onnx_run(seqs, batch=64):
    import numpy as np
    tok, sess = mlm()[0], SESSION["sess"]
    order, got = sorted(range(len(seqs)), key=lambda i: len(seqs[i])), {}
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        n = max(len(seqs[i]) for i in idx)
        ids = np.full((len(idx), n), tok.pad_token_id, dtype=np.int64)
        att = np.zeros((len(idx), n), dtype=np.int64)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])], att[r, :len(seqs[i])] = seqs[i], 1
        rows, cols = np.nonzero(ids == tok.mask_token_id)
        lp = sess.run(None, {"input_ids": ids, "attention_mask": att, "rows": rows.astype(np.int64), "cols": cols.astype(np.int64)})[0]
        for r, i in enumerate(idx):
            got[i] = lp[rows == r]
    return [got[i] for i in range(len(seqs))]


def speed(n=150, which="torch"):
    """ms per sentence on this CPU over the first n dev sentences' full pass (torch fp32, or the ONNX fp32 / int8 graph through
    onnxruntime, one thread pool per backend); for int8, also how many sentences' decisions match torch's at the default knobs."""
    from .everyday_diagnose import sentences
    n = int(n)
    sents = [s for parts in sentences([r["text"] for r in rows()[:n]]) for _, s in parts][:n]
    if which != "torch":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 16
        SESSION["sess"] = ort.InferenceSession(str(ONNX / f"model{'' if which == 'fp32' else '.' + which}.onnx"), opts,
                                               providers=["CPUExecutionProvider"])
        globals()["run"] = onnx_run
    mlm()
    propose("Warm up the model.", *free_spans("Warm up the model.", "Warm up the model."))
    for label in ("cold (candidate search included)", "warm (searches cached: the model's share)"):
        t0, outs = time.time(), []
        for s in sents:
            outs.append(apply_decisions(s, propose(s, *free_spans(s, s)), CHOSEN))
        ms = (time.time() - t0) / len(sents) * 1000
        print(f"{which} {label}: {ms:.0f} ms a sentence over {len(sents)} sentences ({sum(len(s.split()) for s in sents) / len(sents):.1f} words)")
    Path(f"runs/everyday-mlm.speed-{which}.json").write_text(json.dumps({"ms": ms, "outs": outs}), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"propose": propose_set, "tune": tune, "score": score_setting, "speed": speed, "export": export, "test": score_test, "prior": build_prior, "gaps": gaps_set, "head": head_set}[cmd](*sys.argv[2:])
