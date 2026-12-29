"""The filters and tags shared by the rewriter v2 training data (nitpicky_data/rv_data.py), also copied to the
GPU (training/remote_rv.py), so nothing heavy is imported at the top.

- aligned meaning (RV8): SummaC-style, both directions. Each sentence of one side is scored by its best entailment over the other
  side's premises (the whole passage and each of its sentences, so merges and splits are not punished), and the weakest sentence
  decides; the smaller direction is the score. The whole-passage premise keeps it no looser than RW1's check for the same threshold.
- register drift (RV8, PROVISIONAL proxy until RV3's check is validated): pronoun-person shift, contractions added (or all removed),
  informal markers added.
- change bucket: word-level edit share (the same measure as rewrite.passes' "nearly unchanged"), low / mid / high.
"""
import re

LOW, HIGH = 0.25, 0.5  # change-share edges: low < 0.25 <= mid < 0.5 <= high
FIRST = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|ours|ourselves)\b")  # case-sensitive "I"; the rest any case below
SECOND = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I)
CONTRACTION = re.compile(r"\b\w+(?:n't|'re|'ve|'ll|'d|'m)\b|\b(?:it|that|there|here|what|who|he|she|where|how|let)'s\b", re.I)
HARD_INFORMAL = re.compile(r"\b(?:kinda|sorta|gonna|wanna|gotta|yeah|yep|nope|okay|ok|awesome|cool|folks|guys?|stuff|super|totally"
                           r"|basically|a bunch of|lots of|tons of|kids?|huge|crazy|figure out|figured out|anyways?)\b", re.I)
SOFT_INFORMAL = re.compile(r"\b(?:really|actually|just|pretty|a lot|so much|anyway|kind of|sort of)\b", re.I)


def change_share(src, out):
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(src.split(), out.split()) / max(len(src.split()), 1)


def bucket(change):
    return "low" if change < LOW else "mid" if change < HIGH else "high"


def _first(text):
    return len(FIRST.findall(re.sub(r"\b(?:Me|My|We|Us|Our|Ours|Mine)\b", lambda m: m[0].lower(), text)))


def register_drift(src, out):
    """The kinds of register drift from src to out ([] = none). A proxy: it reads surface signals only."""
    found = []
    for count in (_first, lambda t: len(SECOND.findall(t))):
        if (count(src) == 0) != (count(out) == 0):
            found.append("person")
            break
    c_src, c_out = len(CONTRACTION.findall(src)), len(CONTRACTION.findall(out))
    if c_out - c_src >= 2 or (c_src == 0 and c_out >= 1):
        found.append("contractions")
    if c_src >= 2 and c_out == 0:
        found.append("stiffer")
    hard = len(HARD_INFORMAL.findall(out)) - len(HARD_INFORMAL.findall(src))
    soft = len(SOFT_INFORMAL.findall(out)) - len(SOFT_INFORMAL.findall(src))
    if hard >= 1 or soft >= 2:
        found.append("informal")
    return found


def aligned_pairs(src, out, split):
    """(premise, hypothesis, direction, hypothesis index) for every NLI call the aligned score needs. split: text -> sentences."""
    pairs = []
    for direction, premise_side, hyp_side in (("fwd", src, out), ("bwd", out, src)):
        sents = split(premise_side)
        premises = [premise_side] + (list(sents) if len(sents) > 1 else [])
        for h, hyp in enumerate(split(hyp_side) or [hyp_side]):
            pairs += [(p, hyp, direction, h) for p in premises]
    return pairs


def aligned_score(pairs, probs):
    """min over directions of (min over hypotheses of (max over premises of P(entailment)))."""
    best = {}
    for (_, _, direction, h), p in zip(pairs, probs):
        best[direction, h] = max(best.get((direction, h), 0.0), p)
    return min(best.values()) if best else 0.0


SENTENCE_BREAK = re.compile(r'(?<=[.?!"])\s+(?=["A-Z])')  # rewrite_set's, for context only


def context_of(units, k, cap=60):
    """L7's context format for the passage units[k] of a document: the sentence before it and the one after, "prev [*] next".
    '' when the document has nothing else. Over `cap` words, the following sentence goes first."""
    prev = SENTENCE_BREAK.split(units[k - 1])[-1].strip() if k > 0 else ""
    nxt = SENTENCE_BREAK.split(units[k + 1])[0].strip() if k + 1 < len(units) else ""
    if len(prev.split()) + len(nxt.split()) > cap:
        nxt = ""
    if len(prev.split()) > cap:
        prev = ""
    return " ".join(x for x in (prev, "[*]", nxt) if x) if prev or nxt else ""


PREAMBLE = re.compile(r"^(?:here(?:'s| is| are)|sure|okay|of course|rewritten(?: text)?|revised(?: text)?)\b[^\n]*:\s*\n+", re.I)


def clean_output(text):
    """A degrader's answer as plain text: a leading "Here is the rewritten text:" line dropped, whitespace collapsed, and quotes that
    wrap the whole answer removed when the source did not start with one."""
    text = PREAMBLE.sub("", text.strip()).strip()
    if len(text) > 2 and text[0] == text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return " ".join(text.split())


def tidy_context(context, min_words=4):
    """Drop a context side shorter than min_words (chapter numbers, headings like "III"); '' when nothing is left."""
    if "[*]" not in context:
        return context
    prev, nxt = (x.strip() for x in context.split("[*]", 1))
    prev, nxt = (x if len(x.split()) >= min_words else "" for x in (prev, nxt))
    return " ".join(x for x in (prev, "[*]", nxt) if x) if prev or nxt else ""
