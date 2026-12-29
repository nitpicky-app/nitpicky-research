"""Voice metrics: how much of the writer's text an edit changes, and in what direction."""
import re
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

_words = (Path(__file__).parents[1] / "shared" / "ai_tells.txt").read_text(encoding="utf-8").split("\n")
_tells = sorted({w.strip().lower() for w in _words if w.strip() and not w.startswith("#")},
                key=len, reverse=True)
_TELL_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, _tells)) + r")\b", re.I)


def added_tells(src, hyp):
    """AI-tell words and phrases that hyp has more of than src."""
    count = lambda text: Counter(m.lower() for m in _TELL_RE.findall(text))
    return list((count(hyp) - count(src)).elements())


def only_added_commas(src, hyp):
    """True if hyp only adds commas to src, none of them right after a sentence-opening "But", "So" or "And" ("But, I think" is
    non-standard). Standard commas (after "Again" or "However", before "so" or "but" joining two clauses) are fixes, not over-editing."""
    s, h = " ".join(src), " ".join(hyp)
    if h == s or h.count(",") <= s.count(","):
        return False
    # Commas compared as characters, so raw text ("distance," against "distance") works as well as tokenized ("distance ,").
    strip = lambda t: " ".join(t.replace(",", " ").split())
    if strip(s) != strip(h):
        return False
    opener = re.compile(r"(?i)(but|so|and) ?,")
    return not (opener.match(h) and not opener.match(s))


def voice_metrics(srcs, hyps, clean):
    """All inputs are aligned per sentence; srcs and hyps are space-tokenized."""
    src_toks = [s.split() for s in srcs]
    hyp_toks = [h.split() for h in hyps]
    dists = [Levenshtein.distance(s, h) for s, h in zip(src_toks, hyp_toks)]
    tells = [added_tells(s, h) for s, h in zip(srcs, hyps)]
    n = len(srcs)
    clean_dists = [d for d, c in zip(dists, clean) if c]
    # The same counts with added standard commas not counted as changes.
    beyond = [d > 0 and not only_added_commas(s, h) for d, s, h in zip(dists, src_toks, hyp_toks)]
    clean_beyond = [b for b, c in zip(beyond, clean) if c]
    return {
        "sentences_changed_beyond_commas": sum(beyond) / n,
        "clean_sentences_touched_beyond_commas": sum(clean_beyond) / max(len(clean_beyond), 1),
        "sentences_changed": sum(d > 0 for d in dists) / n,
        "words_changed": sum(dists) / max(sum(map(len, src_toks)), 1),
        "mean_sentence_words_changed": sum(d / max(len(s), 1) for d, s in zip(dists, src_toks)) / n,
        "clean_sentences": len(clean_dists),
        "clean_sentences_touched": sum(d > 0 for d in clean_dists) / max(len(clean_dists), 1),
        "sentences_adding_ai_tells": sum(bool(t) for t in tells) / n,
        "ai_tells_added": dict(Counter(t for ts in tells for t in ts).most_common()),
    }
