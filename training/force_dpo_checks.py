"""The automatic rewrite checks for the force-rewrite DPO kernel, on their own so the GPU machine needs no other package: nitpicky_eval.rewrite.passes
(barely changed, numbers / names / quotes / length, negation, AI words, AI phrasing, hedges, added ; and :) plus nitpicky_eval.rw1's meaning
(entailment both ways, per sentence) and style (StyleDistance cosine) with RW1b's thresholds. The grammar-added check of rw1 needs the
browser tagger and spaCy and is left out of the kernel; it is left out for both models, so comparisons stay like with like.

training/test_force_dpo.py holds `passes` to nitpicky_eval.rewrite.passes on saved rewrites.
"""
import re
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from gates import negation_changed, problems

HERE = Path(__file__).parent
TELLS_DIR = HERE if (HERE / "ai_tells.txt").exists() else HERE.parent / "shared"
NEARLY_UNCHANGED = 0.1  # under this share of words changed, it didn't really rewrite
MEANING_MIN, STYLE_MIN = 0.5, 0.8  # RW1b
TEMPLATE_TAG = re.compile(r"<\s*/?\s*(?:end|start)[_-]of[_-](?:turn|text)|<\|im_(?:start|end)\|>|<eos>", re.I)
AI_PATTERNS = re.compile(
    r"\bnot (?:just|only|merely)\b[^.?!]*\bbut\b|\bplays? an? (?:key|vital|important|significant|central) role\b|\b(?:serves?|stands?) as an?\b"
    r"|\ba (?:rich|deep|profound) (?:array|sense|understanding)\b|\bin today's\b|\bever-(?:changing|evolving)\b|\blandscape of\b"
    r"|\bnavigat(?:e|es|ing) the\b|\bsheds? light\b|\bpaves? the way\b|\bat its core\b|^(?:overall|ultimately),"
    r"|, (?:highlighting|emphasizing|reflecting|ensuring|signaling|demonstrating)\b|—", re.I | re.M)
_lines = lambda name: [l.strip() for l in (TELLS_DIR / name).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
_TELLS = sorted({w.lower() for w in _lines("ai_tells.txt")}, key=len, reverse=True)
_TELL_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, _TELLS)) + r")\b", re.I)
HEDGES = ["perhaps", "somewhat", "arguably", "it could be argued", "to some extent", "seemingly", "presumably"]
_STYLE_RE = re.compile(r"(?<![\w'-])(?:" + "|".join(re.escape(w).replace(r"\ ", r"[\s-]+") for w in sorted(set(_lines("ai_tells_rewrite.txt") + HEDGES), key=len, reverse=True))
                       + r")(?![\w'-])", re.I)
_ADDED_PUNCT = re.compile(r";|(?<!\d):(?!\d)")


def changed(src, out):
    """The share of the source's words the rewrite changes (word-level Levenshtein)."""
    return Levenshtein.distance(src.split(), out.split()) / max(len(src.split()), 1)


def added_tells(src, out):
    count = lambda t: Counter(m.lower() for m in _TELL_RE.findall(t))
    return list((count(out) - count(src)).elements())


def added_style_tells(src, out):
    count = lambda t: Counter(m.lower() for m in _STYLE_RE.findall(t)) + Counter(_ADDED_PUNCT.findall(t))
    return sorted((count(out) - count(src)).elements())


def passes(src, out):
    return (changed(src, out) >= NEARLY_UNCHANGED and not problems(src, out) and not negation_changed(src, out) and not added_tells(src, out)
            and len(AI_PATTERNS.findall(out)) <= len(AI_PATTERNS.findall(src)) and not added_style_tells(src, out))


def hard_fail(src, out):
    """Everything `passes` checks except 'barely changed' (so a candidate can be judged on its own merits whatever its change)."""
    return bool(problems(src, out) or negation_changed(src, out) or added_tells(src, out)
                or len(AI_PATTERNS.findall(out)) > len(AI_PATTERNS.findall(src)) or added_style_tells(src, out) or TEMPLATE_TAG.search(out))


def sentences(text):
    # rw1 splits with spaCy's parser; the kernel splits on sentence stops (the same on ordinary prose, close on the rest)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[\"'A-Z0-9])", text.strip()) if s.strip()]


class Meaning:
    """rw1.meaning and rw1.style on one device. `nli` and `style` are model folders."""

    def __init__(self, nli, style, device="cpu", batch=32):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device, self.batch = torch, device, batch
        self.nli_tok, self.nli = AutoTokenizer.from_pretrained(nli), AutoModelForSequenceClassification.from_pretrained(nli).eval().to(device)
        self.sty_tok, self.sty = AutoTokenizer.from_pretrained(style), AutoModel.from_pretrained(style).eval().to(device)

    def _entail(self, premises, hyps):
        out = []
        with self.torch.inference_mode():
            for k in range(0, len(premises), self.batch):
                enc = self.nli_tok(premises[k:k + self.batch], hyps[k:k + self.batch], truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.device)
                out += self.nli(**enc).logits.float().softmax(-1)[:, 0].tolist()  # label 0 = entailment
        return out

    def meaning(self, srcs, outs):
        """The weakest sentence, both ways (rw1.meaning)."""
        premises, hyps, owner = [], [], []
        for k, (s, o) in enumerate(zip(srcs, outs)):
            for premise, text in ((s, o), (o, s)):
                for h in sentences(text) or [text]:
                    premises.append(premise), hyps.append(h), owner.append(k)
        worst = [1.0] * len(srcs)
        for k, p in zip(owner, self._entail(premises, hyps)):
            worst[k] = min(worst[k], p)
        return worst

    def style(self, srcs, outs):
        def embed(texts):
            vecs = []
            with self.torch.inference_mode():
                for k in range(0, len(texts), self.batch):
                    enc = self.sty_tok(texts[k:k + self.batch], truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.device)
                    h = self.sty(**enc).last_hidden_state.float()
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    vecs.append((h * m).sum(1) / m.sum(1))
            return self.torch.cat(vecs)
        return self.torch.nn.functional.cosine_similarity(embed(srcs), embed(outs)).tolist()

    def checks(self, pairs):
        """[{meaning, style}] for (source, output) pairs."""
        srcs, outs = [p[0] for p in pairs], [p[1] for p in pairs]
        return [{"meaning": m, "style": s} for m, s in zip(self.meaning(srcs, outs), self.style(srcs, outs))]


def usable(src, out, c):
    """rw1.usable without the grammar-added check."""
    return passes(src, out) and not TEMPLATE_TAG.search(out) and c["meaning"] >= MEANING_MIN and c["style"] >= STYLE_MIN
