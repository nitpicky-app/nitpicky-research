"""Which document each benchmark sentence comes from, so a corrector can be given the sentences around it.

- BEA-2019 dev: ABCN dev M2 = the A, B, C, N dev JSON essays of W&I+LOCNESS, in order (350 essays).
- CoNLL-2014: the official M2 = the 50 essays of official-2014.0.sgml, in order.
owner_of() -> one document index per sentence, or None where neither the sentence's start nor its end can be found.
"""
import json
import re
from pathlib import Path

from .grammar import read_m2

ROOT = "data/wi_locness/wi+locness"
CONLL_SGML = Path("data/conll14/conll14st-test-data/noalt/official-2014.0.sgml")


def essays():
    return [json.loads(line)["text"] for f in "ABCN" for line in open(f"{ROOT}/json/{f}.dev.json", encoding="utf-8")]


def conll_docs():
    return [re.sub(r"<[^>]+>", " ", d) for d in CONLL_SGML.read_text(encoding="utf-8").split("<DOC ")[1:]]


def owner_of(srcs, texts):
    """srcs: tokenized sentences in document order; texts: the documents. Matches on the sentence's first (else last) 25 characters,
    spaces ignored, searching forward from the last match and at most five documents ahead."""
    flat = [re.sub(r"\s+", "", t) for t in texts]
    e, pos, out = 0, 0, []
    for s in srcs:
        n = re.sub(r"\s+", "", s)
        hit = None
        for piece in (n[:25], n[-25:]):
            for cand in range(e, min(e + 6, len(flat))):
                i = flat[cand].find(piece, pos if cand == e else 0)
                if i >= 0:
                    hit = (cand, i + len(piece))
                    break
            if hit:
                break
        if hit:
            e, pos = hit
        out.append(hit[0] if hit else None)
    return out


def essay_of():
    return owner_of(read_m2(f"{ROOT}/m2/ABCN.dev.gold.bea19.m2")[0], essays())


def conll_doc_of():
    from .baselines import BENCHMARKS
    return owner_of(read_m2(BENCHMARKS["conll14"])[0], conll_docs())


def filled(owner):
    """None (unmatched) takes the document of the sentence before it."""
    out, last = [], 0
    for o in owner:
        last = last if o is None else o
        out.append(last)
    return out


if __name__ == "__main__":
    for name, owner in (("bea19-dev", essay_of()), ("conll14", conll_doc_of())):
        print(f"{name}: {sum(o is None for o in owner)} unmatched of {len(owner)}; documents {len({o for o in owner if o is not None})}")
        assert all(a is None or b is None or a <= b for a, b in zip(owner, owner[1:])), "document order must never go back"
