"""Nitpicky's grammar checker on your own computer, from the command line. One sentence per line in, one out.

  --version performance  the vote ("12B Max"): Nitpicky grammar 12B (GGUF, llama.cpp), Nitpicky's G22 tagger and gotutiyan's T5-large
                         on cLang-8; an edit is kept when two of the three make it, plus the 12B's own edits of 8 error types whose
                         dropped edits were right at least half the time on BEA-2019 dev. 79.7 on BEA-2019 test. About 12 GB of memory.
  --version voice        the 12B alone through Nitpicky's two filters (voice and hyphen joins): changes less of a writer's style.
                         77.8 on BEA-2019 test. About 9 GB of memory.

uv run --no-sync python -m nitpicky_model.max --version performance < in.txt > out.txt
The models: --gguf (Nitpicky grammar 12B, Q4_K_M), --g22 (Nitpicky gector-large), --t5 (gotutiyan/gec-t5-large-clang8). Non-commercial.
"""
import argparse
import sys

from nitpicky_eval import g15b
from nitpicky_eval.ensemble import vote
from nitpicky_eval.vote_plus import TYPES
from nitpicky_model.edits import apply_edits, suggestions, without_hyphen_joins

GGUF = "data/models/nitpicky-grammar-12b.Q4_K_M.gguf"
G22 = "data/job-gector/out/debertalarge-g22-best"
T5 = "data/hf/gec-t5-large-clang8"


def combine(text, llm, g22, t5):
    """The performance version from the three members' corrections of one sentence (as L2c was scored)."""
    from nitpicky_data.teachers import tokenized
    voted = " ".join(vote(text, [llm, g22, t5], 2).split())
    return g15b.with_types([tokenized(text)], [text], [voted], [llm], TYPES)[0]


def voice(text, llm):
    """The voice version: the 12B's correction through the voice filter, then the hyphen-join filter."""
    return without_hyphen_joins(text, apply_edits(text, suggestions(text, llm)))


def correct(texts, version, gguf=GGUF, g22=G22, t5=T5):
    from nitpicky_eval.baselines import MODELS, gguf_outputs, t5_outputs, tagger_outputs
    pending = list(enumerate(texts))
    collect = lambda stream: {i: out for i, out, _ in stream}
    llm = collect(gguf_outputs({"kind": "gguf", "path": gguf, "format": "rewrite"}, pending))
    llm = {i: " ".join(o.strip().split("\n")[0].split()) or texts[i] for i, o in llm.items()}  # the rewrite format's answer line
    if version == "voice":
        return [voice(t, llm[i]) for i, t in pending]
    tagged = collect(tagger_outputs({**MODELS["gector-ft-debertalarge-g22-e1"], "path": g22}, pending))
    seq = collect(t5_outputs({**MODELS["gec-t5-large-clang8"], "repo": t5}, pending))
    return [combine(t, llm[i], tagged[i], seq[i]) for i, t in pending]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", choices=("performance", "voice"), default="performance")
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--g22", default=G22)
    ap.add_argument("--t5", default=T5)
    args = ap.parse_args(argv)
    texts = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    for out in correct(texts, args.version, args.gguf, args.g22, args.t5):
        print(out, flush=True)


if __name__ == "__main__":
    main()
