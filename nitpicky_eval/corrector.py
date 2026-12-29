"""The corrector: a language model that reads the text with the wrong word in it and says what each word should be.
It takes the slip detector's place (everyday_mlm.rw_probs) and, where the right word is one piece of its vocabulary, the masked model's as well.

uv run --no-sync --extra models python -m nitpicky_eval.corrector look "I red the book yesterday ."     # each word's doubt and best candidates
uv run --no-sync --extra models python -m nitpicky_eval.corrector passes desk dev,casual-real-dev     # scores for the reference's sentence-stage texts -> runs/corrector.<head>.json
uv run --no-sync --extra models python -m nitpicky_eval.corrector tune desk dev,casual-real-dev '[{"cr_t": 3}, ...]'     # each setting's scores, the first line today's
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

from . import everyday_mlm as m

HEAD = Path("data/corrector/head")


@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    return AutoTokenizer.from_pretrained(HEAD), AutoModelForMaskedLM.from_pretrained(HEAD, dtype=torch.float32).eval(), torch


@lru_cache(maxsize=200000)
def pieces(word, lead):
    return tuple(model()[0].encode((" " if lead else "") + word, add_special_tokens=False))


def scores(text, spans):
    """{(s, e): {"own": log probability of the typed word's first piece, "cands": {word: log probability}}} for the lowercase word spans of text, from one forward pass.
    cands: everyday_mlm.candidates of one piece, with another first piece than the typed word's (the model can't tell the others apart)."""
    tok, net, torch = model()
    enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True)
    ids, at = enc["input_ids"], {}
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b > a:
            at.setdefault(a + 1 if text[a:a + 1] == " " else a, i)
    spans = [x for x in spans if x[0] in at]
    if not spans:
        return {}
    rows = [at[s] for s, _ in spans]
    with torch.no_grad():
        hidden = net.roberta(input_ids=torch.tensor([ids])).last_hidden_state[0, rows]
        lp = net.lm_head(hidden).float().log_softmax(-1)
    out = {}
    for (s, e), i, p in zip(spans, rows, lp):
        lead = tok.convert_ids_to_tokens(ids[i]).startswith("Ġ")
        cands = {c: float(p[q[0]]) for c in m.candidates(text[s:e]) if len(q := pieces(c, lead)) == 1 and q[0] != ids[i]}
        out[(s, e)] = {"own": float(p[ids[i]]), "cands": cands}
    return out


def cache():
    return Path(f"runs/corrector.{m.sha(HEAD / 'model.safetensors')}.json")


def stage(tier, sets):
    """{set: [(source, sentence-stage text)]} of the stored reference, with the tier's stack set up (the "keep" knob reads the main tagger)."""
    from . import consolidate as c
    from . import ship
    ship.configure(tier)
    c.LABELS_OUT = Path(ship.OWN["labels"])
    main = c.setup(ship.SETUP[tier])
    return {name: ship.sentence_pairs(tier, name, main) for name in sets}


def passes(tier, sets):
    from . import ship
    props, _ = ship.pass_caches()
    got = ship.read(cache())
    for name, pairs in stage(tier, sets).items():
        for s, o in dict.fromkeys(pairs):
            k = m.key(s, o)
            if k not in got:
                spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real"]
                got[k] = {f"{a},{b}": r for (a, b), r in scores(o, spans).items()}
        cache().write_text(json.dumps(got), encoding="utf-8")
        print(name, len(pairs), "texts scored", flush=True)


def tune(tier, sets, settings):
    from . import consolidate as c
    from . import ship
    from .pf import score
    props, rw = ship.pass_caches()
    got, memo = ship.read(cache()), {}
    base = {**m.DEFAULT, **m.ADOPTED, **c.KNOBS}
    for name, pairs in stage(tier, sets).items():
        ready = [(s, o, m.rw_props(props[m.key(s, o)], rw[m.key(s, o)])) for s, o in pairs]
        for extra in [{}] + settings:
            outs = []
            for s, o, p in ready:
                if extra:
                    cr = got[m.key(s, o)]
                    p = {**p, "real": [{**it, "cr": cr[x]} if (x := f"{it['s']},{it['e']}") in cr else it for it in p["real"]]}
                outs.append(m.apply_decisions(o, p, {**base, **extra}))
            print(name, json.dumps(extra), json.dumps(score(name, pairs, c.final(tier, pairs, outs), memo)), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["passes"]:
        passes(sys.argv[2], sys.argv[3].split(","))
    if sys.argv[1:2] == ["tune"]:
        tune(sys.argv[2], sys.argv[3].split(","), json.loads(sys.argv[4]))
    if sys.argv[1:2] == ["look"]:
        t = sys.argv[2]
        for (s, e), r in scores(t, [x.span() for x in m.LOWER.finditer(t)]).items():
            best = sorted(r["cands"].items(), key=lambda x: -x[1])[:3]
            print(f"{t[s:e]:15} own {r['own']:7.2f}  " + "  ".join(f"{c} {v - r['own']:+.1f}" for c, v in best))
