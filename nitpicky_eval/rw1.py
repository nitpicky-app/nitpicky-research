"""Three checks a rewrite must pass beyond the ones in rewrite.py, used both to score rewriters and to filter the teacher's
training data.

- meaning: does the rewrite still say what the original says? An entailment model (DeBERTa-v3-base MNLI/FEVER/ANLI, MIT) scores both
  directions and we keep the smaller: original -> rewrite catches added or changed facts ("evening" to "morning"), rewrite -> original
  catches dropped ones.
- style: does it still sound like the writer? Cosine between StyleDistance embeddings (MIT), a model trained to match style while
  ignoring content.
- grammar_added: did it add errors? Our browser grammar model's edit count on the rewrite minus on the original, sentence by sentence.

uv run --no-sync python -m nitpicky_eval.rw1 MODEL [MODEL ...]   (score saved rewrite runs; writes runs/MODEL.rw1.json)
"""
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

NLI = "data/models/rw1/DeBERTa-v3-base-mnli-fever-anli"
STYLE = "data/models/rw1/styledistance"
TAGGER = "data/job-gector/out/debertabase-g8-best"  # the browser model, at its default settings
# Set from reading the baselines' rewrites (Smaug, Qwen3-1.7B), before any student is scored. Meaning: the cases read
# under 0.5 were real changes (yesterday -> today, an invented fact, "painfully poisoned" -> "scratched") or small real losses
# ("government inquiry" -> "investigation"); 0.3-0.7 drops only 2-6% more either way. Style: under 0.8 was mostly a real voice
# shift (dialect erased, plain -> formal, news -> slang); 0.8-0.9 was too noisy to call.
MEANING_MIN = 0.5
STYLE_MIN = 0.8
TEMPLATE_TAG = re.compile(r"<\s*/?\s*(?:end|start)[_-]of[_-](?:turn|text)|<\|im_(?:start|end)\|>|<eos>", re.I)


@lru_cache(None)
def _nli():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(12)
    return AutoTokenizer.from_pretrained(NLI), AutoModelForSequenceClassification.from_pretrained(NLI).eval()


@lru_cache(None)
def _style():
    from transformers import AutoModel, AutoTokenizer
    return AutoTokenizer.from_pretrained(STYLE), AutoModel.from_pretrained(STYLE).eval()


@lru_cache(None)
def _tagger():
    from nitpicky_model.tagger import Tagger
    return Tagger(TAGGER, "data/gector/verb-form-vocab.txt")


def _entail(premises, hypotheses, batch=16):
    import torch
    tok, model = _nli()
    out = []
    with torch.inference_mode():
        for k in range(0, len(premises), batch):
            enc = tok(premises[k:k + batch], hypotheses[k:k + batch], truncation=True, max_length=512, padding=True, return_tensors="pt")
            out += model(**enc).logits.softmax(-1)[:, 0].tolist()  # label 0 = entailment
    return out


def meaning(srcs, outs):
    """The weakest sentence, both ways: every sentence of the rewrite must follow from the whole original (nothing added or changed)
    and every sentence of the original from the whole rewrite (nothing dropped). Whole-passage pairs were too blunt: "late last year"
    to "earlier this year" scored 0.63 as a passage and 0.09 as a sentence (RW1)."""
    premises, hyps, owner = [], [], []
    for k, (s, o) in enumerate(zip(srcs, outs)):
        for premise, text in ((s, o), (o, s)):
            for h in sentences(text) or [text]:
                premises.append(premise), hyps.append(h), owner.append(k)
    worst = [1.0] * len(srcs)
    for k, p in zip(owner, _entail(premises, hyps)):
        worst[k] = min(worst[k], p)
    return worst


def style(srcs, outs, batch=32):
    """Cosine similarity of the two texts' style embeddings (mean-pooled, as the model's pooling config says)."""
    import torch
    tok, model = _style()

    def embed(texts):
        vecs = []
        with torch.inference_mode():
            for k in range(0, len(texts), batch):
                enc = tok(texts[k:k + batch], truncation=True, max_length=512, padding=True, return_tensors="pt")
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append((h * m).sum(1) / m.sum(1))
        return torch.cat(vecs)
    return torch.nn.functional.cosine_similarity(embed(srcs), embed(outs)).tolist()


def sentences(text):
    return [s.text.strip() for s in _tagger().nlp(text).sents if s.text.strip()]


def grammar_added(srcs, outs):
    """Grammar-model edits on each rewrite minus on its original. Above 0: the rewrite has more errors than the writer's text."""
    tagger = _tagger()
    split = [sentences(t) for t in list(srcs) + list(outs)]
    flat = [s for ss in split for s in ss]
    counts = iter(len(e) for e in tagger.correct(flat))
    per_text = [sum(next(counts) for _ in ss) for ss in split]
    n = len(srcs)
    return [o - s for s, o in zip(per_text[:n], per_text[n:])]


def checks(srcs, outs):
    return [{"meaning": m, "style": s, "grammar_added": g}
            for m, s, g in zip(meaning(srcs, outs), style(srcs, outs), grammar_added(srcs, outs))]


def usable(src, out, check):
    """rewrite.py's checks plus these: the gate for the headline number and for the teacher's training pairs."""
    from .rewrite import passes
    return (passes(src, out) and not TEMPLATE_TAG.search(out) and check["meaning"] >= MEANING_MIN and check["style"] >= STYLE_MIN
            and check["grammar_added"] <= 0)


def rescore(names):
    """RW6.1: usable again under today's rewrite.passes, from each run's saved checks (runs/NAME.rw1.json): no models are rerun."""
    from .rewrite import DEV_SET, TEST_SET
    for name in names:
        rows = [json.loads(l) for l in (DEV_SET if name.endswith(".dev") else TEST_SET).read_text(encoding="utf-8").splitlines()]
        srcs = [r["text"] for r in rows if r.get("split", "dev") == "dev"]
        final, progress = Path(f"runs/{name}.rewrite.final.jsonl"), Path(f"runs/{name}.rewrite.progress.jsonl")
        done = {r["i"]: r["out"] for r in map(json.loads, (final if final.exists() else progress).read_text(encoding="utf-8").splitlines())}
        saved = json.loads(Path(f"runs/{name}.rw1.json").read_text(encoding="utf-8"))
        before = sum(c["usable"] for c in saved) / len(saved)
        after = sum(usable(srcs[c["i"]], done[c["i"]], c) for c in saved) / len(saved)
        print(f"{name}: usable {before:.1%} (RW1) -> {after:.1%} (RW1b, stricter)", flush=True)


def main(argv=None):
    from .rewrite import DEV_SET, TEST_SET, passes
    argv = argv or sys.argv[1:]
    if argv[:1] == ["rescore"]:
        return rescore(argv[1:])
    for name in argv:
        # NAME.dev: a run on the RW2 dev passages (rewrite.py --passages dev); a .final file has the retries merged in
        rows = [json.loads(l) for l in (DEV_SET if name.endswith(".dev") else TEST_SET).read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if r.get("split", "dev") == "dev"]
        srcs = [r["text"] for r in rows]
        final, progress = Path(f"runs/{name}.rewrite.final.jsonl"), Path(f"runs/{name}.rewrite.progress.jsonl")
        done = {r["i"]: r["out"] for r in map(json.loads, (final if final.exists() else progress).read_text(encoding="utf-8").splitlines())}
        outs = [done[i] for i in range(len(rows))]
        found = checks(srcs, outs)
        for k, (src, c, out) in enumerate(zip(srcs, found, outs)):
            c.update(i=k, old_usable=passes(src, out), usable=usable(src, out, c))
        Path(f"runs/{name}.rw1.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
        share = lambda test: f"{sum(map(test, found)) / len(found):.1%}"
        print(f"{name}: USABLE {share(lambda c: c['usable'])} (old {share(lambda c: c['old_usable'])}); fails meaning "
              f"{share(lambda c: c['meaning'] < MEANING_MIN)}, style {share(lambda c: c['style'] < STYLE_MIN)}, "
              f"adds grammar errors {share(lambda c: c['grammar_added'] > 0)}", flush=True)


if __name__ == "__main__":
    main()
