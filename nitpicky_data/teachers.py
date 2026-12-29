"""The teachers' corrections of raw pool sentences.

UL2-20B, LLaMA-2-13B-FT and GECToR-2024 read and write tokens. onto_raw() applies a token answer's differences to the raw sentence,
so text no edit touched keeps its own characters: joining tokens back can change spacing, and three teachers making the same
spacing change would pass the vote as a "fix" (BEA's sentences come tokenized, so the free BEA dev check couldn't see this).

uv run --no-sync python -m nitpicky_data.teachers gector-2024 10000     (or gector-ft-debertalarge-g22-e1)
"""
import json
import random
import sys
from difflib import SequenceMatcher
from pathlib import Path

from nitpicky_eval.baselines import detok
from nitpicky_eval.grammar import annotator

from .open_set import key, test_sentences

LLM = Path("data/job-llm")
OUT = LLM / "teachers"


def _tokens(text):
    return [t for t in annotator().nlp.tokenizer(text) if not t.is_space]


def tokenized(text):
    """The sentence as the token teachers read it: spaCy tokens joined by single spaces (as gector_stage.tokens)."""
    return " ".join(t.text for t in _tokens(text))


def onto_raw(raw, src_tokens, out_tokens):
    """The token answer's differences from src_tokens, applied to raw at the changed tokens' character offsets."""
    toks = _tokens(raw)
    a, b = [t.text for t in toks], out_tokens.split()
    assert a == src_tokens.split(), (raw, src_tokens)
    start = lambda k: toks[k].idx if k < len(toks) else len(raw)
    end = lambda k: toks[k].idx + len(toks[k].text) if k >= 0 else 0
    out, cursor = [], 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(raw[cursor:end(i2 - 1)])
            cursor = end(i2 - 1)
            continue
        # Spacing at the edit comes from detok over the neighbouring tokens, which stay as written.
        prev, nxt = (a[i1 - 1] if i1 > 0 else ""), (a[i2] if i2 < len(a) else "")
        joined = detok(" ".join(x for x in [prev, *b[j1:j2], nxt] if x))
        if joined.startswith(prev) and joined.endswith(nxt):
            middle = joined[len(prev):len(joined) - len(nxt)]
        else:  # detok merged a neighbour (rare): plain spaces around the new tokens
            middle = (" " + detok(" ".join(b[j1:j2])) + " ") if j2 > j1 else " "
            middle = middle.lstrip() if not prev else middle
            middle = middle.rstrip() if not nxt else middle
        out.append(raw[cursor:end(i1 - 1)] if i1 > 0 else "")
        out.append(middle)
        cursor = start(i2)
    out.append(raw[cursor:])
    return "".join(out)


def pool_inputs(n, seed=51):
    """The bake-off's 10,000 vote sentences first (arm A relabels exactly those), then more from the 350,000-sentence pool."""
    pool = [json.loads(l) for l in (LLM / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    index = {}
    for r in pool:
        index.setdefault(r["input"], r)
    bake = [json.loads(l) for l in (LLM / "bakeoff.train.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [{"i": index[r["input"]]["i"], "source": index[r["input"]]["source"], "text": r["input"]} for r in bake if r["source"] == "vote"]
    if n > len(rows):
        held_back, taken = test_sentences(), {r["text"] for r in rows}
        rest = [r for r in pool if r["input"] not in taken and key(r["input"]) not in held_back]
        random.Random(seed).shuffle(rest)
        rows += [{"i": r["i"], "source": r["source"], "text": r["input"]} for r in rest[:n - len(rows)]]
    return rows[:n]


def run_local(model, rows, out_path):
    """GECToR-2024 (tokens in, onto_raw back) or a Nitpicky tagger (raw text) on rows; {"i", "out"} jsonl, resumed if present."""
    from nitpicky_eval.baselines import MODELS, gector_outputs, tagger_outputs
    out_path = Path(out_path)
    done = {json.loads(l)["i"] for l in out_path.read_text(encoding="utf-8").splitlines()} if out_path.exists() else set()
    todo = [r for r in rows if r["i"] not in done]
    cfg = MODELS[model]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for start in range(0, len(todo), 500):
            chunk = todo[start:start + 500]
            pending = list(enumerate(r["text"] for r in chunk))
            if cfg["kind"] == "gector":
                toks = [tokenized(r["text"]) for r in chunk]
                outs = {k: onto_raw(r["text"], t, o) for (k, o, _), r, t in
                        zip(gector_outputs(cfg, None, pending, tokens=toks, keep_tokens=True), chunk, toks)}
            else:
                outs = {k: o for k, o, _ in tagger_outputs(cfg, pending)}
            for k, r in enumerate(chunk):
                f.write(json.dumps({"i": r["i"], "out": outs[k]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{model}: {len(done) + start + len(chunk)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    model, n = sys.argv[1], int(sys.argv[2])
    run_local(model, pool_inputs(n), OUT / f"{model}.pool{n // 1000}k.jsonl")
