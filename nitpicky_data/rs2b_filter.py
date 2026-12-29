"""RV26's laptop filter (nitpicky_data.rv26_rest.filter_rest) on the new samples, with the GECToR step in parallel processes.

uv run --no-sync python -m nitpicky_data.rs2b_filter [WORKERS]
    data/rv/rs2b/vast1/out/Amid.rest0.jsonl + data/rv/rs2b/inputs.jsonl -> data/rv/rs2b/cands.jsonl (shuffled, seed 26)
    rows {id, src, src_sents, cands: [{out, change, out_sents, grammar_added}]}, as RV26's cands.jsonl; texts cache data/rv/rs2b/texts.jsonl
Same code as RV26 for the candidates (`rv26_rest.candidates`: rewrite.passes, template tag, >= 10% changed) and the per-text sentences and
GECToR edit counts (`rw1.sentences`, `rw1._tagger().correct`); only the process count differs. Resumable.
"""
import hashlib
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from . import rv26_rest as R26
from .rv_train import write

RS = Path("data/rv/rs2b")
SAMPLES = Path(os.environ.get("RS2B_SAMPLES", RS / "vast1/out/Amid.rest0.jsonl"))  # a partial copy may be tagged while sampling runs
TEXTS, CANDS = RS / "texts.jsonl", RS / "cands.jsonl"
key = lambda s: hashlib.sha1(s.encode()).hexdigest()


def work(texts):
    from nitpicky_eval import rw1
    import torch
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    sents = [rw1.sentences(s) for s in texts]
    flat = [x for ss in sents for x in ss]
    counts = iter(len(e) for e in rw1._tagger().correct(flat))
    return [{"k": key(s), "sents": ss, "edits": sum(next(counts) for _ in ss)} for s, ss in zip(texts, sents)]


def main(workers=4):
    got = {}
    for r in R26.read(SAMPLES):
        got.setdefault(r["id"], r["outs"])
    inputs = [r for r in R26.read(RS / "inputs.jsonl") if r["id"] in got]
    items = [(r["id"], r["text"], R26.candidates(r["text"], got[r["id"]])) for r in inputs]
    items = [x for x in items if x[2]]
    cache = {c["k"]: c for c in R26.read(TEXTS)} if TEXTS.exists() else {}
    texts = {key(s): s for s in [s for _, s, _ in items] + [o for _, _, c in items for o in c]}
    todo = sorted((k, s) for k, s in texts.items() if k not in cache)
    print(f"{len(got)} sampled inputs, {len(items)} with a candidate, {len(texts)} texts, {len(todo)} to tag ({workers} workers)", flush=True)
    chunks = [[s for _, s in todo[i:i + 64]] for i in range(0, len(todo), 64)]
    began = time.time()
    with Pool(workers) as pool, open(TEXTS, "a", encoding="utf-8", newline="\n") as f:
        for n, rows in enumerate(pool.imap_unordered(work, chunks), 1):
            for c in rows:
                cache[c["k"]] = c
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"{n}/{len(chunks)} chunks, {(time.time() - began) / 60:.1f} min", flush=True)
    info = lambda s: cache[key(s)]
    rows = [{"id": i, "src": s, "src_sents": info(s)["sents"],
             "cands": [{"out": o, "change": round(c, 4), "out_sents": info(o)["sents"], "grammar_added": info(o)["edits"] - info(s)["edits"]}
                       for o, c in cs.items()]} for i, s, cs in items]
    random.Random(26).shuffle(rows)
    write(CANDS, rows)
    print(f"{len(rows)} inputs, {sum(len(r['cands']) for r in rows)} candidates -> {CANDS}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
