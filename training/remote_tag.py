"""Runs on a GPU (sent by training/launch_generate.py --tagger): GECToR taggers through nitpicky_model/tagger.py.

Same settings as the test machine's scoring: keep confidence 0.0, minimum error probability 0.6, five passes, spaCy en_core_web_sm 3.8.0 words.
"""
import json
import sys
import time

import spacy
import torch

sys.path.insert(0, ".")
from tagger import Tagger  # noqa: E402  (copied next to this script on the machine)

rows = [json.loads(line) for line in open("inputs.jsonl", encoding="utf-8")]
nlp = spacy.load("en_core_web_sm")
print(len(rows), "sentences on", torch.cuda.get_device_name(0), "| spaCy", spacy.__version__, nlp.meta["version"], flush=True)
for repo in sys.argv[1:]:
    tagger = Tagger(repo, "verb-form-vocab.txt", device="cuda", nlp=nlp)
    texts = [r["text"] for r in rows]
    began = time.time()
    edits = tagger.correct(texts, keep_confidence=0.0, min_error_prob=0.6, batch_size=256)  # inputs are padded to 80 tokens, so batch size never changes results
    seconds = (time.time() - began) / len(rows)
    with open(repo.split("/")[1] + ".outputs.jsonl", "w", encoding="utf-8") as f:
        for r, found in zip(rows, edits):
            out, cursor = [], 0
            for e in sorted(found, key=lambda e: e["start"]):
                out += [r["text"][cursor:e["start"]], e["replacement"]]
                cursor = e["end"]
            f.write(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": "".join(out) + r["text"][cursor:], "s": seconds}, ensure_ascii=False) + "\n")
    print(repo, f"done in {time.time() - began:.0f}s, {seconds:.4f} s a sentence", flush=True)
    del tagger
    torch.cuda.empty_cache()
