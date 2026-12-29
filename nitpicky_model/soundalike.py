"""Sound-alike head at inference: span edits for confusion-set words ("there" -> "their") that the head says are
the wrong member, above that set's threshold (training/job_soundalike.py picked them for at most 0.5% flags on correct use).

The browser model is frozen and shared: here it runs its encoder once more (in the extension the same pass would serve both).
"""
import json
import os
from pathlib import Path

import torch

from nitpicky_data.soundalike import find


# The adopted head; NITPICKY_SOUND_HEAD points every eval at another one (G18: the 58-set head) without replacing it.
HEAD_DIR = os.environ.get("NITPICKY_SOUND_HEAD", "data/soundalike/head")
CACHE_TAG = "" if HEAD_DIR == "data/soundalike/head" else "." + Path(HEAD_DIR).parent.name  # keeps candidate caches apart


class SoundAlike:
    def __init__(self, head=HEAD_DIR, model="data/job-gector/out/debertabase-g8-best", nlp=None, margin=0.0):
        from .tagger import Tagger
        self.tagger = Tagger(model, "data/gector/verb-form-vocab.txt", nlp=nlp)
        meta = json.loads((Path(head) / "head.json").read_text(encoding="utf-8"))
        self.members = [tuple(m) for m in meta["members"]]
        self.sets = meta["sets"]
        self.set_of = {m: k for k, s in enumerate(self.sets) for m in s}
        self.thresholds = {int(k): v + margin for k, v in meta["thresholds"].items()}
        self.head = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, len(self.members)))
        self.head.load_state_dict(torch.load(Path(head) / "head.pt", map_location="cpu"))
        self.head.eval()

    def edits(self, texts, batch=32):
        """Span edits above each set's threshold."""
        return [[{k: c[k] for k in ("start", "end", "replacement")} for c in cs if c["p"] >= self.thresholds.get(c["set"], 1.01)]
                for cs in self.candidates(texts, batch)]

    def candidates(self, texts, batch=32):
        """Every confusion-set word where the head prefers another member, with its probability and set (no threshold)."""
        out = []
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            words = [self.tagger.words(t) for t in chunk]
            enc = self.tagger.tok([["$START"] + [w[0] for w in ws] for ws in words], return_tensors="pt", max_length=80, padding="longest",
                                  truncation=True, is_split_into_words=True, add_special_tokens=not self.tagger.config.is_official_model)
            with torch.no_grad():
                hidden = self.tagger.model.bert(enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            for i, (text, ws) in enumerate(zip(chunk, words)):
                ids, found = enc.word_ids(i), []
                for pos, shown in find([w[0] for w in ws]):
                    j = next((j for j, w in enumerate(ids) if w == pos + 1), None)
                    if j is None:
                        continue
                    shown_id = self.members.index(shown)
                    k = self.set_of[shown_id]
                    logits = self.head(hidden[i, j]).detach()
                    allowed = self.sets[k]
                    probs = torch.softmax(logits[allowed], -1)
                    best = allowed[int(probs.argmax())]
                    if best != shown_id:
                        start, end = ws[pos][1], ws[pos + len(shown) - 1][2]
                        new = "".join(t if t.startswith("'") else (" " + t if n else t) for n, t in enumerate(self.members[best]))
                        old = text[start:end]
                        if old[:1].isupper():
                            new = new[0].upper() + new[1:]
                        found.append({"start": start, "end": end, "replacement": new, "p": float(probs.max()), "set": k})
                out.append(found)
        return out
