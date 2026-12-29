"""The punctuation head as a scorer for nitpicky_model.runons.RunOns: per word, [p(none), p(comma), p(full stop),
p(question)] from the frozen browser model and a small head (training/job_punct_head.py). Long stretches are read in overlapping
windows of 60 words, since the browser model reads 80 pieces.

RunOns(scorer=PunctHead()) in place of the separate distilroberta run-on model.
"""
import json
from pathlib import Path

import torch


class PunctHead:
    def __init__(self, head="data/punct/head", model="data/job-gector/out/debertabase-g8-best", tagger=None, window=60, overlap=15):
        from .tagger import Tagger
        self.tagger = tagger or Tagger(model, "data/gector/verb-form-vocab.txt")
        meta = json.loads((Path(head) / "head.json").read_text(encoding="utf-8"))
        self.head = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, len(meta["labels"])))
        self.head.load_state_dict(torch.load(Path(head) / "head.pt", map_location="cpu"))
        self.head.eval()
        self.window, self.overlap = window, overlap

    def _probs(self, words):
        cfg = self.tagger.config
        enc = self.tagger.tok([["$START"] + words], return_tensors="pt", max_length=80, truncation=True, is_split_into_words=True,
                              add_special_tokens=not cfg.is_official_model)
        with torch.no_grad():
            hidden = self.tagger.model.bert(enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state[0]
            probs = torch.softmax(self.head(hidden), -1)
        first = {}
        for j, w in enumerate(enc.word_ids(0)):
            if w is not None and w > 0 and w - 1 not in first:
                first[w - 1] = probs[j].tolist()
        return [first.get(k, [1.0, 0.0, 0.0, 0.0]) for k in range(len(words))]

    def __call__(self, words):
        if len(words) <= self.window:
            return self._probs(words)
        out, start = [None] * len(words), 0
        while start < len(words):  # overlapping windows; each word keeps the score from the window where it sits furthest from an edge
            part = self._probs(words[start:start + self.window])
            for k, p in enumerate(part):
                if out[start + k] is None or k >= self.overlap // 2:
                    out[start + k] = p
            if start + self.window >= len(words):
                break
            start += self.window - self.overlap
        return out
