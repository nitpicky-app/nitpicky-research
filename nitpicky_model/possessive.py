"""Possessive head at inference: for each word ending in -s, the frozen browser model's last layer at the word goes
through a small head (keep / 's / s'), trained on clean text with its possessive apostrophes taken out (nitpicky_data.possessive).
Candidates carry the probability of the best apostrophe form; easy_merge applies those above the threshold, and shows both forms
when 's and s' are close ("sister's or sisters'": the sentence doesn't always settle it).
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import torch

from nitpicky_data.possessive import APOS, STOP, fix

HEAD_DIR = "data/possessive/head"


def candidate(word):
    return word.isalpha() and len(word) >= 3 and word.lower().endswith("s") and word.lower() not in STOP and not word.isupper()


class Possessive:
    def __init__(self, head=HEAD_DIR, model="data/job-gector/out/debertabase-g8-best", tagger=None):
        from .tagger import Tagger
        self.tagger = tagger or Tagger(model, "data/gector/verb-form-vocab.txt")
        meta = json.loads((Path(head) / "head.json").read_text(encoding="utf-8"))
        self.threshold = float(meta.get("threshold", meta.get("thresholds", {}).get("0", 0.9)))
        self.head = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 3))
        self.head.load_state_dict(torch.load(Path(head) / "head.pt", map_location="cpu"))
        self.head.eval()

    def candidates(self, texts, batch=32):
        """Per text: every -s word with p('s), p(s') and its offsets; no threshold."""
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
                for pos, (word, start, end) in enumerate(ws):
                    if not candidate(word) or text[end:end + 1] in APOS:
                        continue
                    j = next((j for j, w in enumerate(ids) if w == pos + 1), None)
                    if j is None:
                        continue
                    p = torch.softmax(self.head(hidden[i, j]), -1).tolist()
                    before = text[:start].rstrip()
                    mid = bool(before) and before[-1] not in ".!?:\"'“("
                    found.append({"start": start, "end": end, "word": word, "p_s": p[1], "p_sp": p[2], "p_keep": p[0], "name": word[0].isupper() and mid})
                out.append(found)
        return out


# Words a possessive can't stand before ("bikes gets", "animals not", "users the"): G18b's fresh and GitHub false alarms.
FUNCTION = set("""a an the this that these those my your his her its our their and or but nor so yet if then than as at by for from in
into of off on onto out over per to up upon via with without within about after before between during through under until while not
no is are was were be been being am do does did has have had will would can could shall should may might must it he she they we you i
me him them us who whom which what when where why how there here also very too just only""".split())


@lru_cache(maxsize=1)
def inflected_verbs():
    """Verb forms other than the base (gets, used, managing) from the tagger's verb list; a base form ("contract") may be a noun."""
    pairs = Path("data/gector/verb-form-vocab.txt").read_text(encoding="utf-8").split()
    return {line.split(":")[0].split("_")[1] for line in pairs if line.split(":")[1].startswith("VB_")}


def plausible(text, c, best):
    """A possessive the guards allow: the word and its singular are dictionary words (not "sentryis", "classs", "librarie's"), and a
    word follows that could start the owned noun phrase (not a verb form, function word or punctuation). Portable to the extension:
    the spelling dictionary and the verb list are already there."""
    from . import spell
    word = c["word"]
    if not spell.known(word) or (best == 1 and not spell.known(word[:-1])):
        return False
    after = re.match(r"\s+([A-Za-z][A-Za-z'-]*)", text[c["end"]:])
    if not after:
        return False
    nxt = after[1].lower()
    return nxt not in FUNCTION and nxt not in inflected_verbs()


def edits(cands, threshold, close=0.15, name_threshold=1.01, text=None):
    """Span edits for candidates whose best apostrophe form beats the threshold. When 's and s' are within `close` of each other
    the edit carries both as choices (the writer picks), as the spelling layer's lists do. Words with a capital after the first
    letter ("NOLs") are left alone; a capitalized word, at a sentence's start too ("Dr. Hewings major research"), may be a name that
    ends in -s ("Hewings", "Laskas"), whose possessive the head can't know, so it needs name_threshold (off by default; G18b, from
    CWEB tune: every capitalized fix there was wrong). With text, the guards in plausible() apply too."""
    out = []
    for c in cands:
        if any(ch.isupper() for ch in c["word"][1:]) or c["word"][:1].isupper() and max(c["p_s"], c["p_sp"]) < name_threshold:
            continue
        best = 1 if c["p_s"] >= c["p_sp"] else 2
        p = max(c["p_s"], c["p_sp"])
        if p < threshold or (text is not None and not plausible(text, c, best)):
            continue
        e = {"start": c["start"], "end": c["end"], "replacement": fix(c["word"], best)}
        if abs(c["p_s"] - c["p_sp"]) < close:
            e["choices"] = [fix(c["word"], 1), fix(c["word"], 2)]
        out.append(e)
    return out
