"""The article/preposition slot head at inference, on Standard's frozen encoder (SE2), as HD1's heads read it.

At each word in V_AP the slot head says which V_AP member belongs there ("" = delete it); at each gap before a word the gap head says
which V_FW word is missing there ("" = none). Arm "AP" keeps only V_AP classes, arm "FW" all. Thresholds per class ("slot:the",
"gap:do") come from nitpicky_eval.ap1's calibration on clean native text, per arm, in head.json.
"""
import json
from pathlib import Path

ARTICLES = ["a", "an", "the"]
PREPOSITIONS = ["of", "in", "to", "for", "on", "with", "at", "by", "from", "about", "into", "over", "after", "between", "through",
                "during", "without", "before", "under", "against", "among", "around", "within", "across", "toward", "towards", "upon",
                "onto", "behind", "along", "since", "until", "like", "near", "inside", "outside", "throughout", "despite", "beside", "via"]
AP = ARTICLES + PREPOSITIONS
FW_EXTRA = ["do", "does", "did", "is", "are", "was", "were", "be", "been", "have", "has", "had", "will", "would", "can",
            "i", "you", "he", "she", "it", "we", "they", "that"]
GAP_CLASSES = [""] + AP + FW_EXTRA  # "" = nothing missing
SLOT_CLASSES = [""] + AP  # "" = the word should go
AP_SET = set(AP)
HEAD_DIR = "data/heads-se2/ap/head"
ENCODER = "data/job-gector/out/debertabase-se2-best"


def span_edit(text, words, kind, j, word):
    """The span edit for a class winning at word j of words [(word, start, end)]: kind "slot" (word "" = delete word j) or "gap"
    (insert word before word j). None where it is never made: a deletion or insertion at the first word, an insertion before
    punctuation or of a copy of a neighbour."""
    w, s, e = words[j]
    # An insertion or a deletion spans the word before it too, so merge's overlap check ("only where nothing else edits") sees a
    # model edit of that word: "consideration" -> "consideration the" plus the head's "the" made "the the" (AP1's first score).
    if kind == "gap":
        if j == 0 or not w[:1].isalpha() or word in (words[j - 1][0].lower(), w.lower()):
            return None
        p = words[j - 1][1]
        return {"start": p, "end": e, "replacement": text[p:s] + ("I" if word == "i" else word) + " " + text[s:e]}
    if word == "":
        return None if j == 0 else {"start": words[j - 1][1], "end": e, "replacement": text[words[j - 1][1]:words[j - 1][2]]}
    return {"start": s, "end": e, "replacement": word[0].upper() + word[1:] if w[:1].isupper() else word}


def allowed(arm, kind, word):
    return arm == "FW" or kind == "slot" or word in AP_SET


def edits(cands, thresholds, arm):
    """Span edits from a text's candidates: the arm's classes at or above their thresholds (a class without one never fires)."""
    return [{k: c[k] for k in ("start", "end", "replacement")} for c in cands
            if allowed(arm, c["kind"], c["word"]) and c["p"] >= thresholds.get(f"{c['kind']}:{c['word']}", 1.01)]


def heads(n_gap=len(GAP_CLASSES), n_slot=len(SLOT_CLASSES), dim=768):
    import torch
    mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, o))
    return torch.nn.ModuleDict({"gap": mlp(2 * dim, n_gap), "slot": mlp(dim, n_slot)})


class APHead:
    def __init__(self, head=HEAD_DIR, model=ENCODER, tagger=None):
        import torch
        from .tagger import Tagger
        self.torch = torch
        self.tagger = tagger or Tagger(model, "data/gector/verb-form-vocab.txt")
        self.meta = json.loads((Path(head) / "head.json").read_text(encoding="utf-8"))
        assert self.meta["gap_classes"] == GAP_CLASSES and self.meta["slot_classes"] == SLOT_CLASSES
        self.head = heads()
        self.head.load_state_dict(torch.load(Path(head) / "head.pt", map_location="cpu"))
        self.head.eval()

    def candidates(self, texts, batch=32, counts=None):
        """Per text, every place the head's top class differs from what is there and an edit may be made: dicts with the span edit,
        "kind", "word" and "p" (no threshold). counts, if given, gets the number of slots looked at ("gap", "slot")."""
        torch, out = self.torch, []
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            words = [self.tagger.words(t) for t in chunk]
            enc = self.tagger.tok([["$START"] + [w[0] for w in ws] for ws in words], return_tensors="pt", max_length=80, padding="longest",
                                  truncation=True, is_split_into_words=True, add_special_tokens=not self.tagger.config.is_official_model)
            with torch.no_grad():
                hidden = self.tagger.model.bert(enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            for i, (text, ws) in enumerate(zip(chunk, words)):
                first = {}
                for j, w in enumerate(enc.word_ids(i)):
                    if w is not None and w not in first:
                        first[w] = j
                gaps = [j for j in range(1, len(ws)) if j + 1 in first and ws[j][0][:1].isalpha()]
                slots = [j for j in range(len(ws)) if j + 1 in first and ws[j][0].lower() in AP_SET]
                found = []
                with torch.no_grad():
                    if gaps:
                        x = torch.cat([hidden[i, [first[j] for j in gaps]], hidden[i, [first[j + 1] for j in gaps]]], -1)
                        p = torch.softmax(self.head["gap"](x), -1)
                        for j, row in zip(gaps, p):
                            k = int(row.argmax())
                            if k:
                                found.append(("gap", j, GAP_CLASSES[k], float(row[k])))
                    if slots:
                        p = torch.softmax(self.head["slot"](hidden[i, [first[j + 1] for j in slots]]), -1)
                        for j, row in zip(slots, p):
                            k = int(row.argmax())
                            if SLOT_CLASSES[k] != ws[j][0].lower():
                                found.append(("slot", j, SLOT_CLASSES[k], float(row[k])))
                if counts is not None:
                    counts["gap"] = counts.get("gap", 0) + len(gaps)
                    counts["slot"] = counts.get("slot", 0) + len(slots)
                cands = []
                for kind, j, word, prob in found:
                    e = span_edit(text, ws, kind, j, word)
                    if e is not None:
                        cands.append({**e, "kind": kind, "word": word, "j": j, "p": round(prob, 5)})
                out.append(cands)
        return out
