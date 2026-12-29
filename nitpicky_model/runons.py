"""Run-on fixer: a stretch of 25+ words with no , . ; : ! ? never passes.

The run-on model (training/job_punct.py) scores the mark after each word of such a stretch. Marks it is sure of (full stop or
question mark 0.7+, comma 0.9+) are applied as fixes; a full stop or question mark capitalizes the next word. If a stretch of 25+
words is still left, the model's best spot in it is flagged for the writer (self.flags), and so on until none is left; force=True
applies those too. Applying them was measured: web F0.5 0.535 -> 0.337, correct web sentences changed 1.9% -> 7.3%,
since edited prose has many fine 25-word sentences; the sure marks alone keep every benchmark level. Text without a long stretch is
never touched.

python -m nitpicky_model.runons   (self-check with a fake model)
"""
import re

from nitpicky_model import rules

LONG = 25
MARK = re.compile(r"[,.;:!?]")
SIGN = {1: ",", 2: ".", 3: "?"}
PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9']*")


class RunOns:
    def __init__(self, path="data/punct/model", threshold=0.7, force="flag", scorer=None, comma_threshold=0.9, flag_min=0.0):
        """flag_min: flag a leftover 25+ stretch only if the model gives some spot in it at least this probability of any mark.
        0 flags every 25+ stretch ; 0.6 cuts web flags 7.6% -> 2.3% and fiction
        0.8% -> 0.4% while still flagging every long run-on left in the easy test. The user chose 0.6 for the tier."""
        self.threshold, self.force, self.flag_min = threshold, force, flag_min
        self.comma_threshold, self.flags = comma_threshold, []
        if scorer:  # words -> per word [p(none), p(comma), p(full stop), p(question)]
            self.scores = scorer
            return
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
        self.model = AutoModelForTokenClassification.from_pretrained(path).eval()

    def scores(self, words):
        enc = self.tok(words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
        with self.torch.inference_mode():
            probs = self.model(**enc).logits[0].softmax(-1).tolist()
        first = {}
        for k, w in enumerate(enc.word_ids()):
            if w is not None and w not in first:
                first[w] = probs[k]
        return [first.get(k, [1.0, 0, 0, 0]) for k in range(len(words))]

    def fix(self, text):
        words = text.split()
        runs, start = [], 0  # [start, end) spans of words between marks; a word with a mark closes its run
        for k, w in enumerate(words):
            if MARK.search(w):
                runs.append((start, k + 1, True))
                start = k + 1
        if start < len(words):
            runs.append((start, len(words), False))
        marks, flagged = {}, {}  # word index -> mark class put after it
        for a, b, closed in runs:
            if b - a < LONG:
                continue
            last = b - 1 if closed else b  # a closed run already has its mark on the last word
            bare = [re.sub(r"\W+$", "", w) or w for w in words[a:b]]
            probs = self.scores(bare)
            # A mark goes only after a plain word followed by a plain word ("literary--Flannery" and "(for" are left alone).
            ok = [PLAIN.fullmatch(words[k]) and (k + 1 >= len(words) or PLAIN.match(words[k + 1])) for k in range(len(words))]
            for k in range(a, last):
                p = probs[k - a]
                c = max((1, 2, 3), key=lambda c: p[c])
                if ok[k] and p[c] >= (self.comma_threshold if c == 1 else self.threshold) and 1 - p[0] >= self.threshold:
                    marks[k] = c
            forced = {}
            while self.force:  # any stretch still 25+ words long gets the model's best spot
                cuts = [a - 1] + sorted(k for k in {**marks, **forced} if a <= k < b - 1) + [b - 1]
                long = [(x, y) for x, y in zip(cuts, cuts[1:]) if y - x >= LONG]
                if not long:
                    break
                x, y = long[0]
                spots = [k for k in range(x + 1, y) if ok[k]] or list(range(x + 1, y))
                k = max(spots, key=lambda k: 1 - probs[k - a][0])
                forced[k] = max((1, 2, 3), key=lambda c: probs[k - a][c])
            if self.force == "flag":
                if rules.ON["long-sentences"] and max((1 - probs[k - a][0] for k in range(a, b - 1)), default=0.0) >= self.flag_min:
                    flagged.update(forced)
            else:
                marks.update(forced)
        marks = marks if rules.ON["run-ons"] else {}  # rule "run-ons" off: the sure marks are found (they decide what is flagged) but not applied
        out = list(words)
        for k, c in marks.items():
            out[k] += SIGN[c]
            if c > 1 and k + 1 < len(out) and out[k + 1][:1].islower():
                out[k + 1] = out[k + 1][0].upper() + out[k + 1][1:]
        if marks and 0 in {a for a, b, _ in runs if b - a >= LONG} and out[0][:1].islower():
            out[0] = out[0][0].upper() + out[0][1:]
        ends = [sum(len(w) + 1 for w in out[:k]) + len(out[k]) for k in range(len(out))]
        # Flags (force="flag"): stretches still 25+ words long, each with the model's best spot; shown to the writer, not applied.
        self.flags = [{"at": ends[k], "mark": SIGN[c]} for k, c in sorted(flagged.items())]
        return " ".join(out) if marks or flagged else text


def demo():
    stops = {"yesterday": [0.3, 0.7, 0, 0], "right": [0.1, 0, 0.9, 0], "everything": [0.6, 0.1, 0.3, 0]}
    fake = RunOns(scorer=lambda ws: [stops.get(w, [0.95, 0.03, 0.02, 0]) for w in ws], threshold=0.5, comma_threshold=0.5, force=True)
    short = "i went home and slept"
    assert fake.fix(short) == short
    text = ("i was thinking about what you said yesterday and i think you are right we should probably leave earlier on friday "
            "because the traffic is always terrible")
    assert fake.fix(text) == ("I was thinking about what you said yesterday, and i think you are right. We should probably leave "
                              "earlier on friday because the traffic is always terrible"), fake.fix(text)
    flat = " ".join(["word"] * 60)  # nothing sure: the best spots are forced until no stretch is 25+
    fixed = fake.fix(flat)
    assert max(len(s.split()) for s in re.split(r"[,.?]", fixed)) < LONG, fixed
    flagger = RunOns(scorer=fake.scores, threshold=0.5, comma_threshold=0.5)
    assert flagger.fix(flat) == flat and flagger.flags and all(f["mark"] in ",.?" for f in flagger.flags), flagger.flags
    assert flat[flagger.flags[0]["at"] - 4:flagger.flags[0]["at"]] == "word"
    punctuated = "One, two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen."
    assert fake.fix(punctuated) == punctuated
    print("runons self-check passed")


if __name__ == "__main__":
    demo()
