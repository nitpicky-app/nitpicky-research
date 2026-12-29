"""Per-set thresholds for the sound-alike head from real, correct writing, instead of the synthetic dev set,
whose thresholds proved too strict for its/it's and too loose for fragments ("There now." -> "They're now.").

Every confusion-set word in clean text taken as correct use: Gutenberg fiction (the 22 books, minus every sentence in the fiction
test) and Tatoeba's everyday sentences (minus the casual test). Not web text, which holds real slips. For each set, the threshold is the lowest
that flags at most RATE of these uses. Writes thresholds.real.json and the calibrated thresholds into head.json of the head in use
(NITPICKY_SOUND_HEAD; the training run's own thresholds stay as thresholds_synthetic).

uv run --extra models python -m nitpicky_eval.soundalike_calibrate
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch

RATE = 1 / 5000  # the adopted strictness (1/2000 raised fiction edits)
RARE = 500  # sets with fewer correct uses than this stay no looser than their synthetic threshold
PER_SOURCE = 25_000  # sentences with a confusion-set word, per source


def sentences():
    from nitpicky_data.gutenberg import paragraphs, usable
    from nitpicky_data.soundalike import find
    from nitpicky_data.sources import tatoeba
    held = set(Path("eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    held |= set(Path("data/style_sources/casual_nochange.raw.txt").read_text(encoding="utf-8").split("\n")) if Path(
        "data/style_sources/casual_nochange.raw.txt").exists() else set()
    has = lambda s: bool(find(s.lower().replace("'", " '").split()))
    rng = random.Random(61)
    fiction = []
    for book in sorted(Path("data/gutenberg/books").glob("*.txt")):
        try:
            paras = paragraphs(book.read_text(encoding="utf-8", errors="replace"))
        except ValueError:
            continue
        fiction += [s for p in paras for s in re.split(r"(?<=[.?!])\s+(?=[A-Z\"])", p) if usable(s) and s not in held and has(s)]
    casual = [s for _, s in tatoeba() if s not in held and has(s)]
    # Web text is left out: C4 holds real slips, which the head rightly flags and which would push every threshold to 1.0.
    out = {}
    for name, pool in (("fiction", fiction), ("casual", casual)):
        rng.shuffle(pool)
        out[name] = pool[:PER_SOURCE]
        print(name, len(pool), "sentences with a set word, using", len(out[name]), flush=True)
    return out


def main():
    from nitpicky_data.soundalike import find
    from nitpicky_model.soundalike import HEAD_DIR, SoundAlike
    sa = SoundAlike()
    out = Path(HEAD_DIR)
    raw = out / "calibration.raw.json"
    flags = defaultdict(list)  # set -> the probability the head gives another member, at each correct use
    if raw.exists():  # a rerun with another rate needs no model pass
        flags.update({int(k): v for k, v in json.loads(raw.read_text(encoding="utf-8")).items()})
    for name, texts in ({} if flags else sentences()).items():
        for s in range(0, len(texts), 32):
            chunk = texts[s:s + 32]
            words = [sa.tagger.words(t) for t in chunk]
            enc = sa.tagger.tok([["$START"] + [w[0] for w in ws] for ws in words], return_tensors="pt", max_length=80, padding="longest",
                                truncation=True, is_split_into_words=True, add_special_tokens=not sa.tagger.config.is_official_model)
            with torch.no_grad():
                hidden = sa.tagger.model.bert(enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
                for i, ws in enumerate(words):
                    ids = enc.word_ids(i)
                    for pos, shown in find([w[0] for w in ws]):
                        j = next((j for j, w in enumerate(ids) if w == pos + 1), None)
                        if j is None:
                            continue
                        sid = sa.members.index(shown)
                        k = sa.set_of[sid]
                        allowed = sa.sets[k]
                        probs = torch.softmax(sa.head(hidden[i, j])[allowed], -1)
                        other = max(float(p) for m, p in zip(allowed, probs) if m != sid)
                        flags[k].append((other, name))
            if s % 3200 == 0:
                print(name, s, flush=True)
    raw.write_text(json.dumps({str(k): v for k, v in flags.items()}), encoding="utf-8")
    thresholds, report = {}, {}
    for k, values in sorted(flags.items()):
        ps = sorted((p for p, _ in values), reverse=True)
        allowed = int(len(ps) * RATE)  # how many correct uses may be flagged
        t = max(0.5, ps[allowed] + 1e-6) if len(ps) > allowed else 0.5
        if len(ps) < RARE:
            t = max(t, sa.thresholds.get(k, 1.01))
        if {" ".join(sa.members[m]) for m in sa.sets[k]} == {"to", "too"}:
            t = 1.01  # fires on correct use even at the top probability (G14): off for good
        thresholds[k] = min(t, 1.01)
        label = " / ".join(" ".join(sa.members[m]) for m in sa.sets[k])
        by_source = {src: sum(p >= t for p, s2 in values if s2 == src) for src in ("fiction", "casual")}
        report[label] = {"uses": len(ps), "threshold": round(thresholds[k], 4), "synthetic threshold": sa.thresholds.get(k), "flagged": by_source}
        print(label, report[label], flush=True)
    for k in range(len(sa.sets)):  # no correct use found at all: rarer than rare, so the synthetic threshold stands
        if k not in thresholds:
            thresholds[k] = min(sa.thresholds.get(k, 1.01), 1.01)
            report[" / ".join(" ".join(sa.members[m]) for m in sa.sets[k])] = {"uses": 0, "threshold": thresholds[k]}
    (out / "thresholds.real.json").write_text(json.dumps({"thresholds": thresholds, "rate": RATE, "report": report}, indent=1), encoding="utf-8")
    meta = json.loads((out / "head.json").read_text(encoding="utf-8"))
    meta.setdefault("thresholds_synthetic", meta["thresholds"])  # keep what the training run picked
    meta["thresholds"] = {str(k): v for k, v in thresholds.items()}
    (out / "head.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"thresholds for {len(thresholds)} of {len(sa.sets)} sets written to {out / 'head.json'}")


if __name__ == "__main__":
    main()
