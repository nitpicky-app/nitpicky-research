"""Light recall, Phase 1: extra training rows for Light's easy tagger (the G25 recipe), aimed at real-word slips and capitals.

Added to web3hg25 (G25's human mix; the vote rows join on the machine):
- real-word slips: one word of a clean human sentence swapped for another dictionary word one slip away ("doing" -> "dong"), as EV6's
  generator makes them (everyday_data.inject "realword");
- capitals: a mid-sentence name, month or "Internet"-type word lowercased (cap_name), the sentence's first word lowercased where another
  capital stays (cap_start), a common word capitalized mid-sentence (cap_over);
- untouched twins of every error row (a quarter all-lowercase chat, left as written), and as many more clean sentences again, so two
  thirds of the added rows are clean.
Hosts are human-written (Tatoeba 2010-2021, Stack Exchange edited sentences). The targets are the human text. Every dev and test item the
everyday_data's guard knows, and every evaluated set's text (everyday dev, kinds-dev, casual-real dev, BEA dev, CoNLL, CWEB-tune, GMEG, fiction,
casual, easy), is clash-guarded by letters-and-digits key and 30-character windows. Sealed data is never read.

uv run --no-sync python -m nitpicky_data.lr_data build
uv run --no-sync python -m nitpicky_data.lr_data tag
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .everyday_data import LOWER_SHARE, OUT, WINDOW, Guard, inject, known, pool, write
from .open_set import key

WANT = {"realword": 20_000, "cap_name": 7_000, "cap_start": 6_000, "cap_over": 7_000}
CLEAN_EXTRA = 40_000  # clean sentences beyond the twins
EVAL_SETS = ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual", "easy")
MID_CAP = re.compile(r"(?<=[a-z,;:] )[A-Z][a-z]{2,}\b")
MID_LOW = re.compile(r"(?<=[a-z,] )[a-z]{5,}\b")
FUNCTION = {"which", "where", "there", "their", "these", "those", "would", "could", "should", "about", "after", "again", "being", "before",
            "because", "other", "while", "since", "until", "though", "whose", "every", "never", "always", "really", "still", "often", "maybe"}


class EvalGuard(Guard):
    """the Guard plus the text of every evaluated set (kinds-dev, casual-real dev, fiction, casual, easy ... the sets the rule judges on)."""

    def __init__(self):
        super().__init__()
        from nitpicky_eval.port_compare import ship_texts
        extra = {key(t) for name in EVAL_SETS for t in ship_texts(name)} - {""}
        self.exact |= extra
        self.windows |= {k[i:i + WINDOW] for k in extra for i in range(len(k) - WINDOW + 1)}


def cap_inject(kind, text, rng):
    """text with one capitals mistake of kind, or None."""
    if kind == "cap_name":
        spots = list(MID_CAP.finditer(text))
        if not spots:
            return None
        m = rng.choice(spots)
        return text[:m.start()] + m.group().lower() + text[m.end():]
    if kind == "cap_start":
        m = re.match(r"[A-Z][a-z]{2,}\b", text)
        if not m or not re.search(r"[A-Z]", text[m.end():]):  # all-lowercase text is a style, left alone (the twins)
            return None
        return text[0].lower() + text[1:]
    if kind == "cap_over":
        spots = [m for m in MID_LOW.finditer(text) if known(m.group()) and m.group() not in FUNCTION]
        if not spots:
            return None
        m = rng.choice(spots)
        return text[:m.start()] + m.group().capitalize() + text[m.end():]
    raise ValueError(kind)


def build():
    rng = random.Random(1212)
    guard = EvalGuard()
    hosts = pool(guard, rng)
    left, rows, used = dict(WANT), [], set()
    for h, (src, text) in enumerate(hosts):
        if not any(left.values()):
            break
        for kind in rng.sample([k for k, v in left.items() if v > 0], k=min(2, sum(v > 0 for v in left.values()))):
            bad = inject("realword", text, rng, guard) if kind == "realword" else cap_inject(kind, text, rng)
            if bad and bad != text and not guard.clash(bad):
                rows.append({"input": bad, "target": text, "kind": f"lr_{kind}", "source": src})
                left[kind] -= 1
                used.add(h)
                break
    twins = []
    for r in rows:
        lower = rng.random() < LOWER_SHARE
        t = r["target"].lower() if lower else r["target"]
        twins.append({"input": t, "target": t, "kind": "lr_twin_lower" if lower else "lr_twin", "source": r["source"]})
    clean = []
    for h in range(len(hosts)):
        if len(clean) >= CLEAN_EXTRA:
            break
        if h not in used:
            src, text = hosts[h]
            lower = rng.random() < LOWER_SHARE
            t = text.lower() if lower else text
            clean.append({"input": t, "target": t, "kind": "lr_clean_lower" if lower else "lr_clean", "source": src})
    every = rows + twins + clean
    bad = [r for r in every if guard.clash(r["input"]) or guard.clash(r["target"])]
    assert not bad, f"{len(bad)} rows clash with an evaluated or test set"
    print("rows by kind: " + ", ".join(f"{k} {v}" for k, v in Counter(r["kind"] for r in every).most_common()), flush=True)
    write(OUT / "lr-pairs.jsonl", [json.dumps(r, ensure_ascii=False) for r in every])


def tag(workers=8):
    """lr-pairs.jsonl through Grammarly's preprocess (parallel chunks, as everyday_data.tag_all); then web3hg25lr = web3hg25 + every row."""
    import subprocess

    from nitpicky_eval.grammar import annotator

    from .gector_stage import PREPROCESS, tokens
    nlp = annotator().nlp
    rows = [json.loads(l) for l in (OUT / "lr-pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    procs, parts = [], []
    for c in range(workers):
        chunk, stem = rows[c::workers], OUT / f"lr.part{c}"
        write(f"{stem}.src", [tokens(nlp, r["input"]) for r in chunk])
        write(f"{stem}.tgt", [tokens(nlp, r["target"]) for r in chunk])
        Path(f"{stem}.tagged").unlink(missing_ok=True)
        procs.append(subprocess.Popen([sys.executable, "-X", "utf8", str(PREPROCESS), "-s", f"{stem}.src", "-t", f"{stem}.tgt", "-o", f"{stem}.tagged"]))
        parts.append(stem)
    assert all(p.wait() == 0 for p in procs)
    lines = [l for stem in parts for l in Path(f"{stem}.tagged").read_text(encoding="utf-8").splitlines() if l.strip()]
    for stem in parts:
        for ext in ("src", "tgt", "tagged"):
            Path(f"{stem}.{ext}").unlink()
    keep_only = sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in lines)
    print(f"lr rows: {len(rows)} pairs, {len(lines)} tagged, {keep_only} all-$KEEP", flush=True)
    both = [l for f in ("web3hg25.train.tagged", None) for l in ((OUT / f).read_text(encoding="utf-8").splitlines() if f else lines) if l.strip()]
    random.Random(61).shuffle(both)
    write(OUT / "web3hg25lr.train.tagged", both)
    print(f"web3hg25lr.train.tagged: {len(both)} rows", flush=True)


def selftest():
    rng = random.Random(1)
    assert cap_inject("cap_name", "We met Anna in London last June.", rng) in ("We met anna in London last June.", "We met Anna in london last June.", "We met Anna in London last june.")
    assert cap_inject("cap_start", "Anna met Tom.", rng) == "anna met Tom."
    assert cap_inject("cap_start", "Anna met them.", rng) is None
    assert cap_inject("cap_over", "We love photography.", rng) == "We love Photography."
    assert cap_inject("cap_name", "we met anna.", rng) is None
    print("selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "build": build, "tag": tag}[sys.argv[1]]()
