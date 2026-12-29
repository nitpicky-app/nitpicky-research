"""What Standard still misses or breaks in sentences real people corrected: the Stack Exchange edits of the SE3 sites, which the shipped models never trained on.

uv run --no-sync python scripts/mine_mistakes.py sample     # data/se3/cands.jsonl -> data/mine/{tune,test}.jsonl (split by post) 
uv run --no-sync python scripts/mine_mistakes.py run 0|1|2 [tune|test]     # the desktop engine's answers -> data/mine/<half>.out.<block>.json
uv run --no-sync python scripts/mine_mistakes.py terms     # the words editors never correct -> data/spell_use.json
uv run --no-sync python scripts/mine_mistakes.py report [tune|test]        # what Standard misses, and what it changes where the editor didn't
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

OUT = Path("data/mine")
NEW_SITES = set("""3dprinting ai android apple askubuntu avp bioacoustics bioinformatics bitcoin blender bricks chemistry chinese computergraphics conlang crypto cs
cseducators cstheory datascience devops drones dsp electronics elementaryos engineering esperanto french gamedev genai german gis ham hardwarerecs iot italian japanese korean
materials math matheducators mathoverflow moderators networkengineering opendata or physics portuguese quant quantumcomputing raspberrypi retrocomputing reverseengineering
robotics rus russian scicomp security serverfault softwareengineering spanish sqa stats superuser tor ukrainian unix webapps webmasters windowsphone""".split())  # DATA_LICENSES.md, SE3
PARTS = 3


def half(doc):
    return "test" if int(hashlib.md5(("g3" + doc).encode()).hexdigest(), 16) % 2 else "tune"


def sample():
    rows = {"tune": [], "test": []}
    seen = set()
    for r in map(json.loads, open("data/se3/cands.jsonl", encoding="utf-8")):
        s = r["input"]
        if r["site"] in NEW_SITES and r["strict"] and s not in seen and not re.search(r"[`$\\<>{}|]|https?:", s + r["target"]) and 4 <= len(s.split()) <= 60:
            seen.add(s)
            rows[half(r["doc"])].append({"site": r["site"], "doc": r["doc"], "src": s, "tgt": r["target"]})
    for h, v in rows.items():
        random.Random(7).shuffle(v)
        print(h, len(v))
        (OUT / f"{h}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v), encoding="utf-8")


def run(part, h="tune", n=24):
    n = int(n)
    """Blocks of 500 sentences through the desktop engine as it ships (US/UK spellings left alone), one process per part."""
    import os
    import subprocess
    rows = [json.loads(x) for x in open(OUT / f"{h}.jsonl", encoding="utf-8")]
    for b in range(part, n, PARTS):
        out, steps = OUT / f"{h}.out.{b}.json", OUT / f"{h}.steps.{b}.json"
        if not out.exists():
            steps.write_text(json.dumps([{"op": "check", "text": r["src"], "breaks": []} for r in rows[b * 500:b * 500 + 500]]), encoding="utf-8")
            subprocess.run([str(Path("desktop/target/release/nitpicky-engine-cli.exe").resolve()), "check", "data/onnx/se2-heads", str(steps), str(out), "desk"], check=True,
                           env={**os.environ, "NITPICKY_RULES": '{"spelling-dialect":false}'})
            steps.unlink()


TOK = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def edits(a, b):
    """{(start, end): new words} of b against a, over tokens."""
    import difflib
    return {(i, j): " ".join(b[k:m]) for o, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o != "equal"}


def results(h="tune"):
    """(row, source tokens, the editor's edits, Standard's edits, Standard's text) for every finished block."""
    sys.path[:0] = ["."]
    from nitpicky_model.edits import apply_edits
    rows = [json.loads(x) for x in open(OUT / f"{h}.jsonl", encoding="utf-8")]
    for f in sorted(OUT.glob(f"{h}.out.*.json"), key=lambda f: int(f.name.split(".")[2])):
        b = int(f.name.split(".")[2])
        for r, got in zip(rows[b * 500:b * 500 + 500], json.loads(f.read_text(encoding="utf-8"))):
            out = apply_edits(r["src"], sorted(got["suggestions"], key=lambda e: e["start"]))
            a = TOK.findall(r["src"])
            yield r, a, edits(a, TOK.findall(r["tgt"])), edits(a, TOK.findall(out)), out


def report(h="tune"):
    from collections import Counter
    n, right, missed, other, extra = 0, Counter(), Counter(), Counter(), Counter()
    hit = lambda e, es: any(e[0] < b and a < e[1] or (a, b) == e or e[0] == e[1] and a <= e[0] <= b or a == b and e[0] <= a <= e[1] for a, b in es)
    for r, a, human, ours, _ in results(h):
        n += 1
        for e, new in human.items():
            k = (" ".join(a[e[0]:e[1]]), new)
            (right if ours.get(e) == new else other if hit(e, ours) else missed)[k] += 1
        for e, new in ours.items():
            if not hit(e, human):
                extra[(" ".join(a[e[0]:e[1]]), new)] += 1
    show = lambda c, k: " ; ".join(f"{x or '_'}>{y or '_'} {m}" for (x, y), m in c.most_common(k))
    print(f"{n} sentences: the editor's changes fixed the same way {sum(right.values())}, changed another way {sum(other.values())}, missed {sum(missed.values())}; "
          f"our changes where the editor made none {sum(extra.values())}")
    print("MISSED", show(missed, 200), "\nOTHER", show(other, 40), "\nOURS ALONE", show(extra, 120))


def terms():
    """spell.uses()["terms"]: words the dictionary lacks that editors leave alone (tune half of all 523,346 pairs: 3+ posts, changed in at most 5% of them), but no listed
    misspelling and no word one letter away from one of the 500 commonest ("jor", "sith") -> data/spell_use.json."""
    from collections import Counter, defaultdict
    sys.path[:0] = ["."]
    from nitpicky_model import spell
    left, changed = defaultdict(set), defaultdict(set)
    words = lambda s: Counter(re.findall(r"[a-z'’]+", s.lower()))
    for r in map(json.loads, open("data/se3/cands.jsonl", encoding="utf-8")):
        if half(r["doc"]) == "tune":
            a, b = words(r["input"]), words(r["target"])
            for w in a:
                (left if b[w] >= a[w] else changed)[w].add(r["doc"])
    common = {w for w, _ in Counter(spell.counts()).most_common(500)}
    got = sorted(w for w, d in left.items() if re.fullmatch("[a-z]{3,}", w) and len(d) >= 3 and len(changed[w]) <= 0.05 * (len(d) + len(changed[w]))
                 and not spell.known(w) and w not in spell.misspellings() and not spell.one_edit(w) & common)
    f = Path("data/spell_use.json")
    f.write_text(json.dumps(json.loads(f.read_text(encoding="utf-8")) | {"terms": " ".join(got)}), encoding="utf-8")
    print(len(got), "terms")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"terms": terms, "sample": sample, "run": lambda k, *a: run(int(k), *a), "report": report}[sys.argv[1]](*sys.argv[2:])
