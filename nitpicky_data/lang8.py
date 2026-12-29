"""Real learner sentences from cLang-8: Lang-8's sources with gT5's corrections. Research use only, see DATA_LICENSES.md.

uv run python -m nitpicky_data.lang8
"""
import argparse
import difflib
import io
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from .build import is_dev

RAW = "lang-8-20111007-2.0/lang-8-20111007-L1-v2.dat"
MAX_WORDS = 80
MAX_WORDS_CHANGED = 0.4  # gT5 sometimes rewrites a whole sentence, which is what this model should never learn
NO_CHANGE = 0.25  # the same share as the synthetic v3 set
SPACING_DAMAGE = re.compile(r"\s[.,!?;:](?:\s|$|\W)|[\"“]\s\w|\w\s['’]\w")
SPLIT_CONTRACTION = re.compile(r"\b\w+ n't\b|\b\w+ '(?:s|re|ve|ll|d|m)\b")  # "did n't", left by tokenizing
PIECE = re.compile(r"\w+|[^\w\s]")


def sources(archive):
    """(journal id, sentence id, sentences) for each Lang-8 entry. A few lines of the raw corpus aren't valid JSON."""
    with zipfile.ZipFile(archive) as z, z.open(RAW) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield row[0], row[1], row[4]


def targets(path):
    found = defaultdict(list)
    with open(path, encoding="utf-8", newline="\n") as f:
        for line in f:
            journal, entry, number, _has_correction, target = line.rstrip("\n").split("\t")
            found[journal, entry].append((int(number), target))
    return found


def repair_spacing(source, target):
    """Put back the writer's spacing where cLang-8's processing broke it: `"Well, no," he said` came back as `" Well, no ," he said`."""
    a, b = list(PIECE.finditer(source)), list(PIECE.finditer(target))
    repairs = []
    for i, j, size in difflib.SequenceMatcher(None, [m[0] for m in a], [m[0] for m in b], autojunk=False).get_matching_blocks():
        for k in range(1, size):
            left, right = a[i + k - 1], a[i + k]
            was, now = left.end() < right.start(), b[j + k - 1].end() < b[j + k].start()
            # Two spacing fixes are real: a space after punctuation ("it,a" to "it, a"), and none before it ("word ," to "word,").
            real = (now and not was and left[0] in ",;:!?." and right[0][0].isalnum()) or (was and not now and right[0] in ",;:!?.")
            if was != now and not real:
                repairs.append((b[j + k - 1].end(), b[j + k].start(), source[left.end():right.start()]))
    for start, end, gap in reversed(repairs):
        target = target[:start] + gap + target[end:]
    return target


def keep(source, target):
    """Plain one-line sentences of a sensible length, corrected rather than rewritten."""
    words, fixed = source.split(), target.split()
    if not 3 <= len(words) <= MAX_WORDS or not fixed or "\n" in source or "\t" in source:
        return False
    if not source.isascii() or not target.isascii():  # Lang-8 learners often mix in their first language
        return False
    if words == fixed:
        return True
    # Leftovers from cLang-8's own processing, not corrections: "today .:'(", "in \" Justin.", "song: P" from "song:P".
    if target.count('"') % 2 and not source.count('"') % 2:  # lost half of a pair of quotes
        return False
    if SPLIT_CONTRACTION.search(target) and not SPLIT_CONTRACTION.search(source):
        return False
    # Counted, because a proper closing quote before a word (`"Stop" he said`) looks the same as damage.
    if len(SPACING_DAMAGE.findall(target)) > len(SPACING_DAMAGE.findall(source)):
        return False
    # A change only in spacing is real if it splits a word ("alot"), not if it splits around punctuation ("song:P").
    if "".join(words) == "".join(fixed) and not all(w.isalpha() for w in words if w not in fixed):
        return False
    return 1 - difflib.SequenceMatcher(None, words, fixed, autojunk=False).ratio() <= MAX_WORDS_CHANGED


def examples(archive, target_file, exclude):
    wanted, seen = targets(target_file), set()
    for journal, entry, sentences in sources(archive):
        for number, target in wanted.get((journal, entry), []):
            source = " ".join(sentences[number].split())
            target = repair_spacing(source, " ".join(target.split()))
            if source not in seen and source not in exclude and keep(source, target):
                seen.add(source)
                yield {"kind": "no_change" if source == target else "learner", "source": "clang8", "doc": f"lang8-{journal}",
                       "task": "gec", "input": source, "target": target}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=Path("data/lang8"))
    ap.add_argument("--size", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=Path("data/train"))
    args = ap.parse_args()
    exclude = set(Path("eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    rows = list(examples(args.dir / "lang-8-20111007-2.0.zip", args.dir / "clang8_en.detokenized.tsv", exclude))
    learner = [r for r in rows if r["kind"] == "learner"]
    no_change = [r for r in rows if r["kind"] == "no_change"]
    print(f"{len(rows)} usable pairs: {len(learner)} corrected, {len(no_change)} unchanged", flush=True)
    rng = random.Random(args.seed)
    want_same = int(args.size * NO_CHANGE)
    picked = rng.sample(no_change, min(want_same, len(no_change))) + rng.sample(learner, min(args.size - want_same, len(learner)))
    rng.shuffle(picked)
    for split, chosen in (("train", [r for r in picked if not is_dev(r["doc"])]), ("dev", [r for r in picked if is_dev(r["doc"])])):
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen)
        (args.out / f"clang8.{split}.jsonl").write_text(lines, encoding="utf-8", newline="\n")
        print(f"clang8.{split}: {len(chosen)}", flush=True)
    for r in [r for r in picked if r["kind"] == "learner"][:15]:
        print(f"{r['input']}\n   => {r['target']}")


if __name__ == "__main__":
    main()
