"""The step-1 items judged 'not settled by the neighbouring sentences', shown again with the whole essay.

Group A (tense, pronouns, determiners; runs/l7-count.txt): every miss not already judged context (C) or not-a-real-miss (X), and the
false alarms judged sentence-level (N). Group B (every other kind; runs/l7-count-others.txt) and the correct edits
(runs/l7-count-correct.txt): only items whose words (the error or its fix) recur in the essay beyond the neighbouring sentences.

uv run --no-sync python -m nitpicky_eval.l7_essay_review   -> runs/l7-essay-review.txt
"""
import re
from collections import defaultdict
from pathlib import Path

from .l7_count import mark, sampled
from .l7_essays import essay_of

# Step-1 judgments, by item number.
A_MISS_DONE = {10, 17, 23, 31, 43, 51, 55, 59, 65, 86} | {2, 3, 4, 5, 8, 14, 15, 20, 25, 32, 37, 38, 56, 62, 74, 98}
A_FA_SENTENCE = {6, 10, 11, 12, 44, 45, 64, 72}
B_MISS_DONE = {22, 37, 96}
WORD = re.compile(r"[A-Za-z']{3,}")


def words(src, a, b, corr):
    return {w.lower() for w in WORD.findall(" ".join(src.split()[a:b]) + " " + corr)}


def main():
    owner = essay_of()
    members = defaultdict(list)
    for k, e in enumerate(owner):
        members[e].append(k)
    picks = []  # (label, sentence index, edit, type)
    (a, srcs, inputs, outs) = sampled()
    picks += [(f"A-M{n}", *x) for n, x in enumerate(a["MISS"][1], 1) if n not in A_MISS_DONE]
    picks += [(f"A-F{n}", *x) for n, x in enumerate(a["FALSE ALARM"][1], 1) if n in A_FA_SENTENCE]
    for tag, (found, *_) in (("B", sampled(others=True)), ("R", sampled(correct=True))):
        for kind, (_, items) in found.items():
            for n, (k, (s, t, corr), typ) in enumerate(items, 1):
                if tag == "B" and (kind != "MISS" or n in B_MISS_DONE):
                    continue
                far = [j for j in members[owner[k]] if abs(j - k) > 1]
                if words(srcs[k], s, t, corr) & {w.lower() for j in far for w in WORD.findall(srcs[j])}:
                    picks.append((f"{tag}-{kind[0]}{n}", k, (s, t, corr), typ))
    by_essay = defaultdict(list)
    for p in picks:
        by_essay[owner[p[1]]].append(p)
    lines = [f"{len(picks)} items in {len(by_essay)} essays"]
    for e, items in sorted(by_essay.items(), key=lambda x: min(p[1] for p in x[1])):
        here = {p[1] for p in items}
        lines.append(f"\n===== essay {e}")
        for j in members[e]:
            lines.append(f"{'>>' if j in here else '  '} {j}: {inputs[j] if j in here else inputs[j][:160]}")
        for label, k, (s, t, corr), typ in items:
            lines.append(f"   {label} {typ} @{k}: {mark(srcs[k], s, t, corr)[:220]}")
            lines.append(f"      12B: {' '.join(outs[k].split())[:220]}")
    Path("runs/l7-essay-review.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(lines[0], "-> runs/l7-essay-review.txt")


if __name__ == "__main__":
    main()
