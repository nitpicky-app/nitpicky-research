"""Which of the G14 step-2 spelling rules to keep: each variant scored on unseen WikEd typos and on GitHub Typo Corpus prose
typos, in parallel over all CPU cores.
  sure / right:  share of typos with one sure fix, and how often that fix is the human's
  offered:       share of typos where the human's word was the sure fix or in the list

uv run --extra models python -m nitpicky_eval.spell_variants
"""
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

VARIANTS = {"no new rules": (False, 5, False), "common-word rule, all lengths": (True, 1, False), "common-word rule, 5+ letters": (True, 5, False),
            "first-letter rule, doubled allowed": (False, 5, True), "both (5+ letters, doubled allowed)": (True, 5, True)}


def cases():
    from nitpicky_data.wiked import clean

    from .github_typo import CORPUS, PROSE_FILES, prose
    from .spellcheck import typos
    pairs = []
    with open("data/wiked/extracted/wiked.tok.err", encoding="utf-8", errors="replace") as e, \
         open("data/wiked/extracted/wiked.tok.cor", encoding="utf-8", errors="replace") as c:
        for n, (x, y) in enumerate(zip(e, c)):
            if n >= 6_300_000:
                break
            if n >= 6_000_000 and x != y:
                pairs.append((clean(x), clean(y)))
    github = []
    with gzip.open(CORPUS, "rt", encoding="utf-8") as f:
        for line in f:
            for ed in json.loads(line)["edits"]:
                if ed.get("is_typo") and ed["src"].get("lang") == "eng" and PROSE_FILES.search(ed["src"]["path"]):
                    a, b = prose(ed["src"]["text"]), prose(ed["tgt"]["text"])
                    if a and b:
                        github.append((a, b))
    return {"WikEd": list(typos(pairs)), "GitHub": list(typos(github))}


def score(job):
    """(variant, set, [sure, right, offered, n]) for one chunk of cases."""
    import nitpicky_model.spell as sp
    variant, name, chunk = job
    sp.COMMON_RULE, sp.COMMON_MIN_LEN, sp.FIRST_LETTER_RULE = VARIANTS[variant]
    t = [0, 0, 0, len(chunk)]
    for old, new, left, right in chunk:
        found = sp.candidates(old, left, right)
        if found and found["sure"]:
            t[0] += 1
            t[1] += found["words"][0] == new
        t[2] += bool(found and new in found["words"])
    return variant, name, t


def main():
    sets = cases()
    jobs = [(v, name, cs[i:i + 500]) for v in VARIANTS for name, cs in sets.items() for i in range(0, len(cs), 500)]
    totals = {}
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for variant, name, t in pool.map(score, jobs):
            acc = totals.setdefault((variant, name), [0, 0, 0, 0])
            for k in range(4):
                acc[k] += t[k]
    for v in VARIANTS:
        line = f"{v:<36}"
        for name in sets:
            s, r, o, n = totals[(v, name)]
            line += f" | {name}: sure {s / n:.1%} right {r / max(s, 1):.1%} offered {o / n:.1%}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
