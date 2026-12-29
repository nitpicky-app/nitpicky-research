"""How people on Stack Exchange use and correct each rare word: the counts behind the speller's "terms" list (G6).

uv run --no-sync python scripts/count_words.py [site ...]     # 2026 dump's site archives, 7 at a time, streamed -> data/mine/words/<site>.json
uv run --no-sync python scripts/count_words.py --list         # the list itself -> data/spell_use.json "terms" (with the words already there)

Per site {word: [posts, writers, kept, respelled]}: posts whose first version has the word in its prose (code, quotes and lists dropped), how many different people wrote
them, and, over later revisions of a post, how often the word stayed and how often it went while a new word within two letters of it came. Only words outside the 5,000
commonest. Posts of the `test` half (mine_mistakes.half) and the sealed posts are skipped, so the half the rules are judged on has no part in the counts.
"""
import html
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = ["."]
OUT = Path("data/mine/words")
# Sites about languages: full of foreign words that English learners write by mistake ("forse", "comparation")
LANGUAGES = set("""chinese conlang ell english esperanto french german italian japanese korean languagelearning latin linguistics literature portuguese rus russian spanish
ukrainian""".split())
WORD = re.compile(r"(?<![\w.@/\\-])[a-zA-Z]{3,24}(?![\w@/\\-]|\.\w)")
ROW = re.compile(r'PostHistoryTypeId="(\d+)" PostId="(\d+)"')
USER = re.compile(r' UserId="(-?\d+)"')


def count(job):
    site, name = job
    from rapidfuzz.distance import OSA
    from nitpicky_data.se3 import SE26, TAR, TEXT
    from nitpicky_data.stackedits import BODY, prose
    from nitpicky_eval.sealed import fresh_posts, post_hash
    from nitpicky_model import spell
    from scripts.mine_mistakes import half
    common = {w for w, _ in spell.Counter(spell.counts()).most_common(5000)} if hasattr(spell, "Counter") else set(sorted(spell.counts(), key=spell.counts().get, reverse=True)[:5000])
    sealed, skip = fresh_posts(), {}
    posts, writers, kept, gone = defaultdict(int), defaultdict(set), defaultdict(int), defaultdict(int)
    last, t0 = {}, time.time()  # post -> its rare words in the newest version read
    p = subprocess.Popen([TAR, "-xOf", str(SE26 / name), "PostHistory.xml"], stdout=subprocess.PIPE)
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace")
        m = ROW.search(line)
        if not m or m.group(1) not in BODY:
            continue
        post = m.group(2)
        if post not in skip:
            skip[post] = half(f"se-{site}-{post}") == "test" or post_hash(site, post) in sealed
        t = None if skip[post] else TEXT.search(line)
        if not t:
            continue
        text = html.unescape(t.group(1))
        every = {w.lower() for w in WORD.findall("\n".join(prose(text)))}
        rare = frozenset(every - common)
        if m.group(1) == "2":
            u = USER.search(line)
            for w in rare:
                posts[w] += 1
                if len(writers[w]) < 20:
                    writers[w].add(u.group(1) if u else post)
        elif post in last:
            for w in last[post]:
                if w in every:
                    kept[w] += 1
                elif any(abs(len(x) - len(w)) < 3 and x[0] == w[0] and OSA.distance(w, x, score_cutoff=2) <= 2 for x in every - last[post]):
                    gone[w] += 1
        last[post] = rare
    if p.wait():
        raise RuntimeError(f"{site}: the archive didn't unpack")
    (OUT / f"{site}.json").write_text(json.dumps({w: [posts[w], len(writers[w]), kept[w], gone[w]] for w in posts if posts[w] > 1 or kept[w]}), encoding="utf-8")
    return site, len(last), round(time.time() - t0)


def learner_fixes():
    """Words the teachers of the FCE and W&I training essays respelled or replaced by another single word ("cutted", "salat")."""
    out = set()
    for p in ("data/everyday/sources/fce/fce/m2/fce.train.gold.bea19.m2", "data/wi_locness/wi+locness/m2/ABC.train.gold.bea19.m2"):
        for line in open(p, encoding="utf-8"):
            if line.startswith("S "):
                words = line[2:].split()
            elif line.startswith("A "):
                span, _, fix = line[2:].split("|||")[:3]
                a, b = map(int, span.split())
                if b - a == 1 and fix.isalpha() and fix.lower() != words[a].lower():
                    out.add(words[a].lower())
    return out


def terms():
    """The words the dictionary lacks that editors meet and leave: 10+ writers, and (respelled + 1) at most 4% of the times an edited post had it ("recieve" 25%, "conda"
    0.4%), the language sites left out. Not a listed misspelling, not one letter from one of the 500 commonest words (the 3,000 commonest when under 100 people wrote it), not
    corrected by a learner's teacher (learner_fixes), and no long word (7+) one letter from a word 100 times as frequent here
    ("listenning"). Words already on the list stay."""
    from nitpicky_model import spell
    total = defaultdict(lambda: [0, 0, 0, 0])
    for f in [f for f in OUT.glob("*.json") if f.stem not in LANGUAGES]:
        for w, v in json.loads(f.read_text(encoding="utf-8")).items():
            total[w] = [a + b for a, b in zip(total[w], v)]
    by_count = sorted(spell.counts(), key=spell.counts().get, reverse=True)
    top, top3, common, bad = set(by_count[:500]), set(by_count[:3000]), set(by_count[:5000]), set(spell.misspellings()) | learner_fixes()
    typo = lambda w, posts: len(w) > 6 and any(spell.known(x) and (x in common or total.get(x, [0])[0] >= 100 * posts) for x in spell.one_edit(w))
    got = {w for w, (posts, writers, kept, gone) in total.items() if writers >= 10 and gone + 1 <= 0.04 * (kept + gone) and not spell.known(w) and w not in bad
           and not spell.one_edit(w) & (top if writers >= 100 else top3) and not typo(w, posts)}
    f = Path("data/spell_use.json")
    d = json.loads(f.read_text(encoding="utf-8"))
    old = set(d["terms"].split())
    f.write_text(json.dumps(d | {"terms": " ".join(sorted(got | old))}), encoding="utf-8")
    print(f"{len(got)} from the counts, {len(old)} before, {len(got | old)} now")


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        sys.exit(terms())
    from nitpicky_data.se3 import SE26, ready_local
    OUT.mkdir(parents=True, exist_ok=True)
    ready = ready_local()[0]
    jobs = [(s, n) for s, n in sorted(ready.items(), key=lambda x: -(SE26 / x[1]).stat().st_size) if (s in sys.argv[1:] or not sys.argv[1:]) and not (OUT / f"{s}.json").exists()]
    with ProcessPoolExecutor(7) as ex:
        for r in ex.map(count, jobs):
            print(*r, flush=True)
