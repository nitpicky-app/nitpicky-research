"""Real copyedits of everyday writing from Stack Exchange edit histories (PostHistory.xml, 2024-03-31 dump, CC BY-SA; see DATA_LICENSES.md).

Asked for: the browser model misses easy slips (sound-alikes, run-ons) that native writers make in casual text, and our
corrected data is learner essays, web text and Wikipedia. Stack Exchange keeps every revision of every post, and many edits are other
users fixing typos, capitals, apostrophes and punctuation in ordinary prose.

For each post, consecutive body revisions (initial, edit, rollback) are compared. Markdown is reduced to prose (code, links, quotes,
lists and headings removed), paragraphs and then sentences are aligned, and each changed block of sentences becomes a pair, so a run-on
split into two sentences is kept as one pair. A pair is kept only if it passes nitpicky_data.wiked.usable: 8-50 words, 1-3 words
changed, no content-word swaps, no changed names or numbers, no British/American respellings, no new unknown words. Benchmark
sentences are left out. Each pair records whether someone other than the author made the edit (by_other) and whether the edit
comment says it fixes the writing (says_fix): together, the cleaner subset.

uv run --extra models python -m nitpicky_data.stackedits
"""
import html
import json
import random
import re
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

from .open_set import key, test_sentences
from .rewrite_set import SENTENCE_BREAK
from .wiked import usable

ROOT = Path("data/stackexchange")
OUT = Path("data/stack-edits.jsonl")
BODY = {"2", "5", "8"}  # initial body, edited body, rollback
# An edit comment that says it fixes the writing, as opposed to adding to it.
SAYS_FIX = re.compile(r"typo|grammar|spelling|spelt|punctuat|capitali[sz]|proofread|copy ?edit|fix|correct|wording|language|english", re.I)


def prose(markdown):
    """Paragraphs of plain prose from a post's Markdown; code, quotes, lists, headings and tables are dropped."""
    text = re.sub(r"```.*?```", "\n\n", markdown, flags=re.S)
    paras = []
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = para.split("\n")
        if any(l.startswith(("    ", "\t", ">", "#", "|", "- ", "* ", "+ ")) or re.match(r"\d+\. ", l) for l in lines):
            continue
        para = " ".join(l.strip() for l in lines)
        para = re.sub(r"!\[[^\]]*\]\([^)]*\)|`[^`]*`|<[^>]+>", " ", para)
        para = re.sub(r"\[([^\]]+)\]\([^)]*\)|\[([^\]]+)\]\[[^\]]*\]", lambda m: m.group(1) or m.group(2), para)
        para = re.sub(r"https?://\S+", " ", para)
        para = html.unescape(re.sub(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1", r"\2", para))
        para = " ".join(para.split())
        if para:
            paras.append(para)
    return paras


def changed_pairs(old, new):
    """(before, after) for each changed block of sentences between two versions of a post."""
    a, b = prose(old), prose(new)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "replace" or i2 - i1 != j2 - j1:
            continue
        for pa, pb in zip(a[i1:i2], b[j1:j2]):
            sa, sb = SENTENCE_BREAK.split(pa), SENTENCE_BREAK.split(pb)
            for t, x1, x2, y1, y2 in SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
                if t == "replace" and x2 - x1 <= 2 and y2 - y1 <= 2:
                    yield " ".join(sa[x1:x2]), " ".join(sb[y1:y2])


def site_pairs(path, held_back, seen):
    site, last, owner, out = path.name.split(".")[0], {}, {}, []
    for _, row in ET.iterparse(path):
        if row.tag != "row":
            continue
        if row.get("PostHistoryTypeId") in BODY and row.get("Text"):
            post, text = row.get("PostId"), row.get("Text")
            if row.get("PostHistoryTypeId") == "2":
                owner[post] = row.get("UserId")
            if post in last:
                for src, tgt in changed_pairs(last[post], text):
                    k = key(src)
                    if src != tgt and k not in seen and k not in held_back and key(tgt) not in held_back and usable(src, tgt):
                        seen.add(k)
                        out.append({"kind": "stackedit", "source": f"stackexchange-{site}", "doc": f"se-{site}-{post}", "task": "gec",
                                    "input": src, "target": tgt, "comment": (row.get("Comment") or "")[:120],
                                    # Someone else's edit, or one whose comment says it's a fix: the stricter, cleaner subset.
                                    "by_other": row.get("UserId") != owner.get(post), "says_fix": bool(SAYS_FIX.search(row.get("Comment") or ""))})
            last[post] = text
        row.clear()
    return out


def main(root=ROOT, out=OUT, sites=()):
    """Extract pairs from root/*.PostHistory.xml (or only `sites`, or root/<site>/<site>.PostHistory.xml) into out."""
    held_back, seen, rows = test_sentences(), set(), []
    paths = [p for s in sites for p in (root / f"{s}.PostHistory.xml", root / s / f"{s}.PostHistory.xml") if p.exists()]
    if not sites:
        paths = sorted(root.glob("*.PostHistory.xml"))
    for path in paths:
        found = site_pairs(path, held_back, seen)
        rows += found
        print(f"{path.name}: {len(found)} pairs", flush=True)
    random.Random(13).shuffle(rows)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} pairs -> {out}", flush=True)


if __name__ == "__main__":
    # python -m nitpicky_data.stackedits [root out site ...]
    import sys
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]) if len(sys.argv) > 2 else main()
