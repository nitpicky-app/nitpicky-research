"""REALEC (Russian Error-Annotated Learner English Corpus) as sentence pairs, split by essay.

Source: realec.org, the manually annotated exam essays of 2014-2019 (brat collections /exam/Exam2014..Exam2019), CC BY-SA 4.0 as the
site states. The 2020 essays were tagged by a neural network and are left out. Download: see data/realec/README.source.txt.

brat files: "T<n>\t<Type> <start> <end>\t<text>" spans, "#<n>\tAnnotatorNotes T<n>\t<fix>" notes, "A<n>\tDelete T<n>" attributes.
Only a span with a note or a Delete changes the text; POS tags (NN1, PRP...) and error tags without a fix change nothing. A sentence is
dropped when two different fixes overlap in it, when a fix crosses a sentence end, or when a span's text doesn't match the essay.

    PYTHONUTF8=1 uv run --no-sync python -m nitpicky_data.realec build|more
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path("data/realec")
RAW = ROOT / "raw" / "x"
YEARS = ("Exam2014", "Exam2015", "Exam2016", "Exam2017", "Exam2019")
# Not grammar fixes: annotators' suggestions and notes, a machine's suggestions, register and discourse rewrites, missing content.
SKIP = {"suggestion", "note", "heptabot_suggestion", "Inappropriate_register", "Coherence", "Discourse", "Absence_explanation"}


def sentences(txt):
    """(start, end) of each sentence: lines, then a split after . ! ? followed by space."""
    out = []
    for line in re.finditer(r"[^\n]+", txt):
        start = line.start()
        for piece in re.split(r"(?<=[.!?])\s+(?=\S)", line.group()):
            begin = txt.index(piece, start) if piece else start
            if piece.strip():
                out.append((begin, begin + len(piece)))
            start = begin + len(piece)
    return out


def _edits(txt, ann):
    """Fixes as (start, end, replacement), and the character ranges that must not be used."""
    spans, notes, deletes, bad = {}, {}, set(), []
    for line in ann.splitlines():
        parts = line.split("\t")
        if line.startswith("T") and len(parts) >= 3:
            kind_offsets = parts[1].split(" ", 1)
            if len(kind_offsets) < 2 or ";" in kind_offsets[1]:  # a broken-up span: keep out of the data
                nums = [int(n) for n in re.findall(r"\d+", kind_offsets[-1])]
                if nums:
                    bad.append((min(nums), max(nums)))
                continue
            if re.fullmatch(r"[A-Z0-9]+", kind_offsets[0]) or kind_offsets[0] in SKIP:  # POS tags carry lemma notes
                continue
            s, e = (int(n) for n in kind_offsets[1].split())
            spans[parts[0]] = (s, e, parts[2])
        elif line.startswith("#") and len(parts) >= 3 and parts[1].startswith("AnnotatorNotes "):
            if not parts[2].startswith("lemma ="):  # a part-of-speech note, also under tags the POS pattern misses (n't in the older folders)
                notes[parts[1].split(" ", 1)[1]] = parts[2]
        elif line.startswith("A") and len(parts) >= 2:
            words = parts[1].split()
            if len(words) == 2 and words[0] == "Delete":
                deletes.add(words[1])
    edits = set()
    for tid, (s, e, text) in spans.items():
        if tid not in deletes and tid not in notes:
            continue
        if txt[s:e] != text:
            bad.append((s, e))
            continue
        edits.add((s, e, "" if tid in deletes else notes[tid]))
    edits = sorted(edits)
    for i, a in enumerate(edits):
        for b in edits[i + 1:]:
            if b[0] < a[1] and a[0] < b[1]:
                bad += [(a[0], a[1]), (b[0], b[1])]
    return edits, bad


def parse_essay(txt, ann):
    """[(source sentence, corrected sentence)] for every usable sentence, unchanged ones included."""
    edits, bad = _edits(txt, ann)
    pairs = []
    sents = sentences(txt)
    for s, e in sents:
        if any(bs < e and s < be for bs, be in bad):
            continue
        inside = [x for x in edits if s <= x[0] and x[1] <= e]
        if any(x[0] < e and s < x[1] and x not in inside for x in edits):  # a fix crossing this sentence's ends
            continue
        out, pos = [], s
        for es, ee, rep in inside:
            rep = re.sub(r"\s+([.,;:!?)])", r"\1", rep.strip())
            if es == s and txt[s].isupper() and rep[:1].islower():
                rep = rep[0].upper() + rep[1:]
            before, after = txt[es - 1:es] if es else "", txt[ee:ee + 1]
            # a fix at a word boundary must not glue two words: "idea, that" with ", " deleted is "idea that"
            if before.isalnum() and (rep[:1].isalnum() or not rep) and not txt[es:es + 1].isalnum():
                rep = " " + rep
            if after.isalnum() and rep[-1:].isalnum() and not txt[ee - 1:ee].isalnum():
                rep += " "
            out += [txt[pos:es], rep]
            pos = ee
        out.append(txt[pos:e])
        pairs.append((" ".join(txt[s:e].split()), " ".join("".join(out).split())))
    return pairs


def essay_split(essay_id):
    """80 / 10 / 10 by a stable hash of the essay id."""
    n = int(hashlib.md5(essay_id.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if n < 80 else "dev" if n < 90 else "test"


def build():
    from nitpicky_eval import grammar

    rows = {"train": [], "dev": [], "test": []}
    for year in YEARS:
        for txt_path in sorted((RAW / year).rglob("*.txt")):
            ann_path = txt_path.with_suffix(".ann")
            if not ann_path.exists():
                continue
            essay = txt_path.relative_to(RAW).with_suffix("").as_posix()
            txt = open(txt_path, encoding="utf-8", newline="").read()
            for src, tgt in parse_essay(txt, open(ann_path, encoding="utf-8", newline="").read()):
                rows[essay_split(essay)].append({"src": "realec", "essay": essay, "text": src, "target": tgt})
    for split, items in rows.items():
        with open(ROOT / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
        changed = sum(r["text"] != r["target"] for r in items)
        print(split, len(items), "sentences,", changed, "changed,", len({r["essay"] for r in items}), "essays")
    dev = rows["dev"]
    grammar.annotate([grammar.tokenize(r["text"]) for r in dev], [r["target"] for r in dev], ROOT / "dev.m2")


# Labels of REALEC's own corrector (heptabot: built on JFLEG, CoNLL-2014 and BEA-2019); an essay with any of them may hold its fixes.
MACHINE = {"gram", "vocab", "punct", "orth", "disc"}


def by_people(ann):
    """True when the essay has error marks and none is the corrector's."""
    kinds = {k for k in re.findall(r"^T\d+\t(\S+) ", ann, re.M) if not re.fullmatch(r"[A-Z0-9]+", k)}
    return bool(kinds) and not kinds & MACHINE


REMARK = re.compile(r'\bOR\b|/|\.\.\.|…|,,|\(s\)|better:|delete "|\b(?:colloquial\w*|rephrase|reword|unclear|smth|sth)\b|\?(?=.*\w)', re.I)


def is_comment(src, tgt):
    """The teacher wrote a remark or two choices where a fix goes ('Why "however"?', "OR speaking ability"): no writer's sentence. A question
    mark counts only inside the sentence."""
    found = lambda t: len([m for m in REMARK.findall(t) if m != "or" and m != "Or"])
    return found(tgt) > found(src) or len(tgt.split()) > 1.6 * len(src.split()) + 3


def words(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def build_more():
    """The folders build() missed (data/realec/raw2). more.jsonl: sentence pairs people marked; more-text.jsonl: every
    other new essay sentence, for our own 12B to correct. An essay sharing a sentence of 8+ words with dev or test is left out whole."""
    read = lambda name: [json.loads(l) for l in open(ROOT / f"{name}.jsonl", encoding="utf-8")]
    held = {words(t) for r in read("dev") + read("test") for t in (r["text"], r["target"])}
    long_held, seen = {h for h in held if len(h.split()) >= 8}, held | {words(r["text"]) for r in read("train")}
    pairs, plain = {}, {}
    for txt_path in sorted((ROOT / "raw2" / "x").rglob("*.txt")):
        txt = open(txt_path, encoding="utf-8", newline="", errors="replace").read()
        own = [" ".join(txt[s:e].split()) for s, e in sentences(txt)]
        if any(words(t) in long_held for t in own):
            continue
        ann_path, essay = txt_path.with_suffix(".ann"), txt_path.relative_to(ROOT / "raw2" / "x").with_suffix("").as_posix()
        ann = open(ann_path, encoding="utf-8", newline="", errors="replace").read() if ann_path.exists() else ""
        if by_people(ann):
            for src, tgt in parse_essay(txt, ann):
                if words(src) and words(src) not in seen and not is_comment(src, tgt):
                    pairs.setdefault(words(src), {"src": "realec", "essay": essay, "text": src, "target": tgt})
        for t in own:
            if 4 <= len(t.split()) <= 60 and words(t) not in seen:
                plain.setdefault(words(t), {"src": "realec", "essay": essay, "text": t})
    for name, rows in (("more", list(pairs.values())), ("more-text", [r for k, r in plain.items() if k not in pairs])):
        with open(ROOT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows), "sentences,", sum(r["text"] != r.get("target", r["text"]) for r in rows), "changed")


if __name__ == "__main__" and sys.argv[1:] in (["build"], ["more"]):
    build() if sys.argv[1] == "build" else build_more()
