"""Labelled rows for the missing-word gap detector (is a word missing right after this word?).

Rows come from MC2's files (data/mc2/rows.{s1,s1.casual,dev,dev.casual}.jsonl, nothing new is generated). Output rows are
{"text": the corrupted input, "slips": [[start, end] of the word before each gap], "ignore": [[start, end], ...], "source"},
the shape training/job_gapdetect.py reads (RWD1's trainer plus `ignore`: words whose label is -100).
Rules: a non-comma deletion puts a 1 on the word before the gap; a comma deletion, or a gap not preceded by a word and one
space, puts -100 on that word; swap rows keep all-0 labels; a row whose insert count differs from its deletion count is dropped.

uv run python -m nitpicky_data.mc8 selftest
uv run python -m nitpicky_data.mc8 build      (-> data/mc8/{train,dev}.jsonl, meta.json)
"""
import difflib
import json
import re
import sys
from pathlib import Path

MC2 = Path("data/mc2")
OUT = Path("data/mc8")
TOKS = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
WORDS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")  # the trainer's LETTERS: where a label sits


def label_row(row):
    """(slips, ignore, 'ok') or (None, None, reason) for a MC2 row: word spans of the input that precede a gap."""
    text, target = row["input"], row["target"]
    a, b = list(TOKS.finditer(text)), list(TOKS.finditer(target))
    ops = difflib.SequenceMatcher(None, [m.group().lower() for m in a], [m.group().lower() for m in b], autojunk=False).get_opcodes()
    ins = [(i1, j2 - j1, b[j1].group()) for tag, i1, _, j1, j2 in ops if tag == "insert"]
    inserts = [(i1, word) for i1, n, word in ins if n == 1]
    if len(inserts) != len(ins) or len(inserts) != sum(o["op"] == "delete" for o in row["ops"]):
        return None, None, "insert count"
    slips, ignore = [], []
    for i1, word in inserts:
        if i1 == 0:
            return None, None, "start"
        left = a[i1 - 1]
        if not WORDS.fullmatch(left.group()):
            continue  # a gap after punctuation: no word to carry the label
        one_space = text[left.end():a[i1].start()] == " " if i1 < len(a) else False
        (slips if word != "," and one_space else ignore).append([left.start(), left.end()])
    return slips, ignore, "ok"


def rows_from(files):
    out, dropped = [], {}
    for f in files:
        for line in open(MC2 / f, encoding="utf-8"):
            r = json.loads(line)
            slips, ignore, why = label_row(r)
            if slips is None:
                dropped[why] = dropped.get(why, 0) + 1
                continue
            out.append({"text": r["input"], "slips": slips, "ignore": ignore, "source": r["source"]})
    return out, dropped


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, files in (("train", ("rows.s1.jsonl", "rows.s1.casual.jsonl")), ("dev", ("rows.dev.jsonl", "rows.dev.casual.jsonl"))):
        rows, dropped = rows_from(files)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        meta[name] = {"rows": len(rows), "dropped": dropped, "positive words": sum(len(r["slips"]) for r in rows),
                      "ignored words": sum(len(r["ignore"]) for r in rows), "rows with a positive": sum(bool(r["slips"]) for r in rows),
                      "words": sum(len(WORDS.findall(r["text"])) for r in rows)}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


def selftest():
    row = lambda inp, tgt, ops: {"input": inp, "target": tgt, "ops": [{"op": o} for o in ops]}
    s, i, w = label_row(row("I went to store.", "I went to the store.", ["delete"]))
    assert (s, i, w) == ([[7, 9]], [], "ok"), (s, i, w)  # the 1 sits on "to"
    s, i, _ = label_row(row("Yes I think so.", "Yes, I think so.", ["delete"]))
    assert (s, i) == ([], [[0, 3]]), (s, i)  # a comma: -100
    s, i, _ = label_row(row("Its a dog.", "It's a dog.", ["swap"]))
    assert (s, i) == ([], []), (s, i)  # a swap: all 0
    s, i, _ = label_row(row("He said, going home.", "He said, was going home.", ["delete"]))
    assert (s, i) == ([], []), (s, i)  # after punctuation: no word carries it, nothing to ignore
    assert label_row(row("A b.", "A b c d.", ["delete"]))[2] == "insert count"
    s, i, _ = label_row(row("Is it ok", "Is it ok", []))
    assert (s, i) == ([], [])
    print("mc8 selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "build": build}[sys.argv[1]]()
