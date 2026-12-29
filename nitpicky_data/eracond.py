"""ErAConD (Yuan et al., NAACL 2022; MIT; github.com/yuanxun-yx/eracond, HF xunyuan/eracond): learner-chatbot dialog turns with ERRANT-style edits.

The release has no train/test split: data/1..5 are annotation batches (not CV folds), each dialog N has orig/N.txt (one user turn a line), corr/N.txt
(annotator 0), corr2/N.txt (annotator 1, batches 2 and 3 only) and m2/N.m2 (tokenized, one block per turn). The 4th field of an m2 edit is its level:
1 trivial (punctuation, casing), 2 moderate (apostrophes, abbreviations, slang), 3 significant (agreement, verb form, word confusion, ...).
The paper trains and tests on level 3 only. Batch 4 repeats 12 of batch 3's 14 dialogs: the copy in batch 3 (two annotators) is kept.

Split: by dialog (identical dialogs share a side), 20% test chosen by a hash of the dialog text: no randomness, no dialog on both sides.
U:SPACE edits (extra whitespace; the annotators' tool deletes the token) cannot be written by a text-to-text model, so test_l3.m2 and tgt_l3 leave them out.
Writes data/eracond/{train,test}.jsonl, test.m2 (all levels, level kept in field 4), test_l3.m2 (level 3 only, standard m2) and report.json.

uv run --no-sync python -m nitpicky_data.eracond            (needs the raw files: huggingface_hub snapshot_download("xunyuan/eracond", repo_type="dataset", local_dir="data/eracond/raw"))
uv run --no-sync python -m nitpicky_data.eracond --selftest
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

RAW = Path("data/eracond/raw/data")
OUT = Path("data/eracond")
TEST_SHARE = 20  # percent of dialogs


def detok(tokens):
    s = " ".join(tokens)
    s = re.sub(r" ([,.;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[$]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'m|'re|'ve|'ll|'d)\b", r"\1", s, flags=re.I)
    s = re.sub(r"\b(ca|do|wo|is|are|was|were|does|did|could|should|would|has|have|had) n't", r"\1n't", s, flags=re.I)
    s = re.sub(r'" (.*?) "', r'"\1"', s)
    return s


def read_blocks(path):
    """[(tokens, {annotator: [(start, end, type, correction, level)]})]; an annotator with only a noop line has an empty list."""
    out = []
    for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        s, *edits = block.split("\n")
        ann = {}
        for e in edits:
            span, kind, cor, level, _, who = e[2:].split("|||")
            ann.setdefault(int(who), [])
            if kind != "noop":
                a, b = map(int, span.split())
                ann[int(who)].append((a, b, kind, cor, int(level)))
        out.append((s[2:].split(), ann))
    return out


def apply(tokens, edits):
    """The tokens with the edits applied (right to left, so spans stay valid)."""
    t = list(tokens)
    for a, b, _, cor, _ in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        t[a:b] = cor.split()
    return t


def l3_target(tokens, edits):
    """The paper's training target: only level-3 edits applied (approximate detokenization, flagged by the caller)."""
    return detok(apply(tokens, [e for e in edits if e[4] == 3 and e[2] != "U:SPACE"]))


def dialogs():
    seen = {}
    for batch in "12345":
        for f in sorted((RAW / batch / "orig").glob("*.txt"), key=lambda p: int(p.stem)):
            n = f.stem
            m2 = RAW / batch / "m2" / f"{n}.m2"
            if not m2.exists() or not m2.read_text(encoding="utf-8").strip():
                continue  # one dialog (batch 5, no. 10) has no annotation
            lines = f.read_text(encoding="utf-8").strip().split("\n")
            key = hashlib.sha256(" ".join(" ".join(lines).lower().split()).encode()).hexdigest()
            if key in seen:
                continue  # batch 4 repeat of a batch 3 dialog
            blocks = read_blocks(m2)
            corr = [RAW / batch / d / f"{n}.txt" for d in ("corr", "corr2")]
            cs = [p.read_text(encoding="utf-8").strip().split("\n") for p in corr if p.exists()]
            assert len(lines) == len(blocks) == len(cs[0]), (batch, n)
            seen[key] = (batch, n, lines, blocks, cs)
    return seen


def is_test(key):
    return int(key[:8], 16) % 100 < TEST_SHARE


def build():
    train, test, m2_all, m2_l3 = [], [], [], []
    stats = Counter()
    for key, (batch, n, lines, blocks, cs) in dialogs().items():
        side = test if is_test(key) else train
        stats[f"dialogs_{'test' if side is test else 'train'}"] += 1
        did = key[:12]
        for i, ((tok, ann), src) in enumerate(zip(blocks, lines)):
            e0 = ann.get(0, [])
            row = {"id": f"{did}-{i}", "dialog": did, "batch": int(batch), "src": src, "tgt": cs[0][i], "src_tok": " ".join(tok),
                   "edits": [{"ann": a, "start": s, "end": e, "type": k, "cor": c, "level": lv} for a, es in sorted(ann.items()) for s, e, k, c, lv in es]}
            if len(cs) > 1:
                row["tgt2"] = cs[1][i]
            only3 = all(e[4] == 3 and e[2] != "U:SPACE" for e in e0)
            row["tgt_l3"] = cs[0][i] if only3 else l3_target(tok, e0)
            row["tgt_l3_approx"] = not only3  # built from tokens, detokenized by rule
            row["max_level"] = max((e[4] for e in e0), default=0)
            side.append(row)
            if side is test:
                m2_all.append(block_text(tok, ann, False))
                m2_l3.append(block_text(tok, ann, True))
    return train, test, m2_all, m2_l3, stats


def block_text(tok, ann, l3_only):
    """An m2 block. all levels: the level stays in field 4; level 3 only: other levels dropped, standard REQUIRED field, a noop for emptied annotators."""
    lines = ["S " + " ".join(tok)]
    for who, es in sorted(ann.items()):
        es = [e for e in es if e[4] == 3 and e[2] != "U:SPACE"] if l3_only else es
        if not es:
            lines.append(f"A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||{who}")
        lines += [f"A {a} {b}|||{k}|||{c}|||{'REQUIRED' if l3_only else lv}|||-NONE-|||{who}" for a, b, k, c, lv in es]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    train, test, m2_all, m2_l3, stats = build()
    assert not {r["dialog"] for r in train} & {r["dialog"] for r in test}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (OUT / "test.m2").write_text("\n\n".join(m2_all) + "\n", encoding="utf-8")
    (OUT / "test_l3.m2").write_text("\n\n".join(m2_l3) + "\n", encoding="utf-8")

    def summary(rows):
        ed = Counter((e["level"]) for r in rows for e in r["edits"] if e["ann"] == 0)
        l3 = Counter(e["type"] for r in rows for e in r["edits"] if e["ann"] == 0 and e["level"] == 3 and e["type"] != "U:SPACE")
        return {"turns": len(rows), "dialogs": len({r["dialog"] for r in rows}), "turns_unchanged_by_annotator0": sum(not any(e["ann"] == 0 for e in r["edits"]) for r in rows),
                "turns_with_level3_edit_ann0": sum(any(e["ann"] == 0 and e["level"] == 3 and e["type"] != "U:SPACE" for e in r["edits"]) for r in rows),
                "turns_with_2_annotators": sum("tgt2" in r for r in rows), "ann0_edits_by_level": dict(sorted(ed.items())),
                "ann0_level3_types": dict(l3.most_common(12)), "words_src": sum(len(r["src_tok"].split()) for r in rows)}
    report = {"train": summary(train), "test": summary(test), "test_share_percent": TEST_SHARE,
              "dialogs_total": stats["dialogs_train"] + stats["dialogs_test"]}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def selftest():
    blocks = ["S I has went there", "A 1 2|||R:VERB:SVA|||have|||3|||-NONE-|||0", "A 2 3|||R:VERB:FORM|||gone|||3|||-NONE-|||0"]
    t, e = "I has went there".split(), [(1, 2, "R:VERB:SVA", "have", 3), (2, 3, "R:VERB:FORM", "gone", 3)]
    assert apply(t, e) == "I have gone there".split()
    e2 = e + [(4, 4, "M:PUNCT", ".", 1)]
    assert l3_target(t, e2) == "I have gone there" and apply(t, e2)[-1] == "."
    assert detok("I do n't know , it 's fine !".split()) == "I don't know, it's fine!"
    ann = {0: e2, 1: []}
    assert block_text(t, ann, True) == "S I has went there\nA 1 2|||R:VERB:SVA|||have|||REQUIRED|||-NONE-|||0\nA 2 3|||R:VERB:FORM|||gone|||REQUIRED|||-NONE-|||0\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||1"
    assert "|||1|||-NONE-|||0" in block_text(t, ann, False)
    assert is_test("00000000") and not is_test("ffffffff")
    print("eracond selftest ok")


if __name__ == "__main__":
    main()
