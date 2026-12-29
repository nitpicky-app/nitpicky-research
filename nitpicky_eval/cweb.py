"""Web-text benchmarks with references re-extracted by today's ERRANT: CWEB (Flachs et al. 2020) and GMEG-wiki (Napoles et al. 2019).

The corpora's own M2 files were tokenized with older spaCy, so hypotheses tokenized by ours wouldn't line up. As gotutiyan does for
BEA-2019 dev, every annotator's corrections are re-annotated against our tokenization of the raw source.

- cweb-test: CWEB-G and CWEB-S test, 6,845 sentences. Final scores only.
- cweb-tune: the last 1,000 sentences of each CWEB dev half, 2,000 in all, for every tuning choice. As in the CWEB paper's own split.
- cweb-train: the other 4,729 dev sentences, less any also in a benchmark, as training pairs (annotator 1's corrections), in data/cweb-train.jsonl.
- gmeg-wiki: GMEG's Wikipedia test set (native formal text, four annotators). Final scores only.
- gmeg-wiki-dev: its dev set, for tuning settings for error-dense writing.


uv run --extra models python -m nitpicky_eval.cweb
"""
import json
from pathlib import Path

from .grammar import NOOP, annotator


def detokenized(path):
    """GMEG ships tokenized text ("United States , MSN"); models see it as typed, and references are built the same way."""
    from nitpicky_data.wi_stage import tidy

    from .baselines import detok
    return [tidy(detok(line)) for line in lines(path)]


CWEB = Path("data/heldout/cweb/data/raw")
GMEG = Path("data/heldout/gmeg/data/test/wiki")
GMEG_DEV = Path("data/heldout/gmeg/data/dev/wiki")
TUNE_PER_HALF = 1000
OUT = {"cweb-test": Path("data/heldout/cweb/cweb-test.m2"), "cweb-tune": Path("data/heldout/cweb/cweb-tune.m2"),
       "gmeg-wiki": Path("data/heldout/gmeg/gmeg-wiki-test.m2"), "gmeg-wiki-dev": Path("data/heldout/gmeg/gmeg-wiki-dev.m2")}
TRAIN = Path("data/cweb-train.jsonl")


def lines(path):
    return [" ".join(line.split()) for line in path.read_text(encoding="utf-8").splitlines()]


def write_m2(sources, refs, out):
    """refs holds one list of corrected sentences per annotator."""
    a = annotator()
    blocks = []
    for k, src in enumerate(sources):
        orig = a.parse(src, True)
        rows = [f"S {' '.join(t.text for t in orig)}"]
        for n, ref in enumerate(refs):
            edits = [] if ref[k] == src else a.annotate(orig, a.parse(ref[k], True))
            rows += [e.to_m2(n) for e in edits] or [NOOP[:-1] + str(n)]
        blocks.append("\n".join(rows))
    out.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8", newline="\n")
    out.with_suffix(".raw.txt").write_text("\n".join(sources) + "\n", encoding="utf-8", newline="\n")
    clean = sum(all("|||noop|||" in r for r in b.split("\n")[1:]) for b in blocks)
    print(f"{out}: {len(blocks)} sentences, {clean} with no edit from any annotator", flush=True)


def cweb(split):
    src, ann1, ann2 = [], [], []
    for half in ("G", "S"):
        src.append(lines(CWEB / f"CWEB-{half}.{split}.source"))
        ann1.append(lines(CWEB / f"CWEB-{half}.{split}.ann1"))
        ann2.append(lines(CWEB / f"CWEB-{half}.{split}.ann2"))
        assert len(src[-1]) == len(ann1[-1]) == len(ann2[-1])
    return src, ann1, ann2


def main():
    src, ann1, ann2 = cweb("test")
    write_m2(src[0] + src[1], [ann1[0] + ann1[1], ann2[0] + ann2[1]], OUT["cweb-test"])
    # Every benchmark file first, so the training rows below are checked against all of them.
    for name, folder in (("gmeg-wiki", GMEG), ("gmeg-wiki-dev", GMEG_DEV)):
        write_m2(detokenized(folder / "source"), [detokenized(folder / f"ref{n}") for n in range(4)], OUT[name])

    src, ann1, ann2 = cweb("dev")
    tune = lambda parts: parts[0][-TUNE_PER_HALF:] + parts[1][-TUNE_PER_HALF:]
    write_m2(tune(src), [tune(ann1), tune(ann2)], OUT["cweb-tune"])
    from nitpicky_data.open_set import key, test_sentences
    held_back = test_sentences()  # websites repeat sentences, so some dev ones also sit in test or tune
    with open(TRAIN, "w", encoding="utf-8", newline="\n") as f:
        rows = dropped = 0
        for half, s, t in zip("GS", src, ann1):
            for k, (source, target) in enumerate(zip(s[:-TUNE_PER_HALF], t[:-TUNE_PER_HALF])):
                if key(source) in held_back or key(target) in held_back:
                    dropped += 1
                    continue
                f.write(json.dumps({"kind": "no_change" if source == target else "cweb", "source": "cweb", "doc": f"cweb-{half}-{k // 20}",
                                    "task": "gec", "input": source, "target": target}, ensure_ascii=False) + "\n")
                rows += 1
    print(f"{TRAIN}: {rows} training pairs, {dropped} dropped as also in a benchmark", flush=True)


if __name__ == "__main__":
    main()
