"""Score a system output file against a gold M2 file and write a JSON report.

uv run python -m nitpicky_eval --ref gold.m2 --hyp output.txt
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from .grammar import annotate, read_m2, score, tokenize
from .voice import voice_metrics


def read_lines(path):
    with open(path, encoding="utf-8-sig") as f:
        return [line.rstrip("\n") for line in f]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nitpicky_eval", description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True, type=Path, help="gold M2 file")
    ap.add_argument("--hyp", required=True, type=Path, help="system output, one sentence per line")
    ap.add_argument("--out", type=Path, help="report path (default: runs/<hyp name>.json)")
    ap.add_argument("--tokenized", action="store_true", help="the output is already space-tokenized")
    ap.add_argument("--input", type=Path, help="the raw text the model received, one sentence per line, "
                                               "if it wasn't the gold tokens; used for voice metrics")
    ap.add_argument("--detector", help="Hugging Face detector model (needs: uv sync --extra models)")
    ap.add_argument("--ai-label", help="the detector label meaning AI-written")
    args = ap.parse_args(argv)
    if bool(args.detector) != bool(args.ai_label):
        ap.error("--detector and --ai-label must be given together")

    srcs, clean = read_m2(args.ref)
    hyps = read_lines(args.hyp)
    inputs = read_lines(args.input) if args.input else None
    for path, lines in ((args.hyp, hyps), (args.input, inputs or srcs)):
        if len(lines) != len(srcs):
            ap.error(f"{path} has {len(lines)} lines but {args.ref} has {len(srcs)} sentences")

    out = args.out or Path("runs") / f"{args.hyp.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    hyp_m2 = out.with_suffix(".m2")
    tokens = annotate(srcs, hyps, hyp_m2, args.tokenized, inputs)
    # With --input, compare what the model received with what it returned, both tokenized the same way.
    voice_pair = ([tokenize(t) for t in inputs], [tokenize(t) for t in hyps]) if inputs else (srcs, tokens)

    report = {
        "ref": args.ref.as_posix(),
        "hyp": args.hyp.as_posix(),
        "sentences": len(srcs),
        "versions": {p: version(p) for p in ("errant", "spacy", "en-core-web-sm")},
        "correction": score(hyp_m2, args.ref, "-cs"),
        "detection": score(hyp_m2, args.ref, "-ds"),
        "voice": voice_metrics(*voice_pair, clean),
    }
    if args.detector:
        from .detector import detector_shift
        before, after = (inputs, hyps) if inputs else (srcs, tokens)
        report["ai_detector"] = detector_shift(before, after, args.detector, args.ai_label)

    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
