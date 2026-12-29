"""Scores our own recordings (record_dictation.py) the way dictation_e2e.py scores the Kokoro clips: the Rust `transcribe`, then the clean-up (and the grammar step,
if dictation_e2e.score has one), reported as the four numbers. The real-voice bar (fixed before the first scoring) is measure (d), strict exact against the
corrected reference, at least 85% of the clips; (b) and (c) are shown beside it.

    uv run --no-sync python -m nitpicky_eval.dictation_owner [--clips data/dictation-clips/owner] [--model cohere-nano]    # writes runs/dictation-owner.json
"""
import argparse
import json
import math
from pathlib import Path

from . import dictation_e2e

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "dictation-clips" / "owner"
OUT = ROOT / "runs" / "dictation-owner.json"


def table(r):
    f, n = r["reviewed"], r["reviewed"]["clips"]
    need = math.ceil(dictation_e2e.BAR * n)
    got = f["exactCorrected"][0]
    verdict = "met" if got >= need else f"NOT met (needs {need})"
    return "\n".join([
        f"{r['model']}, {n} clips of your voice",
        f"  (a) speech model word errors      {f['wer']:.2%}",
        f"  (b) clean-up on clips heard right {f['recall'][0]} of {f['recall'][1]}   (of {f['recall'][2]} changed-kind clips; final mark ignored)",
        f"  (c) false changes                 {f['falseChanges'][0]} of {f['falseChanges'][1]}   (must-not-change clips the clean-up altered)",
        f"  (d) strict exact vs corrected     {got} of {n} exact ({got / n:.1%}); the bar is {dictation_e2e.BAR:.1%}: {verdict}",
    ])


def score_folder(folder, models, out):
    """dictation_e2e.score on `folder` (a folder like data/dictation-clips/owner: manifest.json and wavs); writes `out`; returns the results."""
    clips, dictation_e2e.CLIPS = dictation_e2e.CLIPS, Path(folder)
    try:
        results = [dictation_e2e.score(m) for m in models]
    finally:
        dictation_e2e.CLIPS = clips
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps({"clips": str(folder), "results": results}, indent=1, ensure_ascii=False), encoding="utf8")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clips", type=Path, default=CLIPS)
    ap.add_argument("--model", action="append", help="speech model folder in data/onnx/speech (default cohere-nano)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not (a.clips / "manifest.json").exists():
        raise SystemExit(f"No recordings in {a.clips}. Record first: python -m nitpicky_eval.record_dictation")
    for r in score_folder(a.clips, a.model or ["cohere-nano"], a.out):
        print(table(r))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
