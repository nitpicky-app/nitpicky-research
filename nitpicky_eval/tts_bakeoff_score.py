"""Scores the blind text-to-speech listening test.

    uv run --no-sync python -m nitpicky_eval.tts_bakeoff_score results.json [--key data/tts-bakeoff/key.json] [--timing runs/tts-bakeoff.json]

results.json is what the listening page's "Copy my results" button gives (paste it into a file): a list of
{passage, label, file, rating (1-5), mispronounced}. key.json maps each random file id to its system.
Prints the mean rating per system with a bootstrap 95% interval over the rated passages, how many clips were marked
mispronounced, and the timing table.
"""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def bootstrap_ci(values, n=5000, seed=0, alpha=0.05):
    """Percentile bootstrap interval of the mean."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def score(results, key):
    """{system: {n, mean, lo, hi, mispronounced}} from the pasted results and the key. Clips without a rating are skipped."""
    rows = results["ratings"] if isinstance(results, dict) else results
    ratings, wrong = defaultdict(list), defaultdict(int)
    for r in rows:
        if r["file"] not in key["files"]:
            raise SystemExit(f"file id {r['file']} is not in the key: the listening set was rebuilt after these results were made")
        system = key["files"][r["file"]]["system"]
        if r.get("mispronounced"):
            wrong[system] += 1
        if r.get("rating"):
            ratings[system].append(int(r["rating"]))
    out = {}
    for system in sorted(set(ratings) | set(wrong)):
        v = ratings[system]
        lo, hi = bootstrap_ci(v) if v else (None, None)
        out[system] = dict(n=len(v), mean=statistics.fmean(v) if v else None, lo=lo, hi=hi, mispronounced=wrong[system])
    return out


def timing_table(timing):
    cols = [("cold_start_s", "cold start s"), ("ttfa_passage_s", "TTFA passage s"), ("ttfa_chunk_s", "TTFA chunk s"),
            ("median_rtf", "median RTF"), ("peak_rss_mb", "peak MB"), ("download_mb", "download MB")]
    lines = ["system".ljust(22) + "".join(label.rjust(16) for _, label in cols)]
    for name, s in timing["systems"].items():
        lines.append(name.ljust(22) + "".join((f"{s[k]:.2f}" if s.get(k) is not None else "-").rjust(16) for k, _ in cols))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--key", default=str(ROOT / "data" / "tts-bakeoff" / "key.json"))
    ap.add_argument("--timing", default=str(ROOT / "runs" / "tts-bakeoff.json"))
    a = ap.parse_args()
    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    table = score(json.loads(Path(a.results).read_text(encoding="utf-8")), key)
    print("system".ljust(22) + "rated".rjust(7) + "mean".rjust(8) + "95% interval".rjust(16) + "mispronounced".rjust(15))
    for system, s in sorted(table.items(), key=lambda kv: -(kv[1]["mean"] or 0)):
        ci = f"{s['lo']:.2f} to {s['hi']:.2f}" if s["mean"] is not None else "-"
        print(system.ljust(22) + str(s["n"]).rjust(7) + (f"{s['mean']:.2f}" if s["mean"] is not None else "-").rjust(8) + ci.rjust(16) + str(s["mispronounced"]).rjust(15))
    if Path(a.timing).exists():
        print()
        print(timing_table(json.loads(Path(a.timing).read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
