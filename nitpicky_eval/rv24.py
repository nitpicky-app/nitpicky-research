"""Our rewriter against prompted open models on the dev half (report only; nothing is decided here).

  python -m nitpicky_eval.rv24 import DIR NAME ...   DIR/NAME.{first,s14}.dev.jsonl -> runs rv24-NAME.{first,s14,retry1}
  python -m nitpicky_eval.rv24 force DIR NAME        DIR/NAME.sNN.dev.jsonl -> runs rvt-NAME.sNN (imported only, not scored)
  python -m nitpicky_eval.rv24 table DIR NAME ...    the results table (first NAME = the reference, A-mid) -> runs/rv/rv24-table.json

Checks go to their own cache (runs/rv/checks.rvcmp.jsonl, seeded from rvt's) so no other worker's cache file is appended to.
"""
import json
import shutil
import sys
from pathlib import Path

from . import rv

rv.CACHE = rv.RUNS / "checks.rvcmp.jsonl"
if not rv.CACHE.exists() and (rv.RUNS / "checks.rvt.jsonl").exists():
    shutil.copyfile(rv.RUNS / "checks.rvt.jsonl", rv.CACHE)
LENGTHS = ("short", "medium", "long")  # rv_set's strata: 12-24 / 25-49 / 50-90 words


def imp(folder, name):
    for k in ("first", "s14"):
        rv.import_outputs(f"rv24-{name}.{k}", Path(folder) / f"{name}.{k}.dev.jsonl")
    rv.retry1(f"rv24-{name}.first", f"rv24-{name}.retry1", f"rv24-{name}.s14")  # cheap (rewrite.passes); `table` runs the model checks
    print("imported", name, flush=True)


def force(folder, name):
    for path in sorted(Path(folder).glob(f"{name}.s*.dev.jsonl")):
        rv.import_outputs(f"rvt-{name}.{path.name.split('.')[1]}", path)
        print("imported", path.name, flush=True)


def gpu_speed(folder, name):
    """GPU seconds per 100 words of the greedy try (batch 32: throughput, not a laptop latency) and the precision."""
    words = {r["id"]: len(r["text"].split()) for r in rv.rows()}
    got = [json.loads(l) for l in (Path(folder) / f"{name}.first.dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return sum(g["s_gpu"] for g in got) / sum(words[g["id"]] for g in got) * 100, got[0].get("precision", "nf4+lora")


def by(per, field, keys):
    return {k: round(100 * sum(p["usable"] for p in per if p[field] == k) / max(1, sum(p[field] == k for p in per)), 1) for k in keys}


def table(names, folder):
    strata = {r["id"]: r["stratum"] for r in rv.rows()}
    ref = rv.verdicts(f"rv24-{names[0]}.retry1")
    out = []
    for name in names:
        per = rv.verdicts(f"rv24-{name}.retry1")
        for p in per:
            p["stratum"] = strata[p["id"]]
        s, single = rv.summary(per), rv.summary(rv.verdicts(f"rv24-{name}.first"))
        speed, precision = gpu_speed(folder, name)
        row = {"name": name, "precision": precision, "usable_single": round(100 * single["usable"], 1),
               **{k: round(100 * s[k], 1) for k in ("usable", "meaning_fail", "ai_tone", "over_edit_clear", "unchanged", "drift")},
               "mean_changed": round(s["mean_changed"], 3), "by_slice": by(per, "slice", ("needs_work", "already_clear", "fresh")),
               "by_length": by(per, "stratum", LENGTHS), "gpu_s_per_100w": round(speed, 2)}
        if name != names[0]:
            d = rv.decide(per, ref)  # orientation only: this system minus A-mid
            row["vs_ref"] = {"delta": round(100 * d["delta"], 1), "ci": [round(100 * x, 1) for x in d["ci"]], "p": d["mcnemar_p"],
                             "b_c": [d["b_new_only"], d["c_old_only"]]}
        out.append(row)
        print(json.dumps(row), flush=True)
    (rv.RUNS / "rv24-table.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "import":
        for n in a[2:]:
            imp(a[1], n)
    elif a[0] == "force":
        force(a[1], a[2])
    elif a[0] == "table":
        table(a[2:], a[1])
