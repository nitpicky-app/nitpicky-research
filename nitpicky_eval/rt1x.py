"""LG1 + arm T's SE2 split edits + EK1's SPLIT_STOPS, on the whole dev / benchmark sets (the "already known" columns).

EK1's shim machinery (lg1b.step) with base lg1bt and RT1-owned caches; the SE3 / EK1 / LG1b workers' files are not written.
  MC2_NAME=rt1x python -m nitpicky_eval.rt1x prepare | step std|mlm|score|layer [seconds] | finish
"""
import sys
from pathlib import Path

from . import easy_merge as em
from . import lg1b
from . import mc2_score as m2

lg1b.OWN = {k: Path(str(v).replace("lg1b-", "rt1-x-")) for k, v in lg1b.OWN.items()}


def prepare():
    """ek1.prepare's shim files for base lg1bt under the name rt1x."""
    import shutil
    import subprocess
    tag, label0, best, name = "lg1bt", "gector-ft-debertabase-lg1bt-e1", "lg1bt-best", "rt1x"
    label = f"gector-ft-debertabase-{name}-e1"
    link = Path(f"data/job-gector/out/{name}-best")
    if not link.exists():
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link).replace("/", "\\"), str(Path(f"data/job-gector/out/{best}").resolve())], check=True, capture_output=True)
    for src, dst in ((f"runs/consolidate-labels.{tag}.json", f"runs/consolidate-labels.{name}.json"), (f"runs/{label0}.cweb-tune.progress.jsonl", f"runs/{label}.cweb-tune.progress.jsonl")):
        if not Path(dst).exists():
            shutil.copy(src, dst)
    for s in lg1b.EVERYDAY:
        shutil.copy(f"runs/everyday-tags.{s}.{tag}.json", f"runs/everyday-tags.{s}.{name}.json")
        for kind in ("soundalike", "possessive"):
            dst = Path(f"runs/{kind}-cands.everyday-{s}.{name}.hd1.json")
            if not dst.exists():
                shutil.copy(f"runs/{kind}-cands.everyday-{s}.{tag}.hd1.json", dst)
    for b in lg1b.BENCH:
        for ext in ("input.txt", "txt"):
            shutil.copy(f"runs/{label0}.{b}.filtered.{ext}", f"runs/{label}.{b}.filtered.{ext}")
    print("prepared", name)


def step(*a):
    assert m2.NAME == "rt1x", "run with MC2_NAME=rt1x"
    em.SPLIT_STOPS["on"] = True
    lg1b.step(*a)


def finish():
    em.SPLIT_STOPS["on"] = True
    lg1b.finish("RT1XT", "RT1X")
    Path("runs/lg1b-RT1X.json").replace("runs/rt1-X.json")


if __name__ == "__main__":
    {"prepare": prepare, "step": step, "finish": finish}[sys.argv[1]](*sys.argv[2:])
