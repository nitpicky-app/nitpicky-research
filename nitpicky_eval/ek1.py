"""easy_merge.SPLIT_STOPS on, two arms scored by the pass rule (LG1's, Bonferroni p < 0.05 / 2). DEV SETS ONLY.

E0 = Standard (SE2 main, ref) + the fix; E1 = the LG1 stack + the fix. Same tagger outputs and heads as the reference / LG1 (shim files under the arm's name, as lg1b.shim);
only easy_kind differs. MC2_NAME=ek1e0 or ek1e1 selects the arm (mc2_score's arm machinery), shared caches are this job's own copies (runs/ek1-*.json).

  prepare e0|e1      shim files          step std|mlm|score|layer [seconds]      finish e0|e1
"""
import shutil
import sys
from pathlib import Path

from . import easy_merge as em
from . import lg1, mc9
from . import lg1b
from . import mc2_score as m2

P_BAR = 0.05 / 2
BASE = {"e0": ("se2", "gector-ft-debertabase-se2-e1", "debertabase-se2-best"), "e1": ("lg1", "gector-ft-debertabase-lg1-e1", "lg1-best")}
lg1b.OWN = {k: Path(str(v).replace("lg1b-", "ek1-")) for k, v in lg1b.OWN.items()}
lg1b.P_BAR = P_BAR


def prepare(which):
    tag, label0, best = BASE[which]
    name = "ek1" + which
    label = f"gector-ft-debertabase-{name}-e1"
    link = Path(f"data/job-gector/out/{name}-best")
    if not link.exists():
        import subprocess
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link).replace("/", "\\"), str(Path(f"data/job-gector/out/{best}").resolve())], check=True, capture_output=True)
    lab = Path(f"runs/consolidate-labels.{name}.json")
    if not lab.exists():
        shutil.copy(f"runs/consolidate-labels.{tag}.json", lab)  # a copy, not a link: the arm may save labels, the source must not change
    stub = Path(f"runs/{label}.cweb-tune.progress.jsonl")
    if not stub.exists():
        shutil.copy(f"runs/{label0}.cweb-tune.progress.jsonl", stub)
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
    em.SPLIT_STOPS["on"] = True
    assert m2.NAME in ("ek1e0", "ek1e1"), "run with MC2_NAME=ek1e0|ek1e1"
    lg1b.step(*a)


def finish(which):
    em.SPLIT_STOPS["on"] = True
    arm = "EK1" + which.upper()
    out = lg1b.finish(arm + "T", "EK1" + which.upper())  # lg1b.finish writes runs/lg1b-<label>.json: moved to this job's own name
    Path(f"runs/lg1b-EK1{which.upper()}.json").replace(f"runs/ek1-{which.upper()}.json")


if __name__ == "__main__":
    {"prepare": prepare, "step": step, "finish": finish}[sys.argv[1]](*sys.argv[2:])
