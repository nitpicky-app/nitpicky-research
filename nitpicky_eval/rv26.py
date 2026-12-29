"""RV26 slip-reduction round: runs, the non-inferiority verdict, the blind slip judge file and its tally.

  python -m nitpicky_eval.rv26 push-data              private dataset your-name/nitpicky-rv26 (code, ReST inputs, dev half, A-mid's
                                                     adapter, probe rows, and C's file once built); a new version if it exists
  python -m nitpicky_eval.rv26 push rest|train [MIN]  start kernel your-name/nitpicky-rv26-<phase> (train: MIN training minutes cap)
  python -m nitpicky_eval.rv26 push-verify            dataset your-name/nitpicky-rv26-verify (candidates, check models, calibration pairs)
  python -m nitpicky_eval.rv26 push-verify-kernel     kernel your-name/nitpicky-rv26-verifier (meaning/style checks, ranking, RV25d's Gemma 31B verifier)
  python -m nitpicky_eval.rv26 status rest|verifier|train
  python -m nitpicky_eval.rv26 fetch rest|verifier|train  outputs -> data/rv/rv26/{out,verify-out,train-out}
  python -m nitpicky_eval.rv26 verdict                import + score C26 and AmidT4 (T4 decodes), rule (1) -> runs/rv/rv26-verdict.json
  python -m nitpicky_eval.rv26 judge-build            data/rv/rv26-real.json + map, from C26's one-retry outputs (seed 26)
  python -m nitpicky_eval.rv26 tally ANS.json ...     rule (2) -> runs/rv/rv26-slips.json
"""
import json
import math
import random
import shutil
import sys
from pathlib import Path

from . import rv, rvt  # noqa: F401  (rvt registers nothing we need; imported for imp)

rv.CACHE = rv.RUNS / "checks.rv26.jsonl"  # its own cache, seeded from rvt's, so no two workers append to one file
if not rv.CACHE.exists() and (rv.RUNS / "checks.rvt.jsonl").exists():
    shutil.copyfile(rv.RUNS / "checks.rvt.jsonl", rv.CACHE)

ROOT = Path(__file__).resolve().parent.parent
WORK = Path("data/rv/rv26")
DATASET = "your-name/nitpicky-rv26"
SLUG = "your-name/nitpicky-rv26-{}"
ADAPTER = Path("data/models/rv23-adapters/Qwen3.5-2B-rv12-adapter")
NEW, OLD = "C26", "AmidT4"  # run names: rvt-C26.*, rvt-AmidT4.* (rvt-Amid.* is RV23's GPU decode)
JUDGE_FILE, JUDGE_MAP, JUDGE_DIR = Path("data/rv/rv26-real.json"), Path("data/rv/rv26-real-map.json"), Path("data/rv/rv26-judge")
NONINFERIOR = -0.02
SLIP_MARGIN = 0.05


def launch(*args):
    from training.launch_push import launch as k
    return k(*args)


def push_data():
    from nitpicky_data.rv_train import read, write
    folder = ROOT / "data/job-push/rv26-data"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for code in ("remote_llm.py", "run_state.py", "remote_rvtrain.py", "dpo_core.py"):
        shutil.copy(ROOT / "training" / code, folder)
    shutil.copy(ROOT / "data/rv/rv26_rest_inputs.jsonl", folder / "rest_inputs.jsonl")
    shutil.copy(ROOT / "data/rv/dev.jsonl", folder)  # the dev half only; the test half never leaves the test machine
    train = ROOT / "data/rv/train"
    write(folder / "probe.train.jsonl", random.Random(26).sample(read(train / "rv12.train.jsonl"), 1920))  # 60 steps of 32
    shutil.copy(train / "rv12.dev.jsonl", folder / "probe.dev.jsonl")
    for split in ("train", "dev"):
        if (train / f"rv26c.{split}.jsonl").exists():
            shutil.copy(train / f"rv26c.{split}.jsonl", folder)
    shutil.copytree(ROOT / ADAPTER, folder / ADAPTER.name)
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky rv26", "id": DATASET, "licenses": [{"name": "other"}]}),
                                                  encoding="utf-8")
    exists = launch("datasets", "status", DATASET) == 0
    if exists:
        return launch("datasets", "version", "-p", str(folder), "-m", "rv26", "--dir-mode", "tar", "-q")
    return launch("datasets", "create", "-p", str(folder), "--dir-mode", "tar", "-q")


def push(phase, minutes="560"):
    slug = SLUG.format(phase)
    folder = ROOT / "data/job-push" / slug.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    script = (ROOT / "training/job_rv26.py").read_text(encoding="utf-8")
    (folder / "job_rv26.py").write_text(script.replace("__PHASE__", phase).replace("__MINUTES__", minutes), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": slug, "title": slug.split("/")[1], "code_file": "job_rv26.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    return launch("kernels", "push", "-p", str(folder))


def push_verify():
    """Gate checks on the GPU + RV25d's verifier over the ReST candidates: dataset your-name/nitpicky-rv26-verify (candidates with
    sentences and grammar_added in a random input order, seed 26; rw1's NLI and style models; calibration pairs = A-mid dev pairs the GPU flagged + 60 it did not, with its scores) and kernel nitpicky-rv26-verify."""
    from nitpicky_data.rv26_rest import CANDS
    from nitpicky_data.rv_train import read, write
    from .rv25b import dev_pairs
    folder = ROOT / "data/job-push/rv26-verify-data"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    items = read(CANDS)
    random.Random(26).shuffle(items)
    write(folder / "cands.jsonl", items)
    shutil.copytree(ROOT / "data/models/rw1/DeBERTa-v3-base-mnli-fever-anli", folder / "nli")
    shutil.copytree(ROOT / "data/models/rw1/styledistance", folder / "style")
    p_gpu = {r["id"]: r["p_changed"] for r in read("data/rv/rv25d/out/rv25d.outputs.jsonl")}
    pairs = dev_pairs()
    flagged = [p for p in pairs if p_gpu[p["id"]] > 0.0331]
    calm = random.Random(26).sample([p for p in pairs if p_gpu[p["id"]] <= 0.0331], 60)
    write(folder / "calib.jsonl", [{**p, "p_gpu": p_gpu[p["id"]]} for p in flagged + calm])
    shutil.copy(ROOT / "training/job_rv25c.py", folder)
    meta = {"title": "nitpicky rv26 verify", "id": "your-name/nitpicky-rv26-verify", "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    print(len(items), "inputs,", sum(len(i["cands"]) for i in items), "candidates;", len(flagged) + len(calm), "calibration pairs")
    if launch("datasets", "status", meta["id"]) == 0:
        return launch("datasets", "version", "-p", str(folder), "-m", "rv26", "--dir-mode", "tar", "-q")
    return launch("datasets", "create", "-p", str(folder), "--dir-mode", "tar", "-q")


def push_verify_kernel():
    slug = SLUG.format("verifier")  # "nitpicky-rv26-verify" is the dataset; the same kernel slug gave 409 Conflict
    folder = ROOT / "data/job-push" / slug.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "training/job_rv26_verify.py", folder)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": slug, "title": slug.split("/")[1], "code_file": "job_rv26_verify.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["your-name/nitpicky-rv26-verify"], "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    return launch("kernels", "push", "-p", str(folder))


def fetch(phase):
    out = ROOT / WORK / {"rest": "out", "train": "train-out", "verifier": "verify-out"}[phase]
    out.mkdir(parents=True, exist_ok=True)
    code = launch("kernels", "output", SLUG.format(phase), "-p", str(out))
    if phase == "train":  # rename so rvt's import gives rvt-C26.* / rvt-AmidT4.*
        for p in out.glob("*.dev.jsonl"):
            for a, b in (("C.", f"{NEW}."), ("Amid.", f"{OLD}.")):
                if p.name.startswith(a):
                    p.replace(out / (b + p.name[len(a):]))
    return code


def by(per, key, field="usable"):
    groups = {}
    for p in per:
        groups.setdefault(key(p), []).append(p[field])
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(groups.items())}


def verdict():
    folder = WORK / "train-out"
    for name in (NEW, OLD):
        rvt.imp(folder, name)
    strata = {r["id"]: r["stratum"] for r in rv.rows()}
    out = {}
    for system in ("retry1", "first"):
        new, old = rv.verdicts(f"rvt-{NEW}.{system}"), rv.verdicts(f"rvt-{OLD}.{system}")
        d = rv.decide(new, old)
        d["pass_noninferior"] = bool(d["delta"] >= NONINFERIOR - 1e-9 and all(d["guards"].values()))
        for tag, per in (("new", new), ("old", old)):
            s = rv.summary(per)
            d[tag].update({k: s[k] for k in ("mean_changed", "unchanged", "unchanged_clear", "drift")},
                          usable_by_slice=by(per, lambda p: p["slice"]), usable_by_stratum=by(per, lambda p: strata[p["id"]]),
                          changed_by_slice=by(per, lambda p: p["slice"], "changed"))
        out[system] = d
    out["rule1_pass"] = out["retry1"]["pass_noninferior"]
    (rv.RUNS / "rv26-verdict.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def judge_build():
    from . import rv25
    rv25.real_build(run=f"rvt-{NEW}.retry1", seed=26, judge_file=JUDGE_FILE, judge_map=JUDGE_MAP, judge_dir=JUDGE_DIR)


def one_sided_lower(x1, n1, x2, n2):
    """Pooled two-proportion z-test, H1: p1 < p2. Returns (z, p)."""
    pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    z = (x2 / n2 - x1 / n1) / se if se else 0.0
    return z, 0.5 * math.erfc(z / math.sqrt(2))


def tally(paths):
    from . import rv25
    amap = json.loads(JUDGE_MAP.read_text(encoding="utf-8"))
    labels, judges, void, split = rv25.agreed(paths, amap)
    base = json.loads(Path("runs/rv/rv25-real.json").read_text(encoding="utf-8"))  # A-mid: 63 of 278
    x2, n2 = base["slips"], base["labelled"]
    rows = {r["id"]: r for r in rv.rows()}
    per = {p["id"]: p for p in json.loads((rv.RUNS / f"rvt-{NEW}.retry1.dev.score.json").read_text(encoding="utf-8"))["per"]}
    items = [{"slip": v == "changed", "slice": amap["items"][q]["slice"], "stratum": rows[amap["items"][q]["passage"]]["stratum"],
              "changed": per[amap["items"][q]["passage"]]["changed"]} for q, v in labels.items()]
    x1, n1 = sum(i["slip"] for i in items), len(items)
    z, p = one_sided_lower(x1, n1, x2, n2) if n1 else (0.0, 1.0)
    band = lambda c: "<15%" if c < 0.15 else "15-25%" if c < 0.25 else "25-35%" if c < 0.35 else "35-50%" if c < 0.5 else ">50%"
    report = {"judges": len(judges), "void": void, "labelled": n1, "disagreed": split, "slips": x1, "slip_rate": x1 / max(1, n1),
              "amid_slips": x2, "amid_labelled": n2, "amid_rate": x2 / n2, "points_below": 100 * (x2 / n2 - x1 / max(1, n1)),
              "z": z, "p_one_sided": p,
              "by_slice": by(items, lambda i: i["slice"], "slip"), "by_stratum": by(items, lambda i: i["stratum"], "slip"),
              "by_change": by(items, lambda i: band(i["changed"]), "slip"), "mean_changed": sum(i["changed"] for i in items) / max(1, n1)}
    report["rule2_pass"] = bool(len(judges) >= 2 and n1 and report["slip_rate"] <= x2 / n2 - SLIP_MARGIN + 1e-9 and p < 0.05)
    verdict_file = rv.RUNS / "rv26-verdict.json"
    if verdict_file.exists():
        report["rule1_pass"] = json.loads(verdict_file.read_text(encoding="utf-8"))["rule1_pass"]
        report["adopt_C"] = bool(report["rule1_pass"] and report["rule2_pass"])
    (rv.RUNS / "rv26-slips.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def test():
    z, p = one_sided_lower(40, 280, 63, 278)  # 14.3% vs 22.7%
    assert 0.004 < p < 0.006 and z > 2.5, (z, p)
    assert one_sided_lower(63, 278, 63, 278)[1] == 0.5
    assert one_sided_lower(70, 278, 63, 278)[1] > 0.5
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "push-data":
        sys.exit(push_data())
    elif cmd == "push":
        sys.exit(push(a[1], *a[2:3]))
    elif cmd == "push-verify":
        sys.exit(push_verify())
    elif cmd == "push-verify-kernel":
        sys.exit(push_verify_kernel())
    elif cmd == "status":
        sys.exit(launch("kernels", "status", SLUG.format(a[1])))
    elif cmd == "fetch":
        sys.exit(fetch(a[1]))
    elif cmd == "verdict":
        verdict()
    elif cmd == "judge-build":
        judge_build()
    elif cmd == "tally":
        tally(a[1:])
    elif cmd == "test":
        test()
    else:
        raise SystemExit(__doc__)
