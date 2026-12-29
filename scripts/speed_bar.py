"""The accuracy bar for the speed estimate (GPU and speed plan).

Windows only, on an idle computer. For 2, 4 and 8 logical processors (process affinity, inherited by the children) it runs

  1. the desktop app's speed test (`nitpicky-app --speed-bench 4`, the child the app runs itself; median of 3),
  2. the release engine CLI over everyday dev texts, one step a text, seconds a sentence by step (median) for Light, Standard
     and Thorough,

then asks extension/lib/speed.ts `estimate` (app "desktop") what it would show for that machine and compares. The bar: every
estimate >= measured x 0.98 (never faster than measured) and <= measured x 2. Prints a table, writes runs/speed-bar.json, exits 1
when the bar fails. Fix the formula (speed.ts) under TDD if it fails, never this bar.

  python scripts/speed_bar.py [--texts 150] [--cpus 2,4,8]
"""
import argparse, ctypes, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "desktop/target/release/nitpicky-app.exe"
CLI = ROOT / "desktop/target/release/nitpicky-engine-cli.exe"
FOLDER = ROOT / "data/app-grammar-2026-12-11"
MODELS = [("light", FOLDER / "light", None), ("standard", FOLDER / "standard", None), ("thorough", FOLDER / "standard", "thorough")]
REF = json.loads((ROOT / "extension/lib/speed-reference.json").read_text(encoding="utf-8"))
THREADS = 4  # the app's GRAMMAR_THREADS: its checks and its speed test both use it


def load_percent(samples=6):
    """System CPU load (Win32_Processor), several one-second samples: [numbers]."""
    ps = f"1..{samples} | ForEach-Object {{ (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; Start-Sleep -Seconds 1 }}"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
    return [float(x) for x in out]


def idle_load():
    """Wait (up to ~2 min) for the mean load to be under 10 %; returns the samples of the last try."""
    for _ in range(8):
        s = load_percent()
        if statistics.mean(s) < 10:
            break
        time.sleep(10)
    return s


def bench():
    runs = []
    for _ in range(3):
        runs.append(json.loads(subprocess.run([str(EXE), "--speed-bench", str(THREADS)], capture_output=True, text=True, check=True).stdout))
    return {k: statistics.median(r[k] for r in runs) for k in ("single", "multi", "memGbps")}


def seconds_per_sentence(folder, tier, steps):
    out = Path(tempfile.mkdtemp()) / "out.json"
    cmd = [str(CLI), "check", str(folder), str(steps), str(out)] + ([tier] if tier else [])
    subprocess.run(cmd, check=True, env={**os.environ, "NITPICKY_STEP_SECONDS": "1"}, capture_output=True)
    return statistics.median(r["seconds"] for r in json.loads(out.read_text(encoding="utf-8")))


def estimates(jobs):
    """speed.ts `estimate` for each job {model, bench, threads}, through node (it runs .ts as it is)."""
    js = """
import { estimate } from %s;
const ref = %s, jobs = JSON.parse(await new Response(process.stdin).text());
console.log(JSON.stringify(jobs.map(j => estimate(j.model, "compute", "desktop", ref, j.bench, { ...ref.machine, threads: j.threads }))));
""" % (json.dumps((ROOT / "extension/lib/speed.ts").as_uri()), json.dumps(REF))
    out = subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(jobs), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", type=int, default=150)
    ap.add_argument("--cpus", default="2,4,8")
    a = ap.parse_args()
    texts = [p[0] for p in json.loads((ROOT / "runs/mc2-std.EK1E0.dev.json").read_text(encoding="utf-8"))[: a.texts]]
    steps = Path(tempfile.mkdtemp()) / "steps.json"
    steps.write_text(json.dumps([{"op": "check", "text": t} for t in texts]), encoding="utf-8")

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    rows, jobs = [], []
    for n in (int(x) for x in a.cpus.split(",")):
        if not k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), (1 << n) - 1):
            sys.exit("could not set the processor affinity")
        load = idle_load()
        b = bench()
        for model, folder, tier in MODELS:
            load_m = idle_load() if model != "light" else load
            measured = seconds_per_sentence(folder, tier, steps)
            rows.append({"cpus": n, "model": model, "measured": round(measured, 4), "load": load_m, "bench": b})
            jobs.append({"model": model, "bench": b, "threads": n})
            print(f"  {n} cpus {model}: measured {measured:.4f} s (load {statistics.mean(load_m):.1f} %)", flush=True)
    ok = True
    print("\ncpus  model     measured  estimate  ratio  rough  bar")
    for r, e in zip(rows, estimates(jobs)):
        r["estimate"], r["rough"] = e["seconds"], e["rough"]
        r["ratio"] = round(e["seconds"] / r["measured"], 2)
        r["pass"] = 0.98 <= r["ratio"] <= 2
        ok &= r["pass"]
        print(f"{r['cpus']:>4}  {r['model']:<9} {r['measured']:>8.4f}  {r['estimate']:>8.4f}  {r['ratio']:>5.2f}  {str(r['rough']):<5}  {'pass' if r['pass'] else 'FAIL'}")
    (ROOT / "runs/speed-bar.json").write_text(json.dumps({"texts": len(texts), "rows": rows, "pass": ok}, indent=1), encoding="utf-8")
    print("\nbar:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
