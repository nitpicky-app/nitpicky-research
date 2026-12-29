"""Unattended, resumable runner for the "All models, same tests" table, the other models' part only (our four rows wait for the meaning guards).

Every job is skipped when its result file exists and resumes from its progress file otherwise, so the runner can be started again after a crash, a reboot or a
killed session. Jobs run one after another (the test machine is shared); the state is the files themselves, a line per job goes to runs/allmodels-logs/runner.log.
A sealed blind-v5 scoring is written to its .done file the moment it is made, so a rerun never scores a system twice.

Start it detached, so it outlives the session (Windows):
    powershell -Command "Start-Process -WindowStyle Hidden -FilePath uv -ArgumentList 'run','--no-sync','python','-m','nitpicky_eval.all_models_runner' -WorkingDirectory (Get-Location)"
Look: runs/allmodels-logs/runner.log, then `uv run --no-sync python -m nitpicky_eval.all_models_runner status`.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

LOG = Path("runs/allmodels-logs/runner.log")
OTHERS = ("gector-2024", "gector-deberta-large", "gector-roberta-large", "gector-xlnet-large", "gec-t5-large-clang8", "coedit-large")
SETS = ("conll14", "voice", "casual", "gmeg-wiki", "cweb-test", "bea19-dev")


def jobs():
    """(label, done?, command after `python -m nitpicky_eval.`) in the order they run."""
    out = []
    for m in OTHERS:
        for b in SETS:
            out.append((f"{m} {b}", Path(f"runs/{m}.{b}.json").exists(), f"baselines --model {m} --benchmark {b}"))
    for m in OTHERS:
        out.append((f"{m} bea19-test zip", Path(f"runs/{m}.raw.bea19-test.zip").exists(), f"bea_test --model {m} --raw"))
    for m in OTHERS:
        out.append((f"{m} blind v5", Path(f"runs/blind-data5.all-{m}.done").exists(), f"all_models blind {m}"))
    out.append(("speed", Path("runs/all-models-speed.json").exists(), "all_models speed"))  # last: the machine is as quiet as it gets once the runs are done
    return out


def log(line):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {line}\n")


def status():
    for label, done, _ in jobs():
        print(("done   " if done else "TO DO  ") + label)


def wait_for_others():
    """The model runs started by hand (worker.sh chains) write the same progress files: start after they end."""
    import psutil
    mine = os.getpid()
    while True:
        busy = [p.pid for p in psutil.process_iter(["cmdline"]) if p.pid != mine and " ".join(p.info["cmdline"] or []).find("nitpicky_eval.baselines") >= 0
                or " ".join(p.info["cmdline"] or []).find("nitpicky_eval.bea_test") >= 0 and p.pid != mine]
        if not busy:
            return
        time.sleep(60)


def main():
    if sys.argv[1:] == ["status"]:
        return status()
    wait_for_others()
    env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    for attempt in range(3):  # a job that dies (reboot, memory) gets two more tries, resuming from its progress file
        todo = [(l, c) for l, d, c in jobs() if not d]
        if not todo:
            break
        for label, cmd in todo:
            log(f"start {label}")
            code = subprocess.run([sys.executable, "-m", "nitpicky_eval." + cmd.split(" ")[0], *cmd.split(" ")[1:]], env=env,
                                  stdout=open(f"runs/allmodels-logs/run-{label.replace(' ', '_')}.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT).returncode
            log(f"{'ok' if code == 0 else 'FAILED ' + str(code)} {label}")
    for cmd in ("table", "card"):  # the numbers into runs/all-models-table.json and the card's table (cells without a result say "running")
        subprocess.run([sys.executable, "-m", "nitpicky_eval.all_models", cmd], env=env, stdout=open("runs/allmodels-logs/run-table.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
    log("runner finished: " + ", ".join(l for l, d, _ in jobs() if not d) if any(not d for _, d, _ in jobs()) else "runner finished: everything done")


if __name__ == "__main__":
    main()
