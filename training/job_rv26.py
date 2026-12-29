"""RV26 on two GPUs: runs training/remote_rvtrain.py (copied in the private dataset your-name/nitpicky-rv26 with its
data and A-mid's adapter) in fp16 compute (FP16=1; T4 has no bf16) on the 4-bit NF4 base. nitpicky_eval/rv26.py fills in PHASE:
  rest   ReST samples from A-mid ("Change: mid", k=6) on the 6,000 inputs, one shard per T4; first a 60-step fp16 training probe on
         GPU 1 (fp16 path works, T4 speed for the long run)
  train  on GPU 0 only: A-mid's dev decodes (greedy + seed 14), candidate C trained on rv26c.train.jsonl, C's dev decodes
Outputs and per-process logs go to /output.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

PHASE = "__PHASE__"
TRAIN_MINUTES = "__MINUTES__"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "bitsandbytes"], check=False)
DATA = os.path.dirname(glob.glob("/input/**/remote_rvtrain.py", recursive=True)[0])
WORK = "/output"
for name in os.listdir(DATA):
    src = os.path.join(DATA, name)
    if os.path.isfile(src):
        shutil.copy(src, WORK)
os.rename(f"{WORK}/remote_rvtrain.py", f"{WORK}/generate.py")
ADAPTER = glob.glob(f"{DATA}/**/adapter_config.json", recursive=True)
ADAPTER = [os.path.dirname(a) for a in ADAPTER if "rv12-adapter" in a][0]
BASE = {"TASK": "rewrite", "MODELS": "Qwen/Qwen3.5-2B", "FP16": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def start(gpu, log, **env):
    print(f"GPU {gpu}: {env}", flush=True)
    return subprocess.Popen([sys.executable, "generate.py"], cwd=WORK, stdout=open(f"{WORK}/{log}", "a"), stderr=subprocess.STDOUT,
                            env={**os.environ, **BASE, "CUDA_VISIBLE_DEVICES": str(gpu), **env})


def tail(log, n=40):
    print(f"==== {log}", flush=True)
    print("".join(open(f"{WORK}/{log}", encoding="utf-8", errors="replace").readlines()[-n:]), flush=True)


began = time.time()
if PHASE == "rest":
    deadline = str(began + 9.5 * 3600)  # the session's 12 h, less the probe, setup and saving the outputs
    rest = lambda i: dict(REST=f"Amid={ADAPTER}:mid:rest_inputs.jsonl+6", REST_SHARD=f"{i}/2", REST_DEADLINE=deadline)
    a = start(0, "rest0.log", **rest(0))
    probe = start(1, "probe.log", TRAINS="probe", PASSES="1", MAX_TRAIN_MINUTES="600")
    probe.wait()
    b = start(1, "rest1.log", **rest(1))
    a.wait(), b.wait()
    for log in ("probe.log", "rest0.log", "rest1.log"):
        tail(log)
elif PHASE == "train":
    gens = f"Amid={ADAPTER}:mid:first+s14,C=Qwen3.5-2B-rv26c-adapter:mid:first+s14"
    job = start(0, "train.log", TRAINS="rv26c", PASSES="4", MAX_TRAIN_MINUTES=TRAIN_MINUTES, GENS=gens)
    job.wait()
    tail("train.log", 80)
print(f"DONE in {(time.time() - began) / 3600:.2f} h; files:", sorted(os.listdir(WORK)), flush=True)
