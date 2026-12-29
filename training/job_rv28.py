"""RV28 on one GPU: runs training/remote_rvtrain.py (copied in the private dataset your-name/nitpicky-rv28 with its data) in
fp16 compute (FP16=1; T4 has no bf16) on the 4-bit NF4 base: trains R28 on rv28.train.jsonl for ONE epoch (checkpoints at 50% and 100%,
dev loss picks), then decodes RV1 dev as "clearer" (R28.{first,s14}.dev.jsonl) and RV28 dev under its own instruction and as "clearer"
(R28.{ins,clr}.{first,s14}.rv28.jsonl), all at `Change: mid`. nitpicky_eval/rv28.py fills in __MINUTES__ (the training-minutes guard).
"""
import glob
import os
import shutil
import subprocess
import sys
import time

TRAIN_MINUTES = "__MINUTES__"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "bitsandbytes"], check=False)
DATA = os.path.dirname(glob.glob("/input/**/remote_rvtrain.py", recursive=True)[0])
WORK = "/output"
for name in os.listdir(DATA):
    src = os.path.join(DATA, name)
    if os.path.isfile(src):
        shutil.copy(src, WORK)
os.rename(f"{WORK}/remote_rvtrain.py", f"{WORK}/generate.py")
env = {**os.environ, "TASK": "rewrite", "MODELS": "Qwen/Qwen3.5-2B", "FP16": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "CUDA_VISIBLE_DEVICES": "0", "TRAINS": "rv28", "PASSES": "1", "SAVE_EVALS": "1", "MAX_TRAIN_MINUTES": TRAIN_MINUTES,
       "GENS": "R28=Qwen3.5-2B-rv28-adapter:mid:first+s14", "GENS28": "R28=Qwen3.5-2B-rv28-adapter:mid:first+s14"}
began = time.time()
subprocess.run([sys.executable, "generate.py"], cwd=WORK, stdout=open(f"{WORK}/train.log", "a"), stderr=subprocess.STDOUT, env=env)
print("".join(open(f"{WORK}/train.log", encoding="utf-8", errors="replace").readlines()[-80:]), flush=True)
print(f"DONE in {(time.time() - began) / 3600:.2f} h; files:", sorted(os.listdir(WORK)), flush=True)
