"""Objective side check for the TTS bake-off: transcribes every clip with the local Parakeet model and reports the word error rate against the passage text.
It hears intelligibility, not naturalness, and numbers/abbreviations cost it unfairly ("$12.50" vs "twelve dollars and fifty cents").
Needs ffmpeg. Usage (project env, from the repo root): PYTHONPATH=. uv run --no-sync python scripts/tts_bakeoff_asr.py   -> runs/tts-bakeoff-asr.json"""
import json, statistics
from collections import defaultdict
import subprocess
from pathlib import Path
import numpy as np
from nitpicky_eval.dictation_bakeoff import BACKENDS, wer

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "data" / "tts-bakeoff"
key = json.loads((B / "key.json").read_text(encoding="utf-8"))["files"]
text = {json.loads(l)["id"]: json.loads(l)["text"] for l in (ROOT / "eval_sets" / "tts-passages.jsonl").read_text(encoding="utf-8").splitlines()}
transcribe = BACKENDS["parakeet-tdt-v3"](4)
rows = defaultdict(dict)
for fid, v in key.items():
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(B / "audio" / f"{fid}.wav"), "-ar", "16000", "-ac", "1", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    hyp = transcribe(np.frombuffer(pcm, dtype=np.float32))
    rows[v["system"]][v["passage"]] = dict(wer=wer(text[v["passage"]], hyp), heard=hyp)
out = {s: dict(mean_wer=statistics.fmean(r["wer"] for r in ps.values()), passages=ps) for s, ps in rows.items()}
(ROOT / "runs" / "tts-bakeoff-asr.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for s, o in out.items():
    print(s.ljust(14), f"{o['mean_wer']:.3f}", " ".join(f"{p}:{r['wer']:.2f}" for p, r in sorted(o["passages"].items())))
