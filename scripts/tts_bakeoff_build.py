"""Builds the blind listening set from the raw renders: loudness-matched WAVs with random names, key.json, listen.html, runs/tts-bakeoff.json.
Usage (scratch venv): python scripts/tts_bakeoff_build.py   (run from the repo root, after scripts/tts_bakeoff_run.sh)"""
import json, random, secrets, statistics
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "data" / "tts-bakeoff"
SYSTEMS = ["kokoro-q8", "kokoro-fp16", "kokoro-fp32", "pocket-tts", "chatterbox"]
PARTS = {"kokoro-q8": "kokoro-q8", "kokoro-fp16": "kokoro-fp16", "kokoro-fp32": "kokoro-fp32", "pocket-tts": "pocket-tts", "chatterbox": "chatterbox"}
TARGET_DB = -23.0   # RMS of the speech frames, dBFS
SIL_DB = -50.0      # frames quieter than this don't count as speech
EDGE_DB = -45.0     # silence at the start and end is trimmed, then fixed pads are added so a long lead-in doesn't read as a delay
rng = random.Random(20261212)

def frames_db(x, sr, ms=20):
    n = int(sr * ms / 1000); k = len(x) // n
    f = x[: k * n].reshape(k, n)
    return 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)

def prepare(x, sr):
    db = frames_db(x, sr); n = int(sr * 0.02)
    loud = np.where(db > EDGE_DB)[0]
    x = x[loud[0] * n: (loud[-1] + 1) * n] if len(loud) else x
    x = np.concatenate([np.zeros(int(sr * 0.15), np.float32), x, np.zeros(int(sr * 0.30), np.float32)])
    speech = frames_db(x, sr) > SIL_DB
    cur = 10 * np.log10(np.mean(np.repeat(10 ** (frames_db(x, sr)[speech] / 10), 1)) + 1e-12)
    gain = 10 ** ((TARGET_DB - cur) / 20)
    peak = float(np.max(np.abs(x)) * gain)
    return (x * gain).astype(np.float32), dict(gain_db=20 * np.log10(gain), peak=peak)

pieces = json.loads((B / "pieces.json").read_text(encoding="utf-8"))
def load_runs(s):
    """Every full run of a system, as (timing json, raw audio dir)."""
    found = [(ROOT / "runs" / f"tts-parts{t}" / f"{PARTS[s]}.json", B / f"raw{t}" / s) for t in ["", "-run1", "-run2", "-run3"]]
    return [(json.loads(j.read_text(encoding="utf-8")), raw) for j, raw in found if j.exists()]
# Other programs use this machine too, so each system is run up to three times and the run with the lower median real-time factor is kept (both are in the summary).
runs = {s: load_runs(s) for s in SYSTEMS}
mrtf = lambda r: statistics.median(x["rtf"] for x in r["passages"])
best = {s: min(runs[s], key=lambda jr: mrtf(jr[0])) for s in SYSTEMS}
parts = {s: best[s][0] for s in SYSTEMS}
raw_dir = {s: best[s][1] for s in SYSTEMS}

# ---- audio, key, page data
(B / "audio").mkdir(exist_ok=True)
for old in (B / "audio").glob("*.wav"): old.unlink()
files, by_passage = {}, {}
for p in pieces:
    ids = []
    for s in SYSTEMS:
        x, sr = sf.read(raw_dir[s] / f"{p['id']}.wav", dtype="float32")
        assert sr == 24000, (s, sr)
        x = x if x.ndim == 1 else x[:, 0]
        broken = not np.isfinite(x).all()   # Kokoro fp16 on CPU returns NaN for some sentences: kept as a silent clip and flagged in the key
        y, info = (np.zeros(int(sr * 1.5), np.float32), dict(gain_db=0.0, peak=0.0)) if broken else prepare(x, sr)
        fid = secrets.token_hex(5)
        sf.write(B / "audio" / f"{fid}.wav", y, sr, subtype="PCM_16")
        files[fid] = dict(system=s, passage=p["id"], duration_s=round(len(y) / sr, 2), nan_output=broken, **{k: round(float(v), 2) for k, v in info.items()})
        ids.append(fid)
    rng.shuffle(ids)  # the order on the page, labelled A to E
    by_passage[p["id"]] = ids
info = {s: dict(voice=parts[s]["voice"]) for s in SYSTEMS}
(B / "key.json").write_text(json.dumps(dict(note="Do not open this before you have rated everything.", files=files, systems=info), indent=1), encoding="utf-8")

# ---- timing summary
mb = lambda *paths: round(sum(Path(p).stat().st_size for p in paths) / 2**20, 1)
K, C = B / "models" / "kokoro", B / "models" / "chatterbox" / "onnx"
kokoro_rest = [K / "config.json", K / "tokenizer.json", K / "tokenizer_config.json", B / "node" / "node_modules" / "kokoro-js" / "voices" / "af_heart.bin"]
DOWNLOAD_MB = {  # what a product would ship for the voice model itself, not the runtime (kokoro-js, torch, onnxruntime)
    "kokoro-q8": mb(K / "onnx" / "model_quantized.onnx", *kokoro_rest), "kokoro-fp16": mb(K / "onnx" / "model_fp16.onnx", *kokoro_rest),
    "kokoro-fp32": mb(K / "onnx" / "model.onnx", *kokoro_rest),
    "pocket-tts": mb(*[f for f in (B / "hf-cache" / "hub" / "models--kyutai--pocket-tts-without-voice-cloning" / "blobs").iterdir()]),
    "chatterbox": mb(*[C / f for f in ["language_model_q4.onnx", "language_model_q4.onnx_data", "embed_tokens_q4.onnx", "embed_tokens_q4.onnx_data",
                                       "conditional_decoder_quantized.onnx", "conditional_decoder_quantized.onnx_data"]], B / "models" / "chatterbox" / "tokenizer.json", B / "chatterbox-conds-q8.npz")}
med = lambda xs: statistics.median(xs)
summary = {}
for s in SYSTEMS:
    r = parts[s]; ps = r["passages"]
    summary[s] = dict(voice=r["voice"], threads=r["threads"], load_s=r["load_s"], cold_start_s=r["cold_start_s"], peak_rss_mb=r["peak_rss_mb"],
                      download_mb=DOWNLOAD_MB.get(s), median_rtf=med([x["rtf"] for x in ps]),
                      ttfa_passage_s=med([x["ttfa_passage_s"] for x in ps]), ttfa_chunk_s=med([x["ttfa_chunk_s"] for x in ps]),
                      all_runs_median_rtf=[mrtf(r) for r, _ in runs[s]], passages=ps)
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / "runs" / "tts-bakeoff.json").write_text(json.dumps(dict(
    machine="32 GB DDR5 RAM and an Intel Core Ultra 9 285H, CPU only", threads=4,
    definitions=dict(
        cold_start_s="process start to the first audio of passage 1 (model load included, model files already on disk)",
        ttfa_passage_s="median over passages: request to first audio when the whole passage is handed over, each system's natural way (Kokoro, Chatterbox: first sentence done; Pocket TTS: first streamed chunk)",
        ttfa_chunk_s="median over passages: request to the finished audio of a first clause of 8 words or fewer",
        median_rtf="median over passages of generation seconds / audio seconds (whole passage)",
        peak_rss_mb="peak working set of the process"),
    systems=summary), indent=1), encoding="utf-8")

# ---- listening page
passages = [dict(id=p["id"], text=p["text"], clips=by_passage[p["id"]]) for p in pieces]
html = (Path(__file__).with_name("tts_bakeoff_page.html")).read_text(encoding="utf-8").replace("/*PASSAGES*/[]", json.dumps(passages, ensure_ascii=False))
(B / "listen.html").write_text(html, encoding="utf-8")
print("built", len(files), "clips")
