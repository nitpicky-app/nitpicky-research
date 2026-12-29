"""Times and renders Kyutai Pocket TTS (the ungated "without voice cloning" weights, a built-in voice) on CPU.
Usage (scratch venv): python tts_bakeoff_pocket.py <hf_home> <pieces.json> <raw_dir> <out.json> [voice=jane] [threads=4]"""
import json, os, sys, time
hf_home, pieces_file, raw_dir, out_file = sys.argv[1:5]
voice = sys.argv[5] if len(sys.argv) > 5 else "jane"
threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
os.environ["HF_HOME"] = hf_home
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"  # never send a login: the gated repo must fail and the ungated one must work on its own
import psutil, numpy as np, soundfile as sf, torch
torch.set_num_threads(threads)
proc = psutil.Process()
since_start = lambda: time.time() - proc.create_time()
from pocket_tts import TTSModel

passages = json.load(open(pieces_file, encoding="utf-8"))
model = TTSModel.load_model(language="english")  # tries kyutai/pocket-tts (gated), falls back to pocket-tts-without-voice-cloning
state = model.get_state_for_audio_prompt(voice)
load_s = since_start()
sr = model.sample_rate

def run(text):
    """(audio float32 array, time to first chunk, total time)"""
    t0 = time.perf_counter(); first = None; chunks = []
    for c in model.generate_audio_stream(state, text):
        if first is None: first = time.perf_counter() - t0
        chunks.append(c.detach().cpu().numpy().reshape(-1))
    return np.concatenate(chunks), first, time.perf_counter() - t0

audio, first_s, _ = run(passages[0]["text"])
cold_start_s = since_start()  # process start to the first audio chunk of passage 1
run("A short warm-up sentence for the voice.")

os.makedirs(raw_dir, exist_ok=True)
rows = []
for p in passages:
    _, chunk_first, _ = run(p["chunk"])
    audio, ttfa, total = run(p["text"])
    sf.write(os.path.join(raw_dir, p["id"] + ".wav"), audio, sr, subtype="FLOAT")
    audio_s = len(audio) / sr
    rows.append(dict(id=p["id"], audio_s=audio_s, gen_total_s=total, rtf=total / audio_s, ttfa_passage_s=ttfa, ttfa_chunk_s=chunk_first, chunk_audio_s=None))
    print(p["id"], f"{audio_s:.2f}s audio rtf {total/audio_s:.3f} ttfa {ttfa:.3f} chunk {chunk_first:.3f}", flush=True)
peak = psutil.Process().memory_info().peak_wset / 2**20
json.dump(dict(system="pocket-tts", voice=voice, threads=threads, sample_rate=sr, load_s=load_s, cold_start_s=cold_start_s, cold_first_chunk_s=first_s, peak_rss_mb=peak, passages=rows), open(out_file, "w"), indent=1)
print("done cold", round(cold_start_s, 2), "peak MB", round(peak))
