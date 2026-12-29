"""Times and renders Resemble Chatterbox Turbo (ONNX, one precision) on CPU with onnxruntime.
The ONNX repo ships no voice, so the speaker comes from a reference clip rendered by a synthetic voice (never a real person).
Steps (scratch venv):
  python tts_bakeoff_chatterbox.py conds <models_dir> <reference.wav> <conds.npz> <dtype>      # once: encode the reference voice
  python tts_bakeoff_chatterbox.py run <models_dir> <conds.npz> <pieces.json> <raw_dir> <out.json> <dtype> [threads=4] [sample=1]"""
import json, os, sys, time
import numpy as np, onnxruntime as ort, psutil, soundfile as sf
from tokenizers import Tokenizer

START, STOP, SILENCE, SR, HEADS, HEAD_DIM = 6561, 6562, 4299, 24000, 16, 64
SUFFIX = {"fp32": "", "fp16": "_fp16", "q8": "_quantized", "q4": "_q4", "q4f16": "_q4f16"}

def session(models, name, dtype, threads):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
    return ort.InferenceSession(f"{models}/onnx/{name}{SUFFIX[dtype]}.onnx", o, providers=["CPUExecutionProvider"])

def punc_norm(text):  # the same cleanup the reference implementation does before tokenizing
    text = text[:1].upper() + text[1:]
    text = " ".join(text.split())
    for a, b in [("…", ", "), (":", ","), ("—", "-"), ("–", "-"), (" ,", ","), ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'")]:
        text = text.replace(a, b)
    text = text.rstrip(" ")
    return text if text.endswith((".", "!", "?", "-", ",")) else text + "."

def penalize(scores, seen, penalty):
    s = scores[0, seen]
    scores[0, seen] = np.where(s < 0, s * penalty, s / penalty)
    return scores

def pick(logits, rng, sample, temperature=0.8, top_k=1000, top_p=0.95):
    if not sample: return int(np.argmax(logits))
    logits = logits / temperature
    idx = np.argsort(logits)[::-1][:top_k]
    p = np.exp(logits[idx] - logits[idx].max()); p /= p.sum()
    keep = np.cumsum(p) - p < top_p  # smallest set reaching top_p
    idx, p = idx[keep], p[keep] / p[keep].sum()
    return int(rng.choice(idx, p=p))

class Voice:
    def __init__(self, models, conds_file, dtype, threads, sample=True):
        self.tok = Tokenizer.from_file(f"{models}/tokenizer.json")
        lm_dtype, dec_dtype = (dtype.split("/") + [dtype])[:2]  # "q4/q8": language model and embeddings q4, decoder q8
        self.embed = session(models, "embed_tokens", lm_dtype, threads)
        self.lm = session(models, "language_model", lm_dtype, threads)
        self.dec = session(models, "conditional_decoder", dec_dtype, threads)
        c = np.load(conds_file)
        self.cond_emb, self.prompt_token, self.spk, self.feat = c["cond_emb"], c["prompt_token"], c["spk"], c["feat"]
        self.kv_names = [i.name for i in self.lm.get_inputs() if "past_key_values" in i.name]
        self.kv_dtype = np.float16 if any(i.type == "tensor(float16)" for i in self.lm.get_inputs() if "past_key_values" in i.name) else np.float32
        self.rng = np.random.default_rng(0); self.sample = sample

    def say(self, text, max_new=800):
        ids = np.array([self.tok.encode(punc_norm(text)).ids], dtype=np.int64)
        emb = np.concatenate([self.cond_emb, self.embed.run(None, {"input_ids": ids})[0]], axis=1)
        past = {n: np.zeros([1, HEADS, 0, HEAD_DIM], dtype=self.kv_dtype) for n in self.kv_names}
        mask = np.ones((1, emb.shape[1]), dtype=np.int64)
        pos = np.arange(emb.shape[1], dtype=np.int64).reshape(1, -1)
        toks = [START]; t_lm = time.perf_counter()
        for _ in range(max_new):
            logits, *present = self.lm.run(None, dict(inputs_embeds=emb, attention_mask=mask, position_ids=pos, **past))
            nxt = pick(penalize(logits[:, -1, :].copy(), np.array(toks), 1.2)[0], self.rng, self.sample)
            toks.append(nxt)
            if nxt == STOP: break
            emb = self.embed.run(None, {"input_ids": np.array([[nxt]], dtype=np.int64)})[0]
            mask = np.concatenate([mask, np.ones((1, 1), dtype=np.int64)], axis=1)
            pos = pos[:, -1:] + 1
            past = dict(zip(self.kv_names, present))
        self.lm_s = time.perf_counter() - t_lm; t_dec = time.perf_counter()
        speech = np.array([t for t in toks[1:] if t < START], dtype=np.int64)[None]
        speech = np.concatenate([self.prompt_token, speech, np.full((1, 3), SILENCE, dtype=np.int64)], axis=1)
        wav = self.dec.run(None, dict(speech_tokens=speech, speaker_embeddings=self.spk, speaker_features=self.feat))[0]
        self.dec_s = time.perf_counter() - t_dec
        return wav.reshape(-1).astype(np.float32), len(toks) - 2

if sys.argv[1] == "conds":
    models, ref, out, dtype = sys.argv[2:6]
    wav, sr = sf.read(ref, dtype="float32"); assert sr == SR
    wav = wav[: 10 * SR][None]
    cond_emb, prompt_token, spk, feat = session(models, "speech_encoder", dtype, 4).run(None, {"audio_values": wav})
    np.savez(out, cond_emb=cond_emb, prompt_token=prompt_token, spk=spk, feat=feat)
    print("conds", cond_emb.shape, prompt_token.shape, spk.shape, feat.shape)
    sys.exit()

models, conds, pieces_file, raw_dir, out_file, dtype = sys.argv[2:8]
threads = int(sys.argv[8]) if len(sys.argv) > 8 else 4
sample = (sys.argv[9] != "0") if len(sys.argv) > 9 else True
proc = psutil.Process(); since_start = lambda: time.time() - proc.create_time()
passages = json.load(open(pieces_file, encoding="utf-8"))
v = Voice(models, conds, dtype, threads, sample)
load_s = since_start()
def gen(text):
    t = time.perf_counter(); w, n = v.say(text); print(f'   [{n} tokens, language model {v.lm_s:.2f}s, decoder {v.dec_s:.2f}s]', flush=True); return w, time.perf_counter() - t, n
w0, first_s, _ = gen(passages[0]["pieces"][0])
cold_start_s = since_start()
gen("A short warm-up sentence for the voice.")
os.makedirs(raw_dir, exist_ok=True)
rows = []
for p in passages:
    cw, chunk_s, _ = gen(p["chunk"])
    parts, t0, ttfa, ntok = [], time.perf_counter(), None, 0
    for piece in p["pieces"]:
        w, _, n = gen(piece); ntok += n
        if ttfa is None: ttfa = time.perf_counter() - t0
        parts.append(w)
    total = time.perf_counter() - t0
    audio = np.concatenate(parts)
    sf.write(os.path.join(raw_dir, p["id"] + ".wav"), audio, SR, subtype="FLOAT")
    a = len(audio) / SR
    rows.append(dict(id=p["id"], audio_s=a, gen_total_s=total, rtf=total / a, ttfa_passage_s=ttfa, ttfa_chunk_s=chunk_s, chunk_audio_s=len(cw) / SR, speech_tokens=ntok))
    print(p["id"], f"{a:.2f}s audio ({ntok} tokens) rtf {total/a:.3f} ttfa {ttfa:.3f} chunk {chunk_s:.3f}", flush=True)
peak = proc.memory_info().peak_wset / 2**20
json.dump(dict(system=f"chatterbox-turbo-{dtype}", voice="reference clip from a synthetic voice", threads=threads, sample=sample, load_s=load_s, cold_start_s=cold_start_s, cold_first_piece_s=first_s, peak_rss_mb=peak, passages=rows), open(out_file, "w"), indent=1)
print("done cold", round(cold_start_s, 2), "peak MB", round(peak))
