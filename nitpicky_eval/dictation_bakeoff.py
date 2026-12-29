"""Dictation bake-off: word errors, speed, memory and size of speech models on this laptop's CPU.

    uv run --no-sync python -m nitpicky_eval.dictation_bakeoff run <id> [--clips 300] [--threads 4]
    uv run --no-sync python -m nitpicky_eval.dictation_bakeoff timing <id>...   # idle laptop only
    uv run --no-sync python -m nitpicky_eval.dictation_bakeoff pick              # writes extension/lib/dictation-models.json

Each `run` is one process per model (so peak memory is that model's own) and merges its entry into
runs/dictation-bakeoff.json. Models live in data/onnx/speech/<id>/. Clips: LibriSpeech test-clean and test-other,
sorted by path then sampled with seed 11.
"""
import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIBRI = ROOT / "data" / "librispeech" / "LibriSpeech"
MODELS = ROOT / "data" / "onnx" / "speech"
RESULTS = ROOT / "runs" / "dictation-bakeoff.json"
CATALOG = ROOT / "extension" / "lib" / "dictation-models.json"
SEED = 11
MAX_DEFAULT_SECONDS = 2.0  # the default model: at most this many seconds per 10 s of speech


# ---- scoring ----------------------------------------------------------------------------------

def _words(text):
    """The leaderboard's English normalization, kept small: lowercase, punctuation out, numbers as written."""
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split()


def errors(ref, hyp):
    """(word errors, reference words): Levenshtein distance over normalized words."""
    r, h = _words(ref), _words(hyp)
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(r)


def wer(ref, hyp):
    e, n = errors(ref, hyp)
    return e / n if n else float(bool(_words(hyp)))


# ---- picking ----------------------------------------------------------------------------------

def _score(r):
    return (r["werClean"] + r["werOther"]) / 2


def _secs(r, app):
    s = r["seconds"]
    return s.get(app, s.get("desktop")) if isinstance(s, dict) else s


def _undominated(rs, app):
    """Drop a model when another is at least as accurate and as fast, and better on one of them."""
    keep = []
    for a in rs:
        if not any(
            _score(b) <= _score(a) and _secs(b, app) <= _secs(a, app) and (_score(b), _secs(b, app)) != (_score(a), _secs(a, app))
            for b in rs if b is not a
        ):
            keep.append(a)
    return keep


def pick(results):
    """results: dicts with id, werClean, werOther, seconds (per 10 s of speech; a number or {desktop, extension}),
    desktop and extension (bool: runs there). Returns catalog entries {id, role, apps}.
    Desktop (up to 3): balanced (the default: best word errors within 2.0 s), accurate, fast.
    Extension (up to 2): small (the default: fastest), balanced (best word errors among the rest)."""
    picks = []  # (id, role, app)
    desk = _undominated([r for r in results if r.get("desktop")], "desktop")
    if desk:
        within = [r for r in desk if _secs(r, "desktop") <= MAX_DEFAULT_SECONDS]
        if not within:
            raise ValueError(f"no desktop model transcribes 10 s of speech in {MAX_DEFAULT_SECONDS} s")
        default = min(within, key=_score)
        chosen = {default["id"]: "balanced"}
        best = min(desk, key=_score)
        chosen.setdefault(best["id"], "accurate")
        quick = min(desk, key=lambda r: _secs(r, "desktop"))
        chosen.setdefault(quick["id"], "fast")
        picks += [(i, role, "desktop") for i, role in chosen.items()]
    ext = _undominated([r for r in results if r.get("extension")], "extension")
    if ext:
        small = min(ext, key=lambda r: _secs(r, "extension"))
        if _secs(small, "extension") > MAX_DEFAULT_SECONDS:
            raise ValueError(f"no extension model transcribes 10 s of speech in {MAX_DEFAULT_SECONDS} s")
        rest = [r for r in ext if r is not small]
        picks.append((small["id"], "small", "extension"))
        if rest:
            picks.append((min(rest, key=_score)["id"], "balanced", "extension"))
    # one entry per (id, role): a model picked for both apps with the same role lists both
    out = {}
    for i, role, app in picks:
        out.setdefault((i, role), {"id": i, "role": role, "apps": []})["apps"].append(app)
    return list(out.values())


# ---- clips ------------------------------------------------------------------------------------

def load_clips(subset, n, seed=SEED):
    """n (id, 16 kHz float32 samples, reference text) clips of a LibriSpeech subset, seeded."""
    import soundfile as sf

    refs = {}
    for t in sorted((LIBRI / subset).rglob("*.trans.txt")):
        for line in t.read_text(encoding="utf8").splitlines():
            k, _, text = line.partition(" ")
            refs[k] = (t.parent / f"{k}.flac", text)
    ids = random.Random(seed).sample(sorted(refs), n)
    out = []
    for k in ids:
        wav, sr = sf.read(refs[k][0], dtype="float32")
        assert sr == 16000 and wav.ndim == 1
        out.append((k, wav, refs[k][1]))
    return out


# ---- backends: each returns transcribe(wav) -> text -------------------------------------------

def _session(path, threads):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _cohere_nano(threads):
    """Cohere Transcribe 2 Nano int8 (joeleaver export): encoder takes the waveform; greedy decoder loop with a cache."""
    import numpy as np

    d = MODELS / "cohere-nano"
    enc, dec = _session(d / "encoder.int8.onnx", threads), _session(d / "decoder.int8.onnx", threads)
    vocab = [l.rstrip("\n").split("\t", 1)[1] for l in (d / "vocab.txt").read_text(encoding="utf8").splitlines()]
    prompt, eot = [13764, 7, 4, 5, 221, 62], 3

    def text(ids):
        out, buf = [], bytearray()
        for i in ids:
            p = vocab[i]
            m = re.fullmatch(r"<0x([0-9A-F]{2})>", p)
            if m:
                buf.append(int(m.group(1), 16))
                continue
            if buf:
                out.append(buf.decode("utf8", "replace"))
                buf = bytearray()
            if not (p.startswith("<|") and p.endswith("|>")):
                out.append(p.replace("▁", " "))
        if buf:
            out.append(buf.decode("utf8", "replace"))
        return "".join(out).strip()

    def transcribe(wav):
        ck, cv = enc.run(None, {"wav": wav[None].astype(np.float32)})
        sk = np.zeros((4, 1, 4, 1, 128), np.float32)  # one dummy slot: ORT refuses empty tensors
        sv = sk.copy()
        toks, out = np.array([prompt], np.int64), []
        for _ in range(int(len(wav) / 16000 * 8) + 40):
            logits, sk, sv = dec.run(None, {"tokens": toks, "offset": np.array(sk.shape[3] - 1, np.int64),
                                            "self_k": sk, "self_v": sv, "cross_k": ck, "cross_v": cv})
            t = int(logits[0].argmax())
            if t == eot:
                break
            out.append(t)
            toks = np.array([[t]], np.int64)
        return text(out)

    return transcribe


def _parakeet_onnx(threads):
    """Parakeet TDT 0.6B v3 int8 (istupakov export) through onnx-asr (a small pure-Python runner)."""
    import onnx_asr
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", str(MODELS / "parakeet-tdt-v3"), quantization="int8", sess_options=so)
    return lambda wav: m.recognize(wav, sample_rate=16000)


def _dequant_ternary(d):
    """Parakeet Redux's packed ternary weights (ternary.json: 5 base-3 digits per byte, least significant first,
    w = scale[row, col // 128] * (code - 1)) back to float16 tensors of the original Parakeet layout."""
    import numpy as np
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(d / "model.safetensors"))
    group = json.loads((d / "ternary.json").read_text(encoding="utf8"))["quant"]["group_size"]
    pows = np.array([3**i for i in range(5)])
    out = {}
    for k, v in sd.items():
        if k.endswith(".qweight"):
            base = k[: -len(".qweight")]
            q = v.numpy().astype(np.int64)
            codes = (q[:, :, None] // pows % 3).reshape(q.shape[0], -1)  # [rows, bytes*5]
            sc = sd[base + ".scales"].numpy().astype(np.float32)  # [rows, in/group]
            cols = sc.shape[1] * group
            w = sc.repeat(group, axis=1) * (codes[:, :cols] - 1)
            w = torch.from_numpy(w.astype(np.float16))
            out[base + ".weight"] = w[:, :, None] if "conv" in base else w  # pointwise convs are Conv1d
        elif not k.endswith(".scales") and not k.startswith("vad_head"):
            out[k] = v
    return out


def _librosa_shim():
    """transformers' Parakeet front end imports librosa only for filters.mel; librosa pulls scipy, numba and scikit-learn
    (about 250 MB), so a stand-in built on transformers' own slaney mel bank is used for measurement."""
    import importlib.machinery
    import types

    import numpy as np
    from transformers.audio_utils import mel_filter_bank

    def mel(sr, n_fft, n_mels, fmin, fmax, norm):
        return mel_filter_bank(n_fft // 2 + 1, n_mels, fmin, fmax, sr, norm=norm, mel_scale="slaney").T.astype(np.float32)

    lib = types.ModuleType("librosa")
    lib.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
    lib.filters = types.SimpleNamespace(mel=mel)
    sys.modules["librosa"] = lib
    import transformers.models.parakeet.feature_extraction_parakeet as fe

    fe.librosa = lib  # is_librosa_available() was already answered no


def _hf_parakeet(name):
    """A Parakeet TDT checkpoint in transformers (torch fp32, CPU): moondream's Ultra, and Redux unpacked to floats."""

    def make(threads):
        import torch
        _librosa_shim()
        from transformers import AutoConfig, PreTrainedTokenizerFast, ParakeetForTDT
        from transformers.models.parakeet.feature_extraction_parakeet import ParakeetFeatureExtractor
        from transformers.models.parakeet.processing_parakeet import ParakeetProcessor

        torch.set_num_threads(threads)
        d = MODELS / name
        tok = PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json"), unk_token="<unk>", pad_token="<pad>")
        proc = ParakeetProcessor(ParakeetFeatureExtractor(feature_size=128), tok, decoder_type="tdt")
        tok_decode = lambda ids: proc.tokenizer.decode(ids, skip_special_tokens=True)
        if (d / "ternary.json").exists():
            model = ParakeetForTDT(AutoConfig.from_pretrained(str(d)))
            print("load", model.load_state_dict(_dequant_ternary(d), strict=False))
            model = model.float().eval()
        else:
            model = ParakeetForTDT.from_pretrained(str(d), dtype=torch.float32).eval()

        cfg = model.config
        from transformers.models.parakeet.generation_parakeet import ParakeetRNNTDecoderCache
        from transformers.models.parakeet.modeling_parakeet import ParakeetEncoderModelOutput

        def transcribe(wav):
            # greedy TDT by hand (transformers' generate() argmaxes over the duration logits too): one encoder pass,
            # then per step the joint gives a token and a duration; the frame pointer moves by the duration.
            x = proc(wav, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                enc = model.get_audio_features(input_features=x["input_features"], attention_mask=x.get("attention_mask"))
                feats, n = enc.pooler_output, enc.pooler_output.shape[1]
                cache, last, t, stuck, ids = ParakeetRNNTDecoderCache(cfg), cfg.blank_token_id, 0, 0, []
                while t < n:
                    o = model(encoder_outputs=ParakeetEncoderModelOutput(pooler_output=feats[:, t:t + 1]),
                              decoder_input_ids=torch.tensor([[last]]), decoder_cache=cache, use_decoder_cache=True)
                    lg = o.logits[0, -1]
                    tok, dur = int(lg[: cfg.vocab_size].argmax()), int(lg[cfg.vocab_size:].argmax())
                    if tok == cfg.blank_token_id:
                        t += max(dur, 1)
                        stuck = 0
                    else:
                        ids.append(tok)
                        last = tok
                        t += dur
                        stuck = stuck + 1 if dur == 0 else 0
                        if stuck >= cfg.max_symbols_per_step:
                            t, stuck = t + 1, 0
            return tok_decode(ids)

        return transcribe

    return make


def _hf_qwen_asr(name):
    """Rumble-2 Flash (Qwen3-ASR layout) in transformers, torch fp32, CPU."""

    def make(threads):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        torch.set_num_threads(threads)
        d = str(MODELS / name)
        proc, model = AutoProcessor.from_pretrained(d), AutoModelForMultimodalLM.from_pretrained(d, dtype=torch.float32).eval()

        def transcribe(wav):
            x = proc.apply_transcription_request(audio=wav, language="English")
            with torch.inference_mode():
                out = model.generate(**x, max_new_tokens=300)
            return proc.decode(out[:, x["input_ids"].shape[-1]:], return_format="transcription_only")[0]

        return transcribe

    return make


def _hf_cohere(name):
    """Cohere Transcribe 2 (2.1B or Nano) in transformers, torch fp32, CPU."""

    def make(threads):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        torch.set_num_threads(threads)
        d = str(MODELS / name)
        proc, model = AutoProcessor.from_pretrained(d), AutoModelForSpeechSeq2Seq.from_pretrained(d, dtype=torch.float32).eval()

        def transcribe(wav):
            x = proc.apply_transcription_request(wav, language="en")
            with torch.inference_mode():
                out = model.generate(**x, max_new_tokens=300)
            return proc.decode(out, skip_special_tokens=True, audio_chunk_index=x["audio_chunk_index"])[0]

        return transcribe

    return make


BACKENDS = {
    "cohere-nano": _cohere_nano,
    "parakeet-tdt-v3": _parakeet_onnx,
    "parakeet-ultra": _hf_parakeet("parakeet-ultra"),
    "parakeet-redux": _hf_parakeet("parakeet-redux"),
    "rumble-2-flash": _hf_qwen_asr("rumble-2-flash"),
    "cohere-2": _hf_cohere("cohere-2"),
}


# ---- runner -----------------------------------------------------------------------------------

def _peak_mb():
    import psutil

    m = psutil.Process().memory_info()
    return round(getattr(m, "peak_wset", m.rss) / 2**20)


def _merge(entry):
    RESULTS.parent.mkdir(exist_ok=True)
    data = json.loads(RESULTS.read_text(encoding="utf8")) if RESULTS.exists() else {"models": {}}
    data["models"].setdefault(entry["id"], {}).update(entry)
    RESULTS.write_text(json.dumps(data, indent=1), encoding="utf8")


def run(mid, clips, threads):
    tr = BACKENDS[mid](threads)
    entry = {"id": mid if clips == 300 else f"{mid}@{clips}", "model": mid, "clips": clips, "threads": threads}
    for subset, key in (("test-clean", "werClean"), ("test-other", "werOther")):
        e = n = 0
        samples = []
        t0 = time.perf_counter()
        for k, wav, ref in load_clips(subset, clips):
            hyp = tr(wav)
            a, b = errors(ref, hyp)
            e, n = e + a, n + b
            if len(samples) < 3 and a:
                samples.append({"ref": ref, "hyp": hyp})
        entry[key] = round(e / n, 5)
        entry[key + "Seconds"] = round(time.perf_counter() - t0)  # wall time of the scoring pass, not the timing step
        entry["samples" + subset[5:].title()] = samples
        print(mid, subset, f"WER {entry[key]:.4f}", flush=True)
    entry["peakMemoryMb"] = _peak_mb()  # whole-process peak, includes the clips
    entry["seconds"] = None
    entry["timing"] = "pending idle laptop"
    _merge(entry)


def timing(mids, repeats=3):
    """Seconds per 10 s of speech: 12 clips of 6 to 16 s from test-clean, 4 threads and all threads, median of repeats.
    "desktop" is the 4-thread time: the app loads speech models with 4 threads (dictate.rs), and all threads is slower here.
    Run only with the test machine otherwise idle."""
    import os

    clips = [c for c in load_clips("test-clean", 120) if 6 <= len(c[1]) / 16000 <= 16][:12]
    speech = sum(len(c[1]) for c in clips) / 16000
    for mid in mids:
        res = {}
        for label, th in (("4", 4), ("all", os.cpu_count())):
            tr = BACKENDS[mid](th)
            tr(clips[0][1])  # warm-up
            runs = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                for _, wav, _ in clips:
                    tr(wav)
                runs.append((time.perf_counter() - t0) / speech * 10)
            res[label] = round(statistics.median(runs), 3)
            print(mid, label, "threads:", res[label], "s per 10 s of speech", flush=True)
        _merge({"id": mid, "seconds": {"desktop": res["4"], "threads4": res["4"], "threadsAll": res["all"]},
                "timing": f"median of {repeats} on {speech:.0f} s of speech, idle laptop, {time.strftime('%Y-%m-%d')}"})


# ---- catalog ----------------------------------------------------------------------------------

def write_catalog():
    """dictation-models.json from the results (needs timings) and META below. Run after the timing step."""
    data = json.loads(RESULTS.read_text(encoding="utf8"))["models"]
    rs = [dict(m, desktop="desktop" in META[i]["apps"], extension="extension" in META[i]["apps"])
          for i, m in data.items() if i in META and m.get("seconds")]
    entries = []
    for p in pick(rs):
        m, meta = data[p["id"]], META[p["id"]]
        d = MODELS / p["id"]
        files = {f: meta["base"] + f for f in meta["files"]}
        entries.append({
            "id": p["id"], "name": meta["name"], "role": p["role"], "apps": p["apps"], "arch": meta["arch"],
            "downloadMb": sum((d / f).stat().st_size for f in meta["files"]) // 10**6,
            "memoryGb": round(m["peakMemoryMb"] / 1024, 2), "werClean": m["werClean"], "werOther": m["werOther"],
            "secondsPer10s": {a: _secs(m, a) for a in p["apps"]}, "licence": meta["licence"], "credit": meta["credit"],
            "url": meta["url"], "files": files,
            "sha256": {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in meta["files"]},
        })
    CATALOG.write_text(json.dumps(entries, indent=1), encoding="utf8")
    print("wrote", CATALOG, [(e["id"], e["role"]) for e in entries])


# What we know about each candidate besides the scores . Merged into the results by `facts`.
FACTS = {
    "cohere-nano": {
        "name": "Cohere Transcribe 2 Nano", "arch": "encdec", "licence": "Apache-2.0", "params": "0.46B", "downloadMb": 515,
        "files": "community int8 ONNX (joeleaver/cohere-transcribe-2-nano-onnx): encoder 372 MB + decoder 143 MB + vocab",
        "runs": "yes, onnxruntime CPU int8; own greedy decoder loop in this file",
        "porting": "cheap: the encoder ONNX takes the raw waveform (the mel front end is inside it), so only a greedy decoder "
                   "loop with a self-attention cache (about 60 lines) and id-to-piece detokenizing from vocab.txt are needed; "
                   "an MIT Rust decoder for these exact files exists (beardictate crates/bd-asr/src/nano). Browser: onnxruntime-web "
                   "WASM loads the same files (515 MB download, 0.9 GB memory).",
        "conversion": "joeleaver's export is a community file: redo it ourselves before release with torch.onnx.export (opset 17) of "
                      "the encoder (log-Mel front end + encoder to per-layer cross-attention keys and values) and a one-step decoder with a cache, "
                      "then onnxruntime.quantization.quantize_dynamic QInt8, per tensor (scripts: beardictate scripts/nano-export, MIT); "
                      "or ship the upstream-credited community files unchanged with their Apache-2.0 licence and credit.",
    },
    "parakeet-tdt-v3": {
        "name": "Parakeet TDT 0.6B v3 (2025 fallback)", "arch": "tdt", "licence": "CC-BY-4.0", "params": "0.6B", "downloadMb": 670,
        "files": "community int8 ONNX (istupakov/parakeet-tdt-0.6b-v3-onnx): encoder 652 MB + decoder_joint 18 MB + nemo128 mel front end 0.1 MB + vocab",
        "runs": "yes, onnxruntime CPU int8 through onnx-asr (measurement only)",
        "porting": "moderate: a separate mel ONNX (nemo128) feeds the encoder; the transducer loop (token and duration heads, LSTM state "
                   "in decoder_joint) is about 40 lines; SentencePiece pieces only need id-to-text. Browser: same files in onnxruntime-web, 670 MB.",
        "conversion": "istupakov's export is a community file (NeMo to ONNX with onnx-asr's export script, int8 dynamic quantization): "
                      "redo from nvidia/parakeet-tdt-0.6b-v3 with that script if shipped.",
    },
    "parakeet-ultra": {
        "name": "Parakeet Ultra (moondream)", "arch": "tdt", "licence": "CC-BY-4.0", "params": "0.63B", "downloadMb": 1255,
        "files": "upstream fp16 safetensors only (no ONNX); README runs it with Photon, moondream's own runtime",
        "runs": "yes, but only in torch fp32 (transformers ParakeetForTDT, hand-written greedy TDT loop): 9 s of encoder time for a 5 s clip at 4 threads, "
                "so no usable CPU speed; WER measured on 100 clips per set for accuracy only",
        "porting": "same architecture as Parakeet TDT v3 (config.json is ParakeetForTDT, same tokenizer), so the v3 ONNX graph, mel front end "
                   "and decode loop carry over; the work is one conversion (load the weights into the v3 graph or torch.onnx.export from "
                   "transformers, then int8) to about 650 MB. Not done: no ONNX export exists.",
        "conversion": "our own, from model.safetensors (transformers ParakeetForTDT) to ONNX, int8; credit moondream and NVIDIA (CC-BY-4.0).",
    },
    "parakeet-redux": {
        "name": "Parakeet Redux (moondream)", "arch": "tdt", "licence": "CC-BY-4.0", "params": "0.15B (ternary encoder)", "downloadMb": 178,
        "files": "upstream safetensors with packed ternary weights (5 trits per byte, group scales) and a VAD head; runs only in Photon",
        "runs": "only after unpacking to floats in torch (own unpacker in this file); WER measured on 100 clips per set",
        "porting": "dropped: the speed and size claim depends on Photon's ternary kernels (closed runtime). Our own ternary matmul kernels "
                   "for Rust and the browser, or unpacking to int8 (about 650 MB, losing the size advantage), cost more than they return.",
        "conversion": "none planned.",
    },
    "rumble-2-flash": {
        "name": "Rumble-2 Flash (Reson8)", "arch": "encdec", "licence": "Apache-2.0", "params": "0.5B", "downloadMb": 1017,
        "files": "upstream bf16 safetensors (Qwen3-ASR layout) + a separate CTC head (357 MB); no ONNX",
        "runs": "yes, torch fp32 through transformers (Qwen3ASRForConditionalGeneration); 13 to 22 s per 5 to 8 s clip at 4 threads; WER measured on 50 clips per set",
        "porting": "dropped: an audio encoder with windowed attention plus a 14-layer Qwen3 language-model decoder with a 99,630-token byte-level BPE "
                   "vocabulary and a chat-template prompt: three parts to export and port (mel, encoder, LLM decoder with cache), none ready. "
                   "The CTC head is encoder-only but the README says it is much less accurate.",
        "conversion": "none planned.",
    },
    "cohere-2": {
        "name": "Cohere Transcribe 2 (2.1B)", "arch": "encdec", "licence": "Apache-2.0", "params": "2.1B", "downloadMb": 4295,
        "files": "upstream bf16 safetensors only; no ONNX export found",
        "runs": "yes in torch fp32 (needs transformers 5.27 or newer, run in a separate throwaway venv); 33 to 48 s per 5 s clip at 4 threads",
        "porting": "dropped for the browser and as a default: 4.3 GB download (about 2.2 GB int8), same encoder-decoder family as Nano so the loop "
                   "would carry over, but speed is far beyond the 2 s per 10 s bar. Kept only as the accuracy reference.",
        "conversion": "none planned.",
    },
}


# Catalog facts for models whose upstream files can be used as they are. Models with no ONNX of their own are not here
# until we convert them (see runs/dictation-bakeoff.json "porting").
META = {
    "cohere-nano": {
        "name": "Cohere Transcribe 2 Nano", "arch": "encdec", "apps": ["desktop", "extension"], "licence": "Apache-2.0",
        "credit": "Cohere and Cohere Labs (CohereLabs/cohere-transcribe-2.0-nano); int8 ONNX export by joeleaver",
        # Our byte-for-byte copy of joeleaver's export: in nitpicky-app/, private until the release (docs/RELEASE.md).
        "url": "https://huggingface.co/motrky/cohere-transcribe-2-nano-onnx",
        "base": "https://huggingface.co/motrky/cohere-transcribe-2-nano-onnx/resolve/main/",
        "files": ["encoder.int8.onnx", "decoder.int8.onnx", "vocab.txt"],
    },
    "parakeet-tdt-v3": {
        "name": "Parakeet TDT 0.6B v3", "arch": "tdt", "apps": ["desktop"], "licence": "CC-BY-4.0",
        "credit": "NVIDIA (nvidia/parakeet-tdt-0.6b-v3); ONNX export by istupakov",
        "url": "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx",
        "base": "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/",
        "files": ["encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "nemo128.onnx", "vocab.txt"],
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "timing", "pick", "facts"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--clips", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.ids[0], a.clips, a.threads)
    elif a.cmd == "facts":
        for mid, f in FACTS.items():
            for key in [k for k in json.loads(RESULTS.read_text(encoding="utf8"))["models"] if k.split("@")[0] == mid]:
                _merge({"id": key, **f})
    elif a.cmd == "timing":
        timing(a.ids or [i for i in json.loads(RESULTS.read_text(encoding="utf8"))["models"] if "@" not in i])
    else:
        write_catalog()


if __name__ == "__main__":
    sys.exit(main())
