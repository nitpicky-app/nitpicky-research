"""Spoken test clips of the 200 clean-up sentences (shared/fixtures/dictation-cleanup.jsonl), made with Kokoro, the voice Read aloud uses.
The fillers are spoken ("um", "uh"), so the clips carry what a speech model really hears. Three voices take turns.

    uv run --no-sync python -m nitpicky_eval.make_dictation_clips             # data/dictation-clips/e2e200/ (git-ignored): dc-001.wav ... and manifest.json
    uv run --no-sync python -m nitpicky_eval.make_dictation_clips --gpu-check # also the ten fixed clips of the graphics card check (desktop/app/src-tauri/resources/gpu-check-speech/)

Needs onnxruntime, numpy, huggingface_hub and, for the sounds of words, `phonemizer-fork` and `espeakng-loader` (eSpeak NG is GPL: these are tools run
here, never shipped). The model is onnx-community/Kokoro-82M-v1.0-ONNX (Apache 2.0), the q8 file (92 MB) and three voices (0.5 MB each); the files
come from the Hugging Face cache, or download there the first time. Clips are 16 kHz mono 16-bit WAV with 0.3 s of silence at each end.
"""
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SET = ROOT / "shared" / "fixtures" / "dictation-cleanup.jsonl"
OUT = ROOT / "data" / "dictation-clips" / "e2e200"
GPU_OUT = ROOT / "desktop" / "app" / "src-tauri" / "resources" / "gpu-check-speech"
REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
VOICES = ["af_heart", "am_michael", "af_bella"]
# The graphics card check's ten: every 20th sentence of the set, from the 10th (spread over fillers, corrections and unchanged ones).
GPU_AT = range(9, 200, 20)
PAD = 0.3  # seconds of silence at each end

# kokoro-js's own fix-ups of eSpeak's phonemes
FIXES = [("kəkˈoːɹoʊ", "kˈoʊkəɹoʊ"), ("ʲ", "j"), ("r", "ɹ"), ("x", "k"), ("ɬ", "l")]


class Kokoro:
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        import espeakng_loader

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self.backend = EspeakBackend("en-us", preserve_punctuation=True, with_stress=True)
        self.get = lambda name: hf_hub_download(REPO, name)
        self.session = ort.InferenceSession(self.get("onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
        self.vocab = json.loads(Path(self.get("tokenizer.json")).read_text(encoding="utf8"))["model"]["vocab"]
        self.voices = {}

    def tokens(self, text):
        phonemes = self.backend.phonemize([text], strip=True)[0]
        for a, b in FIXES:
            phonemes = phonemes.replace(a, b)
        phonemes = re.sub(r" z(?=[;:,.!?¡¿—…\"«» ]|$)", "z", phonemes)
        return [self.vocab[c] for c in phonemes if c in self.vocab]

    def say(self, text, voice):
        """The 24 kHz samples (float32 -1..1) of `text` in `voice`."""
        if voice not in self.voices:
            self.voices[voice] = np.fromfile(self.get(f"voices/{voice}.bin"), dtype=np.float32).reshape(-1, 256)
        ids = self.tokens(text)[:509]
        style = self.voices[voice][len(ids)][None]
        out = self.session.run(None, {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": style, "speed": np.array([1.0], dtype=np.float32)})
        return out[0].reshape(-1)


def to_16k(x):
    """24 kHz to 16 kHz: up by 2, a windowed-sinc low-pass at 7.6 kHz, down by 3."""
    up = np.zeros(len(x) * 2, dtype=np.float32)
    up[::2] = x * 2
    n = np.arange(-96, 97)
    taps = np.sinc(n * 0.3167) * np.hanning(len(n))  # cut-off 7.6 kHz at the 48 kHz rate
    return np.convolve(up, taps / taps.sum(), mode="same")[::3].astype(np.float32)


def write_wav(path, x):
    pad = np.zeros(int(16000 * PAD), dtype=np.float32)
    pcm = np.round(np.clip(np.concatenate([pad, x, pad]), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return len(pcm) / 16000


def rows():
    return [json.loads(line) for line in SET.read_text(encoding="utf8").splitlines() if line.strip()]


def main(gpu_check):
    OUT.mkdir(parents=True, exist_ok=True)
    kokoro, manifest = Kokoro(), []
    for i, row in enumerate(rows()):
        voice = VOICES[i % len(VOICES)]
        seconds = write_wav(OUT / f"{row['id']}.wav", to_16k(kokoro.say(row["text"], voice)))
        manifest.append({"id": row["id"], "wav": f"{row['id']}.wav", "text": row["text"], "expected": row["expected"], "kind": row["kind"], "voice": voice, "seconds": round(seconds, 2)})
        print(row["id"], voice, f"{seconds:.1f}s", row["text"][:50], flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf8")
    assert len(manifest) == 200 and all((OUT / m["wav"]).stat().st_size > 10000 for m in manifest)
    if gpu_check:
        GPU_OUT.mkdir(parents=True, exist_ok=True)
        for n, i in enumerate(GPU_AT):
            (GPU_OUT / f"{n:02d}.wav").write_bytes((OUT / manifest[i]["wav"]).read_bytes())
        print("gpu-check clips:", [manifest[i]["id"] for i in GPU_AT], [manifest[i]["seconds"] for i in GPU_AT])


if __name__ == "__main__":
    main("--gpu-check" in sys.argv)
