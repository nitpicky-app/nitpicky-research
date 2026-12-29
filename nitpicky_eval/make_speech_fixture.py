"""The Rust speech engine's test clips: 20 LibriSpeech clips (10 test-clean, 10 test-other, the bake-off's draw) as 16-bit WAV, and what the bake-off's own
Python run of each picked model says they hold. desktop/engine/tests/speech.rs compares the Rust engine's text with these.

    uv run --no-sync python -m nitpicky_eval.make_speech_fixture            # all picked models
    uv run --no-sync python -m nitpicky_eval.make_speech_fixture cohere-nano

Writes data/dictation-clips/bakeoff20/<id>.wav and expected-<model>.json ({id: text}); data/ is git-ignored.
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np

from nitpicky_eval import dictation_bakeoff as bake

OUT = bake.ROOT / "data" / "dictation-clips" / "bakeoff20"
PICKED = ["cohere-nano", "parakeet-tdt-v3"]


def main(models):
    OUT.mkdir(parents=True, exist_ok=True)
    clips = bake.load_clips("test-clean", 10) + bake.load_clips("test-other", 10)
    for k, wav, _ in clips:
        with wave.open(str(OUT / f"{k}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.round(wav * 32768).astype("<i2").tobytes())  # LibriSpeech is 16-bit: this is exact
    (OUT / "references.json").write_text(json.dumps({k: ref for k, _, ref in clips}, indent=1), encoding="utf8")
    for m in models:
        transcribe = bake.BACKENDS[m](4)
        got = {}
        for k, wav, _ in clips:
            got[k] = transcribe(wav)
            print(m, k, got[k][:60], flush=True)
        (OUT / f"expected-{m}.json").write_text(json.dumps(got, indent=1), encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1:] or PICKED)
