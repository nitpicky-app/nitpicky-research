"""Speed on this laptop's CPU, one sentence at a time (as the extension checks a sentence when you pause): every system on the same
BEA-2019 dev sentences, PyTorch on the CPU, each model loaded once and warmed up first. Writes runs/speed.json.

uv run --extra models python -m nitpicky_eval.speed [n]
"""
import json
import statistics
import sys
import time
from pathlib import Path

from .__main__ import read_lines

VERBS = "data/gector/verb-form-vocab.txt"
ST = {"keep_confidence": 0.0, "min_error_prob": 0.6}


def size_mb(*paths):
    return round(sum(f.stat().st_size for p in map(Path, paths) for f in ([p] if p.is_file() else p.rglob("*"))
                     if f.is_file() and f.suffix in {".th", ".pt", ".bin", ".safetensors", ".onnx"}) / 1e6)


def browser_tier():
    from nitpicky_model.soundalike import SoundAlike
    from nitpicky_model.tagger import Tagger

    from .easy_merge import COMMA_PATH, merge, runons
    from .switch import outputs
    paths = ["data/job-gector/out/debertabase-g8-best", "data/job-gector/out/debertabase-g8-easybig-best", COMMA_PATH]
    base, easy, comma = Tagger(paths[0], VERBS), Tagger(paths[1], VERBS, max_length=128), Tagger(paths[2], VERBS)
    sound = SoundAlike()
    runons()  # loads the punctuation head

    def run(t):
        b, e, c = (outputs(m, [t], ST)[0] for m in (base, easy, comma))
        return merge(t, b, e, True, True, c, sound=sound.candidates([t])[0])
    # The heads share the browser model's encoder: their own weights are small; the encoder is counted once.
    return run, size_mb(*paths, "data/soundalike/head", "data/punct/head")


def thorough():
    from nitpicky_model.tagger import Tagger

    from .ensemble import vote
    from .switch import outputs
    paths = ["data/job-gector/out/deberta-web3hw-best", "data/job-gector/out/roberta-web3h-best", "data/job-gector/out/xlnet-web3h-best"]
    taggers = [Tagger(p, VERBS) for p in paths]
    return (lambda t: vote(t, [outputs(m, [t], ST)[0] for m in taggers], 2)), size_mb(*paths)


def gector(name):
    from .baselines import MODELS
    from .github_typo import gector_loader
    run = gector_loader(name, batch_size=1)
    return (lambda t: run([t])[0]), size_mb(MODELS[name]["path"])


SYSTEMS = {"browser tier": browser_tier, "Thorough tier": thorough, "GECToR 2020": lambda: gector("gector-roberta"),
           "GECToR-2024": lambda: gector("gector-2024")}


def main(n=100):
    import torch
    texts = read_lines(Path("runs/browser-tier.bea19-dev.filtered.input.txt"))[:n]
    report = {"sentences": n, "source": "BEA-2019 dev, first sentences", "threads": torch.get_num_threads(), "systems": {}}
    for name, make in SYSTEMS.items():
        run, mb = make()
        for t in texts[:3]:
            run(t)
        times = []
        for t in texts:
            began = time.perf_counter()
            run(t)
            times.append(time.perf_counter() - began)
        times.sort()
        r = {"median_s": round(statistics.median(times), 3), "p90_s": round(times[int(0.9 * len(times)) - 1], 3),
             "mean_s": round(statistics.fmean(times), 3), "weights_mb": mb}
        report["systems"][name] = r
        print(f"{name:<15} median {r['median_s']:.3f} s  p90 {r['p90_s']:.3f} s  mean {r['mean_s']:.3f} s  weights {mb} MB", flush=True)
        del run
    Path("runs/speed.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if sys.argv[1:] else 100)
