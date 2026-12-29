"""The frozen-encoder heads for the extension: each head's two layers (768 -> 256 -> k, GELU) and its settings as one JSON
file, which extension/heads.js reads. Sound-alike: members, sets, per-set thresholds. Punctuation: labels. Possessive: threshold, the -s words it never reads (STOP) and the
function words no possessive stands before (its guards, nitpicky_model.possessive.plausible). The possessive threshold is the tier's
(nitpicky_eval.easy_merge.POSSESSIVE_ADOPTED, 0.8 chosen on everyday dev), not the head's own 0.9.

uv run --extra models python -m nitpicky_model.export_heads data/onnx/browser2-heads
uv run --extra models python -m nitpicky_model.export_heads data/onnx/se2-heads --heads-root data/heads-se2     (HD1: the heads on SE2's encoder)
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import torch

HEADS = {"soundalike": "data/soundalike/head", "punct": "data/punct/head", "possessive": "data/possessive/head"}
HD1 = {"soundalike": "soundalike-se2/head", "punct": "punct/head", "possessive": "possessive/head"}  # under --heads-root data/heads-se2


def b64(t):
    return base64.b64encode(t.detach().float().contiguous().numpy().astype("<f4").tobytes()).decode("ascii")


def export(out, heads_root=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, folder in (HEADS if heads_root is None else {k: Path(heads_root) / v for k, v in HD1.items()}).items():
        state = torch.load(Path(folder) / "head.pt", map_location="cpu")
        meta = json.loads((Path(folder) / "head.json").read_text(encoding="utf-8"))
        w1, b1, w2, b2 = state["0.weight"], state["0.bias"], state["3.weight"], state["3.bias"]
        doc = {"shape": [w1.shape[1], w1.shape[0], w2.shape[0]], "w1": b64(w1), "b1": b64(b1), "w2": b64(w2), "b2": b64(b2),
               **{k: meta[k] for k in ("members", "sets", "thresholds", "labels", "threshold") if k in meta}}
        if name == "possessive":
            from nitpicky_data.possessive import STOP
            from nitpicky_eval.easy_merge import POSSESSIVE_ADOPTED
            from nitpicky_model.possessive import FUNCTION
            doc["stop"], doc["function"] = sorted(STOP), sorted(FUNCTION)
            doc["threshold"] = POSSESSIVE_ADOPTED if POSSESSIVE_ADOPTED is not None else doc["threshold"]
        # A new file, not a write through it: model folders elsewhere may be hard links to the old one.
        tmp = out / f"head-{name}.json.new"
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        tmp.replace(out / f"head-{name}.json")
        print(name, doc["shape"], {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in doc.items() if k in ("members", "sets", "thresholds", "labels", "threshold")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--heads-root", help="data/heads-se2: the HD1 heads (default: the G8 heads under data/)")
    args = ap.parse_args()
    export(args.out, args.heads_root)
