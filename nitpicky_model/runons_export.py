"""Export the run-on model (nitpicky_model/runons.py) to ONNX for the browser, fp32 and int8, and check both give the same fixes and
flags as PyTorch on every tuning-set sentence with a 25+ word stretch, plus the easy test.

uv run --extra models python -m nitpicky_model.runons_export   -> data/onnx/runons/{model,model.int8}.onnx + tokenizer files
"""
import shutil
from pathlib import Path

SRC, OUT = Path("data/punct/model"), Path("data/onnx/runons")


def export():
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForTokenClassification

    OUT.mkdir(parents=True, exist_ok=True)
    model = AutoModelForTokenClassification.from_pretrained(SRC).eval()

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.ones((1, 16), dtype=torch.long)
    torch.onnx.export(Logits(model), (ids, ids), OUT / "model.onnx", input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}, "logits": {0: "b", 1: "n"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(OUT / "model.onnx", OUT / "model.int8.onnx", weight_type=QuantType.QInt8, per_channel=True)
    for f in SRC.iterdir():
        if f.suffix == ".json":
            shutil.copy(f, OUT / f.name)


def onnx_scorer(path, tok):
    import numpy as np
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def scores(words):
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="np")
        logits = session.run(None, {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})[0][0]
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = (probs / probs.sum(-1, keepdims=True)).tolist()
        first = {}
        for k, w in enumerate(enc.word_ids()):
            if w is not None and w not in first:
                first[w] = probs[k]
        return [first.get(k, [1.0, 0, 0, 0]) for k in range(len(words))]
    return scores


def check():
    import json
    import re

    from nitpicky_eval.__main__ import read_lines

    from .runons import LONG, RunOns
    texts = [r["wrong"] for r in map(json.loads, Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines())]
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        texts += read_lines(Path(f"runs/gector-ft-debertabase-g8-e1.{bench}.filtered.txt"))
    texts = [t for t in texts if max(len(s.split()) for s in re.split(r"[,.;:!?]", t)) >= LONG]
    torch_fixer = RunOns()
    want = [(torch_fixer.fix(t), list(torch_fixer.flags)) for t in texts]
    for name in ("model.onnx", "model.int8.onnx"):
        fixer = RunOns(scorer=onnx_scorer(OUT / name, torch_fixer.tok))
        same = sum((fixer.fix(t), fixer.flags) == w for t, w in zip(texts, want))
        print(f"{name} ({(OUT / name).stat().st_size / 1e6:.0f} MB): {same}/{len(texts)} sentences with the same fixes and flags as PyTorch")


if __name__ == "__main__":
    export()
    check()
