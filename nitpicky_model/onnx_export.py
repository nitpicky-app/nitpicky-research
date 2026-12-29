"""Export a GECToR tagger to ONNX for the browser, with int8 versions, so each can be scored before anything ships.

Writes into <out>/: model.onnx (fp32), model.fp16.onnx (the browser default, inputs and outputs kept fp32), model.int8.onnx (every weight int8, per channel), model.int8-heads.onnx (the two output layers
kept at fp32, since they pick the tag), plus the checkpoint's config and tokenizer, which the tagger reads alongside.

uv run --extra models python -m nitpicky_model.onnx_export data/job-gector/out/deberta-restraint data/onnx/deberta-restraint
"""
import argparse
import shutil
from pathlib import Path

HEADS = ("label_proj_layer", "d_proj_layer")


def export(path, out, hidden=False):
    import torch

    from .tagger import Tagger

    out.mkdir(parents=True, exist_ok=True)
    tagger = Tagger(path, "data/gector/verb-form-vocab.txt")

    class Logits(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            if hidden:  # E1: the last hidden layer too, which the sound-alike, punctuation and possessive heads read (same single pass)
                h = self.model.bert(input_ids, attention_mask=attention_mask).last_hidden_state
                return self.model.label_proj_layer(h), self.model.d_proj_layer(h), h
            result = self.model(input_ids, attention_mask)
            return result.logits_labels, result.logits_d

    enc = tagger.tok([["$START", "She", "go", "home", "."]], return_tensors="pt", max_length=80, padding="max_length", truncation=True,
                     is_split_into_words=True)
    dims = {0: "batch", 1: "tokens"}
    with torch.no_grad():  # the check's reference, before exporting: after torch.onnx.export the model no longer gives the same scores
        want = tagger.model.eval()(enc["input_ids"], enc["attention_mask"]).logits_labels.numpy()
    torch.onnx.export(Logits(tagger.model.eval()), (enc["input_ids"], enc["attention_mask"]), str(out / "model.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["logits_labels", "logits_d"] + (["hidden"] if hidden else []),
                      dynamic_axes={"input_ids": dims, "attention_mask": dims, "logits_labels": dims, "logits_d": dims, **({"hidden": dims} if hidden else {})},
                      opset_version=17, dynamo=False)
    for f in Path(path).iterdir():
        if f.suffix in (".json", ".txt", ".model") and not f.name.startswith("parts"):
            shutil.copy(f, out / f.name)
    return want, enc


def to_fp16(out):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    onnx.save(convert_float_to_float16(onnx.load(str(out / "model.onnx")), keep_io_types=True), str(out / "model.fp16.onnx"))


def quantize(out):
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    base = out / "model.onnx"
    to_fp16(out)
    heads = [n.name for n in onnx.load(str(base), load_external_data=False).graph.node
             if n.op_type in ("MatMul", "Gemm") and any(h in n.name for h in HEADS)]
    quantize_dynamic(base, out / "model.int8.onnx", weight_type=QuantType.QInt8, per_channel=True)
    quantize_dynamic(base, out / "model.int8-heads.onnx", weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=heads)
    return heads


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--hidden", action="store_true", help="also output the last hidden layer, for the heads (E1)")
    args = ap.parse_args()
    out = Path(args.out)
    want, enc = export(args.checkpoint, out, args.hidden)
    heads = quantize(out)
    print("kept at fp32:", heads)

    import numpy as np
    import onnxruntime

    for f in ("model.onnx", "model.fp16.onnx", "model.int8.onnx", "model.int8-heads.onnx"):
        got = onnxruntime.InferenceSession(str(out / f), providers=["CPUExecutionProvider"]).run(
            None, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})[0]
        real = enc["attention_mask"].numpy().astype(bool)  # padding positions differ freely and are never read
        print(f"{f}: {(out / f).stat().st_size / 2**20:.0f} MB, largest score difference from PyTorch on real tokens "
              f"{np.abs(got[real] - want[real]).max():.4f}, same top tag on {(got.argmax(-1)[real] == want.argmax(-1)[real]).mean():.1%} of them")


if __name__ == "__main__":
    main()
