"""MC8's gap detector (data/mc8/head) as ONNX graphs for the desktop engine (desktop/engine/src/mc8.rs): (ids, mask) -> P(gap) per token,
as everyday_mlm.rw_probs reads it (the same Slip wrapper as bm1.export's detector). gap.onnx is fp32 (the parity arm), gap.f16.onnx the shipped graph
(every float initializer fp16 + a Cast back, bm2.fp16). The folder gets gap.f16.onnx next to mlm.f16.onnx by hand, as the other graphs do.
uv run --extra models python -m nitpicky_model.export_gap [out_dir]    (default data/onnx/mc8)
"""
import sys
from pathlib import Path

HEAD = Path("data/mc8/head")


def export(out, head=HEAD, name="gap"):
    import onnx
    import torch
    from transformers import AutoModelForTokenClassification

    from nitpicky_eval import bm2

    class Slip(torch.nn.Module):  # (ids, mask) -> P(gap) per token
        def __init__(self, mod):
            super().__init__()
            self.m = mod

        def forward(self, ids, att):
            pos = att.cumsum(1) * att + self.m.config.pad_token_id
            return self.m(input_ids=ids, attention_mask=att, position_ids=pos).logits.float().softmax(-1)[..., 1]
    out.mkdir(parents=True, exist_ok=True)
    det = AutoModelForTokenClassification.from_pretrained(head, dtype=torch.float32).eval()
    ids = torch.tensor([[0, 713, 16, 10, 1296, 4, 2]])
    torch.onnx.export(Slip(det), (ids, torch.ones_like(ids)), str(out / f"{name}.onnx"), input_names=["input_ids", "attention_mask"], output_names=["p"],
                      dynamic_axes={"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}, "p": {0: "b", 1: "n"}}, opset_version=17, dynamo=False)
    model = onnx.load(out / f"{name}.onnx")
    bm2.fp16(model, bm2.big(model))
    onnx.checker.check_model(model)
    onnx.save(model, out / f"{name}.f16.onnx")
    for f in (f"{name}.onnx", f"{name}.f16.onnx"):
        print(f, f"{(out / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/onnx/mc8"))
