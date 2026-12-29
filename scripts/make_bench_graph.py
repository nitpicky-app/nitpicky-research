"""Writes desktop/engine/assets/bench-matmul.onnx (and the extension's copy): one MatMul of [128, 768] x [768, 768] with both
operands as inputs, so the file holds no weights. It is the speed test's compute work, the shape of one DeBERTa layer's matrix
multiply, run the same way by the desktop app (ort) and the extension (ONNX Runtime Web).   uv run --no-sync python scripts/make_bench_graph.py"""
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = [ROOT / "desktop/engine/assets/bench-matmul.onnx", ROOT / "extension/public/bench-matmul.onnx"]


def build() -> onnx.ModelProto:
    f = TensorProto.FLOAT
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], ["y"])],
        "bench_matmul",
        [helper.make_tensor_value_info("a", f, [128, 768]), helper.make_tensor_value_info("b", f, [768, 768])],
        [helper.make_tensor_value_info("y", f, [128, 768])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8  # what opset 17 goes with; older runtimes read it
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    data = build().SerializeToString()
    for path in OUTPUTS[: 1 if "--desktop-only" in sys.argv else 2]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"{path.relative_to(ROOT)}: {len(data)} bytes")
