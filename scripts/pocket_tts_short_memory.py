"""Pocket TTS's main model with a memory as long as the reading needs. The published ONNX export copies a fixed 1000-place memory (49 MB) in and out on every
80 ms of sound, which is most of its time; a sentence uses 200 to 350 places. The length is only written into index lists (0..999) inside the graph, so here each
list is cut to the length of the memory that is passed in. No weight changes: the check at the end compares both models' outputs on the same inputs.
Only the graph is written out; its weights point into the published file, so the apps ship the small graph and fetch the weights from where they already are.

uv run --no-sync --with onnx python scripts/pocket_tts_short_memory.py   # -> extension/public/pocket-tts-main.onnx
"""
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
D, OUT = ROOT / "data" / "pocket-tts", ROOT / "extension" / "public" / "pocket-tts-main.onnx"
WEIGHTS = "flow_lm_main_int8.onnx"
PLACES = 1000


def patch(model):
    g = model.graph
    states = [i for i in g.input if [d.dim_value for d in i.type.tensor_type.shape.dim][2:3] == [PLACES]]
    nodes = [helper.make_node("Shape", [states[0].name], ["places_shape"], name="places_shape"),
             helper.make_node("Constant", [], ["places_axis"], value=helper.make_tensor("", TensorProto.INT64, [1], [2])),
             helper.make_node("Constant", [], ["places_zero"], value=helper.make_tensor("", TensorProto.INT64, [1], [0])),
             helper.make_node("Gather", ["places_shape", "places_axis"], ["places"], name="places")]
    cut = 0
    for n in g.node:
        value = next((a.t for a in n.attribute if a.name == "value"), None) if n.op_type == "Constant" else None
        if value is not None and list(value.dims) == [PLACES]:
            assert (numpy_helper.to_array(value) == np.arange(PLACES)).all(), n.name
            out, n.output[0] = n.output[0], n.output[0] + "_all"
            nodes += [n, helper.make_node("Slice", [n.output[0], "places_zero", "places", "places_zero"], [out], name=f"{n.name}_cut")]
            cut += 1
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    for v in [*states, *[o for o in g.output if [d.dim_value for d in o.type.tensor_type.shape.dim][2:3] == [PLACES]]]:
        v.type.tensor_type.shape.dim[2].dim_param = "places"
    return cut, len(states)


def point(model, whole):
    """Every weight of 1 KB or more becomes a pointer to its own bytes in the published file."""
    at = total = 0
    for t in model.graph.initializer:
        raw = t.raw_data
        if len(raw) < 1024:
            continue
        found = whole.find(raw, at)
        if found < 0:
            found = whole.index(raw)
        at = found + len(raw)
        total += len(raw)
        t.ClearField("raw_data")
        t.data_location = TensorProto.EXTERNAL
        for key, value in (("location", WEIGHTS), ("offset", found), ("length", len(raw))):
            t.external_data.add(key=key, value=str(value))
    return total


def check(before, after):
    """The same three steps (a voice and text, then two frames) on both: every output equal, and the memory equal where it has been written."""
    rng = np.random.default_rng(0)
    a, b = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for p in (before, after))
    types = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(bool)": bool}

    def start(s, places):
        rng2, state = np.random.default_rng(1), {}
        for i in s.get_inputs()[2:]:
            shape = [places if d in (PLACES, "places") else d for d in i.shape]
            state[i.name] = np.zeros(shape, types[i.type])
            if len(shape) == 5:
                state[i.name][:, :, :120] = rng2.standard_normal((shape[0], shape[1], 120, *shape[3:]), dtype=np.float32) * .1
            elif shape == [1]:
                state[i.name][:] = 120
        return state
    x, y = start(a, PLACES), start(b, 160)
    steps = [(np.zeros((1, 0, 32), np.float32), rng.standard_normal((1, 20, 1024), dtype=np.float32))]
    steps += [(rng.standard_normal((1, 1, 32), dtype=np.float32), np.zeros((1, 0, 1024), np.float32)) for _ in range(6)]
    spent = [0, 0]
    for sequence, text in steps:
        outs = []
        for k, (s, state) in enumerate(((a, x), (b, y))):
            t = time.perf_counter()
            out = s.run(None, dict(sequence=sequence, text_embeddings=text, **state))
            spent[k] += time.perf_counter() - t
            for name, v in zip([i.name for i in s.get_inputs()[2:]], out[2:]):
                state[name] = v
            outs.append(out)
        assert np.abs(outs[0][0] - outs[1][0]).max() < 1e-4 and np.abs(outs[0][1] - outs[1][1]).max() < 1e-4, "the outputs differ"
    used = int(next(v for v in y.values() if v.shape == (1,))[0])
    for name in y:
        if y[name].ndim == 5:
            assert np.abs(x[name][:, :, :used] - y[name][:, :, :used]).max() < 1e-4, name
    print(f"same outputs over {len(steps)} steps, {used} places used; {spent[0]:.2f} s before, {spent[1]:.2f} s after")


if __name__ == "__main__":
    model = onnx.load(str(D / WEIGHTS))
    print("index lists cut, memories:", *patch(model))
    onnx.checker.check_model(model)
    print(f"{point(model, (D / WEIGHTS).read_bytes()) / 1e6:.1f} MB of weights left where they are")
    OUT.write_bytes(model.SerializeToString())
    beside = D / OUT.name  # the check needs the graph next to its weights
    beside.write_bytes(OUT.read_bytes())
    check(D / WEIGHTS, beside)
    beside.unlink()
    print(OUT.name, f"{OUT.stat().st_size / 1e3:.0f} KB")
