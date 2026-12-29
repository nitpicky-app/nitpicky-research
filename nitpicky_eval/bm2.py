"""Browser real-word check, round 2: BM1's exact-gated real-word check (MLM + detector, both kept) with weight-only
int8 (W8) and 4-bit MatMulNBits (Q4) graphs; size is reported, not barred. The pass rule was fixed
before any accuracy number. Reuses nitpicky_eval/bm1.py (gates, speed, scoring).

uv run --extra models python -m nitpicky_eval.bm2 export [w8,q4,f16]        (data/onnx/bm2/{mlm,detector}.<g>.onnx)
uv run --extra models python -m nitpicky_eval.bm2 numerics                  (vs the fp32 graphs, which equal torch: BM1)
uv run --extra models python -m nitpicky_eval.bm2 speed <G|G-noins> <graph> [threads] [seconds]   (resumable; -> runs/bm2-speed.json)
uv run --extra models python -m nitpicky_eval.bm2 pass <graph> <tier> <set> <ins|noins> [seconds]   (resumable)
uv run --extra models python -m nitpicky_eval.bm2 torch <set>               (ADOPTED's fp32 passes Standard-browser's outputs lack)
uv run --extra models python -m nitpicky_eval.bm2 score <variant> <tier> <sets>   (std = Standard + MLM, b = Standard-browser)
uv run --extra models python -m nitpicky_eval.bm2 judge
"""
import json
import sys
import time
from pathlib import Path

START = time.time()  # pass budgets count from process start (setup included), so parallel slices end in time

from . import bm1
from . import everyday_mlm as m

OUT = Path("data/onnx/bm2")
G = ("w8", "q4", "f16")
for g in G:
    bm1.GRAPHS[g] = (f"../bm2/mlm.{g}.onnx", f"../bm2/detector.{g}.onnx")
BLOCK = 32  # Q4 block size, fixed before any score: the finer block costs ~10 MB on ~130 MB; accuracy is where BM1 failed
VARIANTS = {"W8": ({}, True, False, "w8"), "W8-noins": ({}, False, False, "w8"), "Q4": ({}, True, False, "q4"),
            "Q4-noins": ({}, False, False, "q4"), "F16": ({}, True, False, "f16"), "F16-noins": ({}, False, False, "f16")}
BROWSER = ("BROWSER", ({"ins": False}, False, False, "f16"))  # everyday_mlm.BROWSER on F16-noins's passes (the viable variant)
bm1.VARIANTS[BROWSER[0]] = BROWSER[1]
bm1.VARIANTS.update(VARIANTS)
SETS = {"std": ("dev", "casual-real-dev", "bea19-dev", "conll14"),
        "b": ("dev", "casual-real-dev", "bea19-dev", "conll14", "cweb-tune", "voice", "casual")}
ARM = {"std": "bundle", "b": "bundle-b"}
RESULT, SPEED, TORCH = Path("runs/bm2.json"), Path("runs/bm2-speed.json"), Path("runs/bm2-torch.json")
bm1.SPEED = SPEED


def passes_path(graph, name):
    return Path(f"runs/bm2-passes.{graph}.{name}.json")


def all_passes(graph):
    got = {}
    for f in sorted(Path("runs").glob(f"bm2-passes.{graph}.*.json")):
        got.update(bm1.read(f))
    return got


# --- graphs

def weight_only(model, names):
    """Each named fp32 initializer -> int8 on disk (symmetric, one scale per output channel: rows of a Gather table or of a transB
    Gemm weight, columns of a MatMul weight) + Cast and Mul nodes that rebuild it. Every input is constant, so onnxruntime folds them
    when the session loads: the compute stays fp32, only the stored weights are rounded."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    rows = set()
    for n in g.node:
        trans_b = any(a.name == "transB" and a.i for a in n.attribute)
        for j, x in enumerate(n.input):
            if n.op_type in ("Gather", "Identity") or n.op_type == "Gemm" and j == 1 and trans_b:
                rows.add(x)
    new = []
    for name in names:
        W = numpy_helper.to_array(inits[name]).astype(np.float32)
        axis = 1 if name in rows else 0  # the axis reduced over
        scale = np.maximum(np.abs(W).max(axis, keepdims=True), 1e-12) / 127
        q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
        g.initializer.remove(inits[name])
        g.initializer.extend([numpy_helper.from_array(q, name + ".q8"), numpy_helper.from_array(scale.astype(np.float32), name + ".s8")])
        new += [helper.make_node("Cast", [name + ".q8"], [name + ".c8"], to=TensorProto.FLOAT),
                helper.make_node("Mul", [name + ".c8", name + ".s8"], [name])]
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new + nodes)


def big(model, min_n=100000):
    import numpy as np
    from onnx import TensorProto
    return [i.name for i in model.graph.initializer if i.data_type == TensorProto.FLOAT and np.prod(i.dims) >= min_n]


def export(which="w8,q4"):
    """w8: every float initializer of >= 100k values int8 weight-only (weight_only). q4: MatMul weights 4-bit (MatMulNBits, block
    BLOCK, asymmetric, accuracy_level unset = fp32 compute), then the rest as w8 (the tied vocabulary table stays one int8 copy: the
    head reads it through a Gemm, which MatMulNBits does not take). f16: every float initializer fp16 + a Cast back."""
    import onnx
    OUT.mkdir(parents=True, exist_ok=True)
    src = {"mlm": m.ONNX / "model.onnx", "detector": bm1.OUT / "detector.onnx"}
    for g in which.split(","):
        for part, path in src.items():
            model = onnx.load(path)
            if g == "q4":
                from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
                qz = MatMulNBitsQuantizer(model, bits=4, block_size=BLOCK, is_symmetric=False, op_types_to_quantize=("MatMul",))
                qz.process()
                model = qz.model.model
            if g == "f16":
                fp16(model, big(model))
            else:
                weight_only(model, big(model))
            onnx.checker.check_model(model)
            dst = OUT / f"{part}.{g}.onnx"
            onnx.save(model, dst)
            print(dst, f"{dst.stat().st_size / 1e6:.1f} MB", flush=True)


def fp16(model, names):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    new = []
    for name in names:
        W = numpy_helper.to_array(inits[name]).astype(np.float16)
        g.initializer.remove(inits[name])
        g.initializer.append(numpy_helper.from_array(W, name + ".h"))
        new.append(helper.make_node("Cast", [name + ".h"], [name], to=TensorProto.FLOAT))
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new + nodes)


def sizes():
    return {g: round(sum((OUT / f"{p}.{g}.onnx").stat().st_size for p in ("mlm", "detector")) / 1e6, 1)
            for g in G if (OUT / f"mlm.{g}.onnx").exists()}


# --- numerics (BM1's measure; the fp32 graphs equal torch exactly, BM1)

NUM_SENTS = ("I want to by a new car tomorrow.", "She dont know where they went last night.",
             "The results was better then we expected.", "We will meet at the cafe after work.")


def numerics():
    import numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(m.MODEL)
    seqs = []
    for s in NUM_SENTS:
        ids = tok(s)["input_ids"]
        seqs += [ids[:i] + [tok.mask_token_id] + ids[i + 1:] for i in range(1, len(ids) - 1)]
    import onnxruntime as ort

    def sess(path):
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ref_m, ref_d = sess(m.ONNX / "model.onnx"), sess(bm1.OUT / "detector.onnx")
    got = {}
    for g in sizes():
        lp = {}
        for name, s in (("ref", ref_m), (g, sess(OUT / f"mlm.{g}.onnx"))):
            m.SESSION["sess"] = s
            lp[name] = np.concatenate(m.onnx_run(seqs))
        top = np.argsort(-lp["ref"], 1)[:, :20]
        d = np.abs(np.take_along_axis(lp[g], top, 1) - np.take_along_axis(lp["ref"], top, 1)).mean()
        agree = (lp[g].argmax(1) == lp["ref"].argmax(1)).mean()
        det = sess(OUT / f"detector.{g}.onnx")
        dp = 0.0
        for s in NUM_SENTS:
            ids = np.array([tok(s)["input_ids"]], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            dp = max(dp, float(np.abs(det.run(None, feed)[0] - ref_d.run(None, feed)[0]).max()))
        got[g] = {"positions": len(seqs), "top20_mean_abs_dlogp": round(float(d), 3), "argmax_agree": round(float(agree), 3),
                  "detector_max_abs_dp": round(dp, 4)}
        print(g, json.dumps(got[g]), flush=True)
    res = bm1.read(RESULT)
    res["numerics"], res["sizes"] = got, sizes()
    RESULT.write_text(json.dumps(res, indent=1), encoding="utf-8")


def speed(variant, graph, threads=1, budget=120):
    bm1.speed(variant, threads, graph, 300, budget)


# --- passes: G's gates with the graph's own detector; "noins" asks the gated words only, "ins" adds the insert pass

def setup(tier):
    from . import bf1
    from . import consolidate as c
    from . import everyday_t6 as t6
    bf1.use(ARM[tier])
    t6.adopted()
    c.load_labels(bf1.LABELS)
    return c


def gpass(graph, tier, name, mode="noins", budget=170, threads=3, shard="0/1"):
    c = setup(tier)
    bm1.use_onnx(threads, *bm1.GRAPHS[graph])
    i_sh, n_sh = map(int, shard.split("/"))  # shard i of n: every n-th pair, its own file, so one set runs in parallel too
    path = passes_path(graph, name if n_sh == 1 else f"{name}.s{i_sh}of{n_sh}")  # keys another file holds are not redone
    done, t0, k = bm1.read(path), START, bm1.knobs("G")
    other = {x: v for x, v in all_passes(graph).items() if x not in done}
    have = lambda x: x in done and (mode != "ins" or done[x]["ins"]) or x in other and (mode != "ins" or other[x]["ins"])
    mine = c.pairs_of("std", name)[i_sh::n_sh]
    want = [p for p in mine if not have(m.key(*p))]
    for i, (src, out) in enumerate(want):
        if time.time() - t0 > float(budget):
            break
        key = m.key(src, out)
        words, gaps = m.free_spans(src, out)
        caps = any(ch.isupper() for ch in out)
        if key not in done:
            spans, rw = bm1.gate(out, words, k, bm1.rw_onnx)
            prop = m.propose(out, words, [], has_caps=caps, real_words=spans)
            done[key] = {"prop": prop, "rw": {f"{a},{b}": p for (a, b), p in rw.items()}, "ins": False}
        if mode == "ins":
            done[key]["prop"]["ins"] = m.propose(out, words, gaps, has_caps=caps, real_words=[])["ins"]
            done[key]["ins"] = True
        if i % 500 == 499:
            path.write_text(json.dumps(done), encoding="utf-8")
    path.write_text(json.dumps(done), encoding="utf-8")
    left = sum(not have(m.key(*p)) for p in mine)
    print(f"{graph} {tier} {name} {shard} {mode}: {left} left ({time.time() - t0:.0f} s)", flush=True)


def torch_pass(name):
    """ADOPTED's fp32 passes (torch, as consolidate.mlm) for Standard-browser outputs the consolidated caches lack; kept apart."""
    c = setup("b")
    props, rw, mine = c.read(c.MLM_CACHE), c.read(c.RW_CACHE), bm1.read(TORCH)
    for src, out in c.pairs_of("std", name):
        k = m.key(src, out)
        if k in props and k in rw or k in mine:
            continue
        prop = m.propose(out, *m.free_spans(src, out), has_caps=any(ch.isupper() for ch in out))
        spans = [(it["s"], it["e"]) for it in prop["real"] if it["cls"] == "real" and it["cands"]]
        mine[k] = {"prop": prop, "rw": {f"{s},{e}": p for (s, e), p in m.rw_probs(out, spans).items()} if spans else {}}
    TORCH.write_text(json.dumps(mine), encoding="utf-8")
    print(name, len(mine), "torch entries")


# --- accuracy (bm1.outputs; ADOPTED recomputed beside, "full" = the cached fp32 passes; + CS2's commas)

def outputs(variant, pairs, passes):
    """bm1.outputs for this study's passes without re-gating: the pass already asked only G's gated words (same knobs, the stored
    detector probabilities), so bm1.gate would return the same spans; noins drops the insert items."""
    _, ins, _, _ = bm1.VARIANTS[variant]
    k = bm1.knobs(variant)
    outs = []
    for src, out in pairs:
        x = passes[m.key(src, out)]
        outs.append(m.apply_decisions(out, m.rw_props({**x["prop"], "ins": x["prop"]["ins"] if ins else []}, x["rw"]), k))
    return outs


def score(variant, tier, sets):
    from .cs2 import apply
    from .pf import score as pf_score
    c = setup(tier)
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    for k, v in bm1.read(TORCH).items():
        props.setdefault(k, v["prop"])
        rw.setdefault(k, v["rw"])
    graph = bm1.VARIANTS[variant][3]
    passes = all_passes(graph) if graph != "torch" else {}
    if bm1.VARIANTS[variant][1] and graph != "torch":
        assert all(v["ins"] for v in passes.values() if v), "ins pass incomplete"
    got = bm1.read(RESULT)
    for name in sets.split(","):
        pairs = c.pairs_of("std", name)
        if graph != "torch":
            missing = [p for p in pairs if m.key(*p) not in passes or bm1.VARIANTS[variant][1] and not passes[m.key(*p)]["ins"]]
            assert not missing, f"{len(missing)} passes missing ({graph} {name})"
        ref = bm1.outputs("full", pairs, props, rw, {})
        mine = outputs(variant, pairs, passes) if graph != "torch" else bm1.outputs(variant, pairs, props, rw, passes)
        a, b = apply(ref), apply(mine)
        memo = {}
        line = {"standard": pf_score(name, pairs, [o for _, o in pairs], memo), "adopted": pf_score(name, pairs, a, memo),
                "variant": pf_score(name, pairs, b, memo), "differing": sum(x != y for x, y in zip(a, b)),
                "rows": [{"src": s, "adopted": x, "variant": y} for (s, _), x, y in zip(pairs, a, b) if x != y][:40]}
        got = bm1.read(RESULT)  # re-read: parallel scorers write the same file
        got.setdefault(tier, {}).setdefault(variant, {})[name] = line
        print(variant, tier, name, json.dumps({x: line[x] for x in ("standard", "adopted", "variant", "differing")}), flush=True)
        RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")


def spot(rows="runs/spot20-rows.tsv", out="runs/spot20-bm2.tsv"):
    """Our spot rows (everyday dev): Standard-browser (.bf1b) and Standard-browser + BROWSER (F16 passes + CS2's commas)."""
    from .cs2 import apply
    from .pf import rows_of
    c = setup("b")
    passes = all_passes("f16")
    texts = [x.split("	")[3] for x in Path(rows).read_text(encoding="utf-8").splitlines()[1:] if x.split("	")[1] == "source"]
    by, std_b = {r["text"]: r for r in rows_of("dev")}, dict(c.pairs_of("std", "dev"))
    lines, exact = ["id	tier	same as gold	text"], {"a": 0, "f": 0}
    for x in texts:
        r, o = by[x], std_b[x]
        f = apply(outputs("BROWSER", [(x, o)], passes))[0]
        lines += [f"{r['id']}	source		{x}", f"{r['id']}	gold fixed		{r['fixed']}"]
        for label, y in (("a Standard-browser", o), ("f Standard-browser + BROWSER (BM2)", f)):
            exact[label[0]] += y == r["fixed"]
            lines.append(f"{r['id']}	{label}	{'yes' if y == r['fixed'] else 'no'}	{y}")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(texts)} rows -> {out}; exact", exact)


def judge():
    """The pass rule."""
    from .bf1 import value
    got, sp = bm1.read(RESULT), bm1.read(SPEED)
    viable = []
    for v, (_, ins, _, graph) in VARIANTS.items():
        acc = got.get("std", {}).get(v)
        t = sp.get(f"{'G' if ins else 'G-noins'}/{graph}/1")
        if not acc or not t or "dev" not in acc or "casual-real-dev" not in acc:
            continue
        dev, chat = acc["dev"], acc["casual-real-dev"]
        d = (value(dev["variant"], "dev"), value(dev["adopted"], "dev"))
        ch = (value(chat["variant"], "casual-real-dev"), value(chat["adopted"], "casual-real-dev"))
        fails = [x for x, bad in (("speed", t["model_ms_med"] > 150), ("dev", d[0] < d[1] - 0.3), ("chat", ch[0] > ch[1] + 0.3)) if bad]
        size = sizes()[graph]
        print(v, f"{size} MB", f"{t['model_ms_med']} ms", "dev %.2f (adopted %.2f)" % d, "chat %.2f (adopted %.2f)" % ch,
              "VIABLE" if not fails else f"fails {fails}")
        if not fails:
            viable.append((size, -d[0], v))
    print("winner:", min(viable)[2] if viable else None)


def selftest():
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    W = np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32)
    g = helper.make_graph([helper.make_node("MatMul", ["x", "W"], ["y"])], "t", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])], [numpy_helper.from_array(W, "W")])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    weight_only(model, ["W"])
    onnx.checker.check_model(model)
    x = np.ones((1, 8), dtype=np.float32)
    y = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    scale = np.abs(W).max(0) / 127
    assert np.allclose(y, x @ (np.round(W / scale) * scale), atol=1e-5) and not np.allclose(y, x @ W, atol=1e-7)
    prop = {"real": [], "ins": [{"pos": 2, "w": "to", "lp": 0.0, "delta": 99.0}]}
    assert m.apply_decisions("I go", prop, {**m.DEFAULT, **m.ADOPTED}) == "I to go"
    assert m.apply_decisions("I go", prop, {**m.DEFAULT, **m.BROWSER}) == "I go"  # BROWSER: no insert pass
    print("ok")


if __name__ == "__main__":
    {"export": export, "numerics": numerics, "speed": speed, "pass": gpass, "torch": torch_pass, "score": score, "judge": judge,
     "spot": spot, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
