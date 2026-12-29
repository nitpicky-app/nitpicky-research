"""Browser-sized real-word check (study): can the masked-LM check (everyday_mlm.ADOPTED = BF1) fit a browser?
Gates that skip MLM work which cannot change the output, an int8 MLM whose vocabulary table is int8 and shared by the embedding
lookup and the head, an int8 detector, and two smaller-scope variants. The pass rule was fixed before scoring.

uv run --extra models python -m nitpicky_eval.bm1 export                 (data/onnx/bm1: mlm.int8.onnx, detector.onnx, detector.int8.onnx)
uv run --extra models python -m nitpicky_eval.bm1 speed <variant> <threads> [int8|fp32] [n]   (ms a sentence -> runs/bm1-speed.json)
uv run --extra models python -m nitpicky_eval.bm1 pass <set> [seconds]   (int8 MLM + detector passes over ND8's words; resumable)
uv run --extra models python -m nitpicky_eval.bm1 score <variant> [sets] (inside Standard + MLM, vs ADOPTED -> runs/bm1.json)
uv run --extra models python -m nitpicky_eval.bm1 selftest
"""
import json
import re
import sys
import time
from pathlib import Path

from nitpicky_model import spell

from . import everyday_mlm as m

OUT = Path("data/onnx/bm1")
SETS = ("dev", "casual-real-dev", "bea19-dev", "conll14")
PASSES, RESULT, SPEED = Path("runs/bm1-passes.json"), Path("runs/bm1.json"), Path("runs/bm1-speed.json")
NO_DET = {"rw_gate": None}
GRAPHS = {"fp32": ("../mlm/model.onnx", "detector.onnx")}  # speed graph name -> (MLM, detector) under OUT; "int8" = use_onnx's default (BM2 adds its own)
# name: (knobs over ADOPTED, inserts, unknown words only, backend). "torch" = the cached fp32 passes (consolidate-mlm/-rw);
# "int8" = this study's int8 passes. "full" = ADOPTED with no gates (the speed reference).
VARIANTS = {"full": ({}, True, False, "torch"), "G": ({}, True, False, "torch"), "G-noins": ({}, False, False, "torch"),
            "ND": (NO_DET, True, False, "torch"), "UNK": ({}, False, True, "torch"),
            "Q8": ({}, True, False, "int8"), "Q8-noins": ({}, False, False, "int8"), "ND8": (NO_DET, True, False, "int8"),
            "UNK8": ({}, False, True, "int8")}


def knobs(variant):
    return {**m.DEFAULT, **m.ADOPTED, **VARIANTS[variant][0]}


# --- gates (what is known before the MLM)

def pre_class(text, s, e, k):
    """The word's class ("real" / "unknown") if the MLM could still change it under knobs k, judged before the MLM: propose's
    classes, apply_decisions' candidate filters (cand_min, max_d, min_len, dialect) and MP1's word-only acronym block; else None."""
    w = text[s:e]
    start = not re.search(r"\w", text[:s]) or re.search(r"[.!?][\"')\]]*\s+$", text[:s])
    cls = "real" if m.LOWER.fullmatch(w) and spell.known(w) else "unknown" if m.LOWER.fullmatch(w) else \
        "start" if start and m.TITLE.fullmatch(w) else None
    if cls is None or (cls == "start" and not k["starts"]) or len(w) < max(2, k["min_len"]) or m.skipped(text, s, e):
        return None
    if k.get("acronym") and w.islower() and len(w) <= k["acronym"] and not m.VOWEL.search(w.lower()):
        return None
    counts = spell.counts()
    if not any(counts.get(c, 0) >= k["cand_min"] and d <= k["max_d"] and not m.dialect_swap(w, c) for c, d in m.candidates(w.lower()).items()):
        return None
    return cls


def gate(text, words, k, rw, unknown_only=False):
    """The word spans the MLM must read: pre_class passes, and a dictionary word also needs the detector's p >= rw_gate (rw: {(s, e): p};
    callable(text, spans) -> that dict, called only when needed) and the main tagger's keep < keep. -> (spans, rw dict)."""
    cls = {sp: pre_class(text, *sp, k) for sp in words}
    cand = [sp for sp, x in cls.items() if x == "unknown" or x == "real" and not unknown_only]
    real = [sp for sp in cand if cls[sp] == "real"]
    if callable(rw):
        rw = rw(text, real) if real and k.get("rw_gate") is not None else {}
    keep = k.get("keep")
    return [sp for sp in cand if cls[sp] == "unknown" or (k.get("rw_gate") is None or rw.get(sp, 0.0) >= k["rw_gate"])
            and (keep is None or spell.keep_prob(text, sp[0]) < keep)], rw


def filtered(prop, spans, inserts):
    spans = set(map(tuple, spans))
    return {**prop, "real": [it for it in prop["real"] if (it["s"], it["e"]) in spans], "ins": prop["ins"] if inserts else []}


# --- ONNX graphs

def share_table(src, dst, gather, head=None):
    """dst = src with the word-embedding table int8 (per-row scales), stored once as [hidden, vocab] and read by the embedding
    lookup (Gather on axis 1) and, if head names the vocabulary Gemm, by the head (MatMulInteger on dynamically quantized input)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    model = onnx.load(src)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    nodes = list(g.node)
    by = {n.name: n for n in nodes}
    ga = by[gather]
    W = numpy_helper.to_array(inits[ga.input[0]]).astype(np.float32)
    scale = (np.abs(W).max(1) / 127).astype(np.float32)
    q = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)
    g.initializer.extend([numpy_helper.from_array(np.ascontiguousarray(q.T), "bm_table"), numpy_helper.from_array(scale, "bm_scale"),
                          numpy_helper.from_array(np.array([-1], dtype=np.int64), "bm_axes")])
    ids, out = ga.input[1], ga.output[0]
    new = {gather: [helper.make_node("Gather", ["bm_table", ids], ["bm_g0"], axis=1),
                    helper.make_node("Transpose", ["bm_g0"], ["bm_g1"], perm=[1, 2, 0]),
                    helper.make_node("Cast", ["bm_g1"], ["bm_g2"], to=TensorProto.FLOAT),
                    helper.make_node("Gather", ["bm_scale", ids], ["bm_g3"]),
                    helper.make_node("Unsqueeze", ["bm_g3", "bm_axes"], ["bm_g4"]),
                    helper.make_node("Mul", ["bm_g2", "bm_g4"], [out])]}
    if head:  # the quantizer has split the vocabulary Gemm into Transpose(Identity(table)) -> MatMul -> Add(bias)
        hd = by[head]
        made = {o: n for n in nodes for o in n.output}
        tr = made[hd.input[1]]
        idn = made.get(tr.input[0])
        assert hd.op_type == "MatMul" and tr.op_type == "Transpose" and (idn.input[0] if idn else tr.input[0]) == ga.input[0], hd
        new[head] = [helper.make_node("DynamicQuantizeLinear", [hd.input[0]], ["bm_h0", "bm_h0s", "bm_h0z"]),
                     helper.make_node("MatMulInteger", ["bm_h0", "bm_table", "bm_h0z"], ["bm_h1"]),
                     helper.make_node("Cast", ["bm_h1"], ["bm_h2"], to=TensorProto.FLOAT),
                     helper.make_node("Mul", ["bm_h2", "bm_h0s"], ["bm_h3"]),
                     helper.make_node("Mul", ["bm_h3", "bm_scale"], [hd.output[0]])]
        new[tr.name] = []
        if idn:
            new[idn.name] = []
    del g.node[:]
    g.node.extend([x for n in nodes for x in new.get(n.name, [n])])
    used = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def export():
    """The int8 MLM (from EV8's fp32 graph, data/onnx/mlm/model.onnx) and the detector (fp32, then int8), both with share_table."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    OUT.mkdir(parents=True, exist_ok=True)
    gather, head = "/roberta/embeddings/word_embeddings/Gather", "/lm_head/decoder/Gemm_MatMul"
    tmp = OUT / "mlm.tmp.onnx"
    quantize_dynamic(m.ONNX / "model.onnx", tmp, weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=[gather, head])  # quantize_dynamic names the head's MatMul so
    share_table(tmp, OUT / "mlm.int8.onnx", gather, head)
    tmp.unlink()
    import torch
    from transformers import AutoModelForTokenClassification

    class Slip(torch.nn.Module):  # (ids, mask) -> P(slip) per token, as rw_probs reads it
        def __init__(self, mod):
            super().__init__()
            self.m = mod

        def forward(self, ids, att):
            pos = att.cumsum(1) * att + self.m.config.pad_token_id
            return self.m(input_ids=ids, attention_mask=att, position_ids=pos).logits.float().softmax(-1)[..., 1]
    det = AutoModelForTokenClassification.from_pretrained(m.RW_HEAD, dtype=torch.float32).eval()
    ids = torch.tensor([[0, 713, 16, 10, 1296, 4, 2]])
    torch.onnx.export(Slip(det), (ids, torch.ones_like(ids)), str(OUT / "detector.onnx"), input_names=["input_ids", "attention_mask"],
                      output_names=["p"], dynamic_axes={"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}, "p": {0: "b", 1: "n"}},
                      opset_version=17, dynamo=False)
    import onnx
    dg = next(n.name for n in onnx.load(OUT / "detector.onnx").graph.node if n.op_type == "Gather" and "word_embeddings" in n.input[0])
    quantize_dynamic(OUT / "detector.onnx", tmp, weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=[dg])
    share_table(tmp, OUT / "detector.int8.onnx", dg)
    tmp.unlink()
    for f in ("mlm.int8.onnx", "detector.onnx", "detector.int8.onnx"):
        print(f, f"{(OUT / f).stat().st_size / 1e6:.1f} MB")


class Timed:
    """An onnxruntime session that adds its run time to .t (seconds) and counts rows / masked rows."""
    def __init__(self, path, threads):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = int(threads), 1
        self.sess, self.t, self.rows, self.calls = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]), 0.0, 0, 0

    def run(self, out, feed):
        t0 = time.perf_counter()
        got = self.sess.run(out, feed)
        self.t += time.perf_counter() - t0
        self.rows += len(feed["input_ids"])
        self.calls += 1
        return got


DET = {}


def use_onnx(threads=4, mlm_file="mlm.int8.onnx", det_file="detector.int8.onnx"):
    m.SESSION["sess"] = Timed(OUT / mlm_file, threads)
    m.run = m.onnx_run
    DET["sess"] = Timed(OUT / det_file, threads)
    from transformers import AutoTokenizer
    DET["tok"] = AutoTokenizer.from_pretrained(m.RW_HEAD)


def rw_onnx(text, spans):
    """everyday_mlm.rw_probs through the ONNX detector."""
    import numpy as np
    tok = DET["tok"]
    enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True)
    at = {}
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b > a:
            at.setdefault(a + 1 if text[a:a + 1] == " " else a, i)
    ids = np.array([enc["input_ids"]], dtype=np.int64)
    p = DET["sess"].run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
    return {(s, e): round(float(p[at[s]]), 5) for s, e in spans if s in at}


# --- speed

def speed(variant, threads=1, graph="int8", n=300, budget=None):
    """ms a sentence: the first n sentences of everyday dev and of casual-real dev, each as Standard's output with every word free.
    variant names the gates (its backend is ignored); graph int8 (this study's) or fp32 (EV8's MLM + the fp32 detector).
    Model ms (detector + MLM forwards) is the rule's number; the gating (candidate search, keep) is timed beside.
    budget (seconds): resumable in slices, the rows kept in <SPEED>.rows.json until all sentences are timed (BM2)."""
    import statistics
    from .everyday_diagnose import sentences
    from .pf import rows_of
    n = int(n)
    _, inserts, unk, _ = VARIANTS[variant]
    k = knobs(variant)
    use_onnx(threads, *GRAPHS.get(graph, ()))
    sents = []
    for name in ("dev", "casual-real-dev"):
        sents += [s for parts in sentences([r["text"] for r in rows_of(name)[:n]]) for _, s in parts][:n]
    from . import everyday_t6 as t6
    t6.adopted()  # keep reads the main tagger: its pass runs here, before the clock
    for s in sents:
        spell.label_probs(s)
    m.mlm()
    m.propose("Warm up the model.", *m.free_spans("Warm up the model.", "Warm up the model."))
    rw_onnx("Warm up the model.", [(0, 4)])
    tag, part = f"{variant}/{graph}/{threads}", SPEED.with_suffix(".rows.json")
    saved = read(part) if budget else {}
    rows, t_start = saved.get(tag, []), time.time()
    for s in sents[len(rows):]:
        if budget and time.time() - t_start > float(budget):
            break
        words, gaps = m.free_spans(s, s)
        ms, md = m.SESSION["sess"], DET["sess"]
        t_m, t_d, r_m = ms.t, md.t, ms.rows
        t0 = time.perf_counter()
        if variant.startswith("full"):
            real, rw = True, rw_onnx(s, words)
        else:
            real, rw = gate(s, words, k, rw_onnx, unk)
        t_gate = time.perf_counter() - t0 - (md.t - t_d)
        prop = m.propose(s, words, gaps if inserts else [], has_caps=any(ch.isupper() for ch in s), real_words=real)
        m.apply_decisions(s, m.rw_props(prop, {f"{a},{b}": p for (a, b), p in rw.items()}), k)
        rows.append({"model_ms": (ms.t - t_m + md.t - t_d) * 1000, "det_ms": (md.t - t_d) * 1000, "gate_ms": t_gate * 1000,
                     "total_ms": (time.perf_counter() - t0) * 1000, "seqs": ms.rows - r_m, "words": len(words),
                     "read": len(words) if real is True else len(real)})
    if budget:
        saved[tag] = rows
        part.write_text(json.dumps(saved), encoding="utf-8")
        if len(rows) < len(sents):
            print(f"{tag}: {len(rows)}/{len(sents)} sentences timed")
            return
    q = lambda key, p: round(statistics.quantiles([r[key] for r in rows], n=100)[p - 1], 1)
    got = {"variant": variant, "graph": graph, "threads": int(threads), "sentences": len(rows),
           **{f"{key}_{x}": (round(statistics.median(r[key] for r in rows), 1) if x == "med" else q(key, 95))
              for key in ("model_ms", "det_ms", "gate_ms", "total_ms") for x in ("med", "p95")},
           "seqs_mean": round(statistics.mean(r["seqs"] for r in rows), 2), "words_mean": round(statistics.mean(r["words"] for r in rows), 2),
           "read_mean": round(statistics.mean(r["read"] for r in rows), 2), "zero_seq_share": round(sum(r["seqs"] == 0 for r in rows) / len(rows), 3)}
    all_ = json.loads(SPEED.read_text(encoding="utf-8")) if SPEED.exists() else {}
    all_[f"{variant}/{graph}/{threads}"] = got
    SPEED.write_text(json.dumps(all_, indent=1), encoding="utf-8")
    print(json.dumps(got))


# --- the int8 passes (one per pair: ND8's words + every slot; Q8 / UNK8 / the noins variants are subsets)

def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def setup():
    """The BF1 bundle's Standard + MLM context (bf1.score's): std outputs .bf1, the main tagger for keep, its label cache."""
    from . import bf1
    from . import consolidate as c
    from . import everyday_t6 as t6
    bf1.use("bundle")
    t6.adopted()
    c.load_labels(bf1.LABELS)
    return c


def int8_pass(name, budget=480):
    c = setup()
    use_onnx(4)
    done, t0, k = read(PASSES), time.time(), knobs("ND8")
    todo = [p for p in c.pairs_of("std", name) if m.key(*p) not in done]
    for i, (src, out) in enumerate(todo):
        if time.time() - t0 > float(budget):
            break
        words, gaps = m.free_spans(src, out)
        k_all = {**k, "rw_gate": 0.0}  # the detector on every candidate dictionary word (Q8 gates on it later)
        cls = {sp: pre_class(out, *sp, k) for sp in words}
        real = [sp for sp, x in cls.items() if x == "real"]
        rw = rw_onnx(out, real) if real else {}
        spans, _ = gate(out, words, k_all, rw)
        prop = m.propose(out, words, gaps, has_caps=any(ch.isupper() for ch in out), real_words=spans)
        done[m.key(src, out)] = {"prop": prop, "rw": {f"{a},{b}": p for (a, b), p in rw.items()}}
        if i % 300 == 299:
            PASSES.write_text(json.dumps(done), encoding="utf-8")
    PASSES.write_text(json.dumps(done), encoding="utf-8")
    left = sum(m.key(*p) not in done for p in c.pairs_of("std", name))
    print(f"{name}: {left} left ({time.time() - t0:.0f} s)")


# --- accuracy inside Standard + MLM (+ CS2's commas, the judged layer)

def outputs(variant, pairs, props, rw, passes):
    k, inserts, unk, backend = VARIANTS[variant]
    k = knobs(variant)
    outs = []
    for src, out in pairs:
        key = m.key(src, out)
        if backend != "torch":  # this study's int8 passes, or a later study's (BM2)
            prop, r = passes[key]["prop"], passes[key]["rw"]
        else:
            prop, r = props[key], rw[key]
        if variant != "full":
            words, _ = m.free_spans(src, out)
            spans, _ = gate(out, words, k, {tuple(map(int, x.split(","))): p for x, p in r.items()}, unk)
            prop = filtered(prop, spans, inserts)
        outs.append(m.apply_decisions(out, m.rw_props(prop, r), k))
    return outs


def score(variant, sets=",".join(SETS)):
    from .cs2 import apply
    from .pf import score as pf_score
    c = setup()
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    passes = read(PASSES) if VARIANTS[variant][3] == "int8" else {}
    got = read(RESULT)
    for name in sets.split(","):
        pairs = c.pairs_of("std", name)
        ref = outputs("full", pairs, props, rw, {})
        mine = outputs(variant, pairs, props, rw, passes)
        a, b = apply(ref), apply(mine)
        memo = {}
        diff = [{"src": s, "adopted": x, "variant": y} for (s, _), x, y in zip(pairs, a, b) if x != y]
        line = {"adopted": pf_score(name, pairs, a, memo), "variant": pf_score(name, pairs, b, memo), "differing": len(diff),
                "differing_mlm": sum(x != y for x, y in zip(ref, mine)), "rows": diff[:40]}
        got.setdefault(variant, {})[name] = line
        print(variant, name, json.dumps({x: line[x] for x in ("adopted", "variant", "differing", "differing_mlm")}), flush=True)
        RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")


def selftest():
    k = knobs("G")
    t = "I want to by a new car tomorow and drive it."
    words = [w.span() for w in m.WORD.finditer(t)]
    assert pre_class(t, 0, 1, k) is None  # one letter
    assert pre_class(t, *words[[t[a:b] for a, b in words].index("tomorow")], k) == "unknown"
    by = words[[t[a:b] for a, b in words].index("by")]
    spans, _ = gate(t, words, {**k, "keep": None}, {by: 0.5})
    assert by in spans and all(pre_class(t, *sp, k) for sp in spans)
    spans, _ = gate(t, words, {**k, "keep": None}, {by: 0.01})
    assert by not in spans
    spans, _ = gate(t, words, {**k, "keep": None}, {}, unknown_only=True)
    assert [t[a:b] for a, b in spans] == ["tomorow"]
    prop = {"real": [{"s": 0, "e": 1}, {"s": 2, "e": 6}], "ins": [1]}
    assert filtered(prop, [(2, 6)], False) == {"real": [{"s": 2, "e": 6}], "ins": []}
    print("ok")


if __name__ == "__main__":
    {"export": export, "speed": speed, "pass": int8_pass, "score": score, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
