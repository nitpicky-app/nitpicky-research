"""The native engine's heads (desktop/engine/src/heads.rs) must give exactly what extension/public/heads.js gives: the decoded weights
(floats), each head's network and softmax, the sound-alike and possessive heads' candidates and edits, the punctuation head as the
run-on scorer (its 60-word windows), and runons.js driven by that scorer with the shipped flagMin 0.6.

heads.js is pure (no onnxruntime), so Node runs it directly. Both sides get identical inputs: the real head-*.json files and seeded
random float32 vectors standing in for the tagger's hidden layer. Words are given with their character offsets (the texts are BMP
only, so JavaScript's UTF-16 offsets are the same numbers). Weights, logits and every decision must be equal exactly; floats that
come out of exp (softmax values, candidate probabilities, punct scores) within a relative 1e-12 (absolute floor 1e-15), since V8's
Math.exp and the Windows CRT exp differ in the last bit on identical inputs (controller ruling).

Two folders, each its own arm: G8's (data/onnx/browser2-heads) and HD1's (data/onnx/se2-heads, the heads on SE2's encoder).

uv run --no-sync python -m nitpicky_model.test_heads_parity
"""
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from nitpicky_model import rust_engine

EXT = Path("extension/public").resolve()
MODEL_DIRS = [Path("data/onnx/browser2-heads").resolve(), Path("data/onnx/se2-heads").resolve()]
HEADS = ("soundalike", "possessive", "punct")
SCRIPT = """
const fs = require("fs");
const [ext, casesPath, outPath] = process.argv.slice(2);
require(ext + "/rules.js");
require(ext + "/heads.js");
require(ext + "/runons.js");
const H = globalThis.NitpickyHeads, cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const pool = cases.pool.map((v) => Float32Array.from(v));
const heads = {};
for (const name of ["soundalike", "possessive", "punct"]) heads[name] = JSON.parse(fs.readFileSync(cases.modelDir + "/head-" + name + ".json", "utf8"));
const out = { floats: {}, network: {}, softmax: {} };
for (const [name, doc] of Object.entries(heads)) {
  out.floats[name] = Object.fromEntries(["w1", "b1", "w2", "b2"].map((k) => [k, Array.from(H.floats(doc[k]))]));
  const run = H.network(doc);
  out.network[name] = pool.map((v) => Array.from(run(v)));
  out.softmax[name] = out.network[name].map((l) => H.softmax(l));
}
out.floats.extra = cases.floats.map((s) => Array.from(H.floats(s)));
const vectorAt = (c) => (pos) => (c.vecs[pos] === null || c.vecs[pos] === undefined ? null : pool[c.vecs[pos]]);
const sound = H.soundalike(heads.soundalike);
out.find = cases.sound.map((c) => sound.find(c.words.map((w) => w[0])));
out.sound = cases.sound.map((c) => { const cands = sound.candidates(c.text, c.words, vectorAt(c)); return { cands, edits: sound.edits(c.text, cands) }; });
out.soundEdits = cases.soundEdits.map((c) => sound.edits(c.text, c.cands));
const known = new Set(cases.known), poss = H.possessive(heads.possessive, (w) => known.has(w), new Set(cases.inflected));
out.possessive = cases.possessive.map((c) => { const cands = poss.candidates(c.text, c.words, vectorAt(c)); return { cands, edits: poss.edits(c.text, cands) }; });
out.possEdits = cases.possEdits.map((c) => poss.edits(c.text, c.cands));
// The stand-in for tagger-engine.js's read: a word's vector depends on the word, its place in the window and the window's length.
const reader = (c) => { const of = new Map(Object.entries(c.vecOf)); return async (tokens) => (c.unread ? null : (k) => {
  const i = of.get(tokens[k + 1]);
  return i === undefined ? null : pool[(i + k + tokens.length) % pool.length];
}); };
(async () => {
  out.punct = [];
  for (const c of cases.punct) out.punct.push(await H.punctScorer(heads.punct, reader(c))(c.words));
  out.runons = [];
  for (const c of cases.runons) out.runons.push(await globalThis.NitpickyRunOns.create({ scorer: H.punctScorer(heads.punct, reader(c)), flagMin: 0.6 }).fix(c.text));
  fs.writeFileSync(outPath, JSON.stringify(out));
})();
"""


def place(tokens, rng, glue_hyphen=0.0):
    """Tokens -> (text, [[word, start, end]]); a token starting with an apostrophe is glued to the one before, as spaCy splits it."""
    text, words = "", []
    for t in tokens:
        if text and not t.startswith("'"):
            text += "-" if rng.random() < glue_hyphen else " "
        words.append([t, len(text), len(text) + len(t)])
        text += t
    return text, words


def cases(rng, model_dir):
    pool = [(rng.standard_normal(768) * rng.uniform(0.3, 3.0)).astype(np.float32).astype(float).tolist() for _ in range(64)]
    vec = lambda n: [None if rng.random() < 0.1 else int(rng.integers(64)) for _ in range(n)]
    sound_doc = json.loads((model_dir / "head-soundalike.json").read_text(encoding="utf-8"))
    poss_doc = json.loads((model_dir / "head-possessive.json").read_text(encoding="utf-8"))
    members = sound_doc["members"]
    set_of = {i: k for k, s in enumerate(sound_doc["sets"]) for i in s}
    fill = ["the", "dog", "said", "I", "think", "we", "went", "home", "and", "park", "Mr.", "yesterday", "she", "is", "very", ".",
            ",", "...", "(", '"', "“", "‘", ":", "café", "naïve", "It", "THE"]

    sound, sound_edits = [], []
    for _ in range(200):
        tokens = []
        for _ in range(int(rng.integers(3, 14))):
            if rng.random() < 0.45:
                m = members[int(rng.integers(len(members)))]
                tokens += [m[0].capitalize() if rng.random() < 0.3 else m[0], *m[1:]]
            else:
                tokens.append(fill[int(rng.integers(len(fill)))])
        text, words = place(tokens, rng, glue_hyphen=0.08)
        sound.append({"text": text, "words": words, "vecs": vec(len(words))})
        single = {m[0]: i for i, m in enumerate(members) if len(m) == 1}
        cands = []
        for w, s, e in words:
            if w.lower() in single:
                k = set_of[single[w.lower()]] if rng.random() < 0.9 else 999  # 999: a set with no threshold (1.01)
                th = sound_doc["thresholds"].get(str(k), 0.95)
                p = [0.5, th - 1e-9, th, 0.9999999, 1.0][int(rng.integers(5))]
                cands.append({"start": s, "end": e, "replacement": "X", "p": p, "set": k})
        sound_edits.append({"text": text, "cands": cands})

    owners = ["dogs", "cats", "James", "boss", "teachers", "class", "bus", "news", "DOGS", "McAdams", "parents", "Ross", "kids", "its",
              "girls", "Uss", "ox", "series", "friends", "brothers", "café", "ladies"]
    nexts = ["toy", "car", "house", "friends", "the", "and", "is", "went", "runs", "eaten", "bone", "'", "’", ".", ",", "-", "new"]
    known = {"dogs", "dog", "cats", "cat", "boss", "teachers", "class", "news", "parents", "parent", "kids", "girls", "girl", "friends",
             "friend", "brothers", "brother", "ladies", "lady", "toy", "car", "house", "bone", "series"}  # not "kid", not "teacher"
    possessive, poss_edits = [], []
    for _ in range(200):
        tokens = []
        for _ in range(int(rng.integers(3, 12))):
            r = rng.random()
            pick = owners if r < 0.4 else nexts if r < 0.8 else fill
            tokens.append(pick[int(rng.integers(len(pick)))])
        text, words = place(tokens, rng, glue_hyphen=0.08)
        if rng.random() < 0.15 and words:  # an apostrophe right after a word (text[end] is "'")
            w = words[int(rng.integers(len(words)))]
            text = text[:w[2]] + "'" + text[w[2]:]
            words = [x if x[1] < w[2] else [x[0], x[1] + 1, x[2] + 1] for x in words]
        possessive.append({"text": text, "words": words, "vecs": vec(len(words))})
        combos = [(0.95, 0.03), (0.03, 0.95), (0.5, 0.5), (0.89, 0.1), (0.9, 0.05), (0.45, 0.45), (0.05, 0.9)]
        cands = []
        for w, s, e in words:
            if w.lower().endswith("s"):
                p_s, p_sp = combos[int(rng.integers(len(combos)))]
                cands.append({"start": s, "end": e, "word": w, "pKeep": 1 - p_s - p_sp, "pS": p_s, "pSp": p_sp})
        poss_edits.append({"text": text, "cands": cands})

    vocab = ["we", "went", "to", "the", "park", "and", "then", "she", "said", "that", "it", "was", "late", "so", "home", "i", "think",
             "you", "are", "right", "because", "traffic", "is", "bad", "Friday", "tomorrow", "maybe", "never", "dog", "ran"]
    # density: the share of words with a vector; a sparse map leaves the scorer unsure, so long stretches are forced and flagged
    vec_of = lambda density=0.9: {w: int(rng.integers(64)) for w in vocab if rng.random() < density}
    punct = [{"words": [vocab[int(rng.integers(len(vocab)))] for _ in range(n)], "vecOf": vec_of(), "unread": False}
             for n in (1, 10, 59, 60, 61, 75, 100, 105, 106, 150, 200, 333)]
    punct.append({"words": vocab[:20], "vecOf": vec_of(), "unread": True})
    extras = ["it's", "(for", "literary--Flannery", "dog,", "late.", "right;", "home!", "why?", "x'y", "don't", "Mr.", "été", "o'clock"]
    runons = []
    for i in range(80):
        tokens = []
        for _ in range(int(rng.integers(18, 95))):
            pick = extras if rng.random() < 0.08 else vocab
            tokens.append(pick[int(rng.integers(len(pick)))])
        if i % 3 == 0:
            tokens[0] = tokens[0].capitalize()
        density = (0.9, 0.04, 0.1, 0.2)[i % 4]
        runons.append({"text": ("  " if i % 7 == 0 else "") + " ".join(tokens) + (" \n" if i % 5 == 0 else ""), "vecOf": vec_of(density),
                       "unread": i == 79})
    runons.append({"text": "", "vecOf": {}, "unread": False})
    runons.append({"text": "   ", "vecOf": {}, "unread": False})

    floats = ["", "AAAAAA==", "AACAPwAAAMA=", base64.b64encode(np.array(pool[0][:50], dtype="<f4").tobytes()).decode()]
    return {"modelDir": str(model_dir), "pool": pool, "floats": floats, "sound": sound, "soundEdits": sound_edits,
            "possessive": possessive, "possEdits": poss_edits, "known": sorted(known), "inflected": ["went", "runs", "eaten", "was", "goes"],
            "punct": punct, "runons": runons}


def numbers(x):
    """Every number in a nested structure, in order."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)
    elif isinstance(x, dict):
        for k in sorted(x):
            yield from numbers(x[k])
    elif isinstance(x, list):
        for v in x:
            yield from numbers(v)


def compare(name, js, rs):
    """Exact equality; on a difference, the count of differing numbers and the largest gap, then the first differing item."""
    assert js, f"{name}: nothing to compare"
    if js == rs:
        return True
    a, b = list(numbers(js)), list(numbers(rs))
    gaps = [abs(x - y) for x, y in zip(a, b) if x != y]
    print(f"{name}: DIFFERS ({len(a)} vs {len(b)} numbers, {len(gaps)} differ, max difference {max(gaps, default=0):.3g})")
    if isinstance(js, list) and isinstance(rs, list):
        for i, (x, y) in enumerate(zip(js, rs)):
            if x != y:
                print(f"  first at [{i}]\n  js   {json.dumps(x)[:400]}\n  rust {json.dumps(y)[:400]}")
                break
    return False


def close(js, rs, gaps):
    """Equal, except that a float (on either side) may differ by a relative 1e-12, with an absolute floor of 1e-15 near 0; ints on
    both sides and every string and structure must be equal. Each float gap goes into `gaps`. For values that come out of exp
    (softmax): V8's Math.exp and the Windows CRT exp that Rust calls differ in the last bit on bit-identical inputs."""
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if num(js) and num(rs) and (isinstance(js, float) or isinstance(rs, float)):
        gaps.append(abs(js - rs))
        return abs(js - rs) <= max(1e-12 * max(abs(js), abs(rs)), 1e-15)
    if isinstance(js, dict) and isinstance(rs, dict):
        return js.keys() == rs.keys() and all([close(js[k], rs[k], gaps) for k in js])
    if isinstance(js, list) and isinstance(rs, list):
        return len(js) == len(rs) and all([close(x, y, gaps) for x, y in zip(js, rs)])
    return js == rs


def compare_close(name, js, rs, gaps):
    """close(), printing the first differing item when it fails."""
    if close(js, rs, gaps):
        return True
    print(f"{name}: DIFFERS beyond the exp tolerance")
    for i, (x, y) in enumerate(zip(js, rs)):
        if not close(x, y, []):
            print(f"  first at [{i}]\n  js   {json.dumps(x)[:400]}\n  rust {json.dumps(y)[:400]}")
            break
    return False


def main():
    for model_dir in MODEL_DIRS:
        if not model_dir.is_dir():
            print(f"SKIP {model_dir}: the model folder is missing, so its heads are not checked")
            continue
        print(f"== {model_dir.relative_to(Path.cwd())}")
        check(model_dir)


def selftest():
    """A missing model folder prints a SKIP line that names it (no traceback)."""
    import contextlib
    import io
    global MODEL_DIRS
    saved, MODEL_DIRS = MODEL_DIRS, [Path("no-such-model-folder").resolve()]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            main()
    finally:
        MODEL_DIRS = saved
    assert "SKIP" in out.getvalue() and "no-such-model-folder" in out.getvalue(), out.getvalue()
    print("selftest ok")


def check(model_dir):
    data = cases(np.random.default_rng(7), model_dir)
    with tempfile.TemporaryDirectory() as d:
        script, case_file, js_out, rs_out = (Path(d) / n for n in ("heads.js", "cases.json", "js.json", "rust.json"))
        script.write_text(SCRIPT, encoding="utf-8")
        case_file.write_text(json.dumps(data), encoding="utf-8")
        subprocess.run(["node", str(script), str(EXT), str(case_file), str(js_out)], check=True)
        rust_engine.run("heads", str(case_file), str(rs_out))
        js, rs = (json.loads(p.read_text(encoding="utf-8")) for p in (js_out, rs_out))
    # A third opinion on the weights: numpy's little-endian float32 decode.
    for name in HEADS:
        doc = json.loads((model_dir / f"head-{name}.json").read_text(encoding="utf-8"))
        for k in ("w1", "b1", "w2", "b2"):
            assert js["floats"][name][k] == np.frombuffer(base64.b64decode(doc[k]), "<f4").astype(float).tolist(), f"js floats {name}.{k}"
    # Bit-exact: the weights, the logits (no exp on the way), and every decision (finds, edits, run-on fixes and flags).
    exact = [compare(key, js[key], rs[key]) for key in ("floats", "network", "find", "soundEdits", "possEdits", "runons")]
    exact += [compare(f"{key} edits", [x["edits"] for x in js[key]], [x["edits"] for x in rs[key]]) for key in ("sound", "possessive")]
    # Within the exp tolerance: what comes out of softmax (its values, the candidates' probabilities, the punct scores).
    gaps = []
    tolerant = [compare_close(key, js[key], rs[key], gaps) for key in ("softmax", "punct")]
    tolerant += [compare_close(f"{key} candidates", [x["cands"] for x in js[key]], [x["cands"] for x in rs[key]], gaps) for key in ("sound", "possessive")]
    ok = all(exact) and all(tolerant)
    print(f"softmax-derived floats: {len(gaps)} compared, {sum(g > 0 for g in gaps)} differ in the last bits, max difference "
          f"{max(gaps, default=0):.3g} (tolerance: relative 1e-12, absolute floor 1e-15)")
    n_floats = sum(len(v) for name in HEADS for v in js["floats"][name].values())
    print(f"floats: {n_floats} weights of 3 heads + {len(js['floats']['extra'])} extra strings; network/softmax: {len(data['pool'])} vectors "
          f"x 3 heads")
    print(f"sound-alike: {len(data['sound'])} texts, {sum(len(f) for f in js['find'])} found, {sum(len(s['cands']) for s in js['sound'])} "
          f"candidates, {sum(len(s['edits']) for s in js['sound'])} edits; {sum(len(c['cands']) for c in data['soundEdits'])} set candidates "
          f"-> {sum(map(len, js['soundEdits']))} edits")
    print(f"possessive: {len(data['possessive'])} texts, {sum(len(s['cands']) for s in js['possessive'])} candidates, "
          f"{sum(len(s['edits']) for s in js['possessive'])} edits; {sum(len(c['cands']) for c in data['possEdits'])} set candidates "
          f"-> {sum(map(len, js['possEdits']))} edits")
    print(f"punct scorer: {len(data['punct'])} word lists ({sum(len(c['words']) for c in data['punct'])} words); run-ons with it "
          f"(flagMin 0.6): {len(data['runons'])} texts, {sum(r['text'] != c['text'] for r, c in zip(js['runons'], data['runons']))} changed, "
          f"{sum(bool(r['flags']) for r in js['runons'])} flagged")
    assert ok, "Rust differs from heads.js"
    print("heads parity: weights, logits and every decision identical, softmax outputs within the exp tolerance; ALL CHECKS PASSED")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
