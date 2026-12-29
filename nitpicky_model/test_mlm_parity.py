"""The native masked-LM check (desktop/engine/src/mlm.rs, `Mlm`, run by `Grammar::text_stage` before CAP1) must give what the Python ship
pipeline gives for the "+mlm" layer (nitpicky_eval/everyday_mlm.py ADOPTED = BF1 with the insert pass, read through bm1.gate's gates):
the candidates and the insert slots it proposes, the decisions (mp_blocks, the RWD1 gate, keep 0.98, inserts) and the final text.

References (dev sets only: dev, casual-real-dev, kinds-dev), all with CS2 off, MC8 not stacked:
  runs/mc2-mlm.json, runs/mc2-rw.json, runs/ship-mlm.json ...  the torch fp32 passes per (source, sentence-stage output) (ship.MLM_FROM)
  runs/ship.desk.<set>.mlm-only.json   apply_decisions on those caches: the MLM's decisions before CAP1
  runs/ship.desk.<set>.mlm.json        the "+mlm" layer: the decisions, then CAP1 (`ship build desk <sets> --mlm`)
The sentence stage is not under test here: the Rust side gets Python's (source, sentence-stage output) pairs (runs/mc2-std.EK1E0.<set>.json,
the pairs the ship reference is made from). With --e2e N the Rust `check` also runs on N seeded source texts, from the model on, and its
final text (the suggestions applied) is held to runs/ship.desk.<set>.mlm.json.

Arms (the folder's graphs): fp32 = data/onnx/mlm/model.onnx + data/onnx/bm1/detector.onnx with SE2's fp32 tagger for the keep reads;
fp16 = data/onnx/se2-heads/{mlm,detector}.f16.onnx with SE2's fp16 tagger. The files are hard links in a temporary folder (so the fp32 arm
never sees the fp16 graphs). The bar: on fp32 at least 99 in 100 texts' decisions match the cache, and at most 1 in 100 final texts differ
from the ship reference; fp16 is reported. Proposals: every word the Rust side read is compared with the cache's item for it (same
top candidate, scores within 0.05 on fp32), every insert with the cache's (same word, log-probability and delta within 0.05). On fp32 the
proposals also fail the run when the engine makes one the cache lacks, or when cache-only due words or due inserts are more than 1 in 100 (fp16: printed).

The browser's masked-LM check (extension/public/mlm.js, `NitpickyGrammar.mlmRun` / `textStage`, run in headless Chrome as
test_correct_parity runs the JS engines, WebAssembly) against the browser tier's reference: everyday_mlm.BROWSER (BF1 without the insert pass, "F16-noins"),
runs/ship.browser.<set>.mlm.json and .mlm-only.json (`ship build browser <sets> --mlm`; the same texts as runs/ship.browser.<set>.json). Same arms, same bars
(fp32 gated, fp16 reported: the folder the browser ships has the f16 graphs, whose passes the fp32 reference stands in for). The page also checks the tokenizer
(bpe.js `create()` + `encodeText`) against Hugging Face, and with --e2e N runs `textStage` (the wired stage: MLM, then CAP1) on the first N pairs.

The Rust arm on kinds-dev's "missing"-kind rows only, where the insert pass fires (the other sets' applied inserts are thin:
18 texts over 3 sets). Same bar (decisions and final texts, at most 1 in 100 differ on fp32), and the number of texts with an applied insert is printed
(and must not be 0).

Long messages, JS and Rust together (fp32 graphs; neither needs --rust or --node). Dev's texts are all under 140 pieces (the longest has
77, casual-real-dev 122, kinds-dev 132), so the paragraph path never runs on them; messages are built from them instead, `--n` messages of 30 texts: A = one
text a paragraph (line breaks between them), B = six texts a paragraph (a space between). Held: JS and Rust give identical texts on the same message (browser
pairs), and the same message again gives the same text (the memo). Reported, no gate: the share of messages whose text differs from Python's whole reads of the
texts in them (runs/ship.<tier>.<set>.mlm-only.json) for each app, and what the second check saves.

uv run --extra models python -m nitpicky_model.test_mlm_parity --rust|--node [--arm fp32|fp16] [--n N] [--e2e N] [--missing] [set ...]   (default sets: dev casual-real-dev)
uv run --extra models python -m nitpicky_model.test_mlm_parity --long [--n N]   (default 8 messages for Rust, the first 4 of them for JS)
"""
import functools
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval import everyday_mlm as m
from nitpicky_model import spell as sp
from . import rust_engine
from .test_correct_parity import DATA, SE2, link

SETS = ("dev", "casual-real-dev", "kinds-dev")
SHARED = ["config.json", "tokenizer.json", "verb-form-vocab.txt", "head-soundalike.json", "head-possessive.json", "head-punct.json", "spelling.json",
          "mlm.json", "mlm-tokenizer.json"]
ARMS = {  # arm -> {file in the folder: source}
    "fp32": {"model.onnx": SE2 / "model.onnx", "easy.onnx": SE2 / "easy.onnx", "mlm.onnx": DATA / "data/onnx/mlm/model.onnx",
             "detector.onnx": DATA / "data/onnx/bm1/detector.onnx"},
    "fp16": {"model.onnx": SE2 / "model.fp16.onnx", "easy.onnx": SE2 / "easy.fp16.onnx", "mlm.f16.onnx": SE2 / "mlm.f16.onnx",
             "detector.f16.onnx": SE2 / "detector.f16.onnx"},
}
NODE_SKIP = ("easy.onnx",)  # the browser page doesn't need the easy model for the text stage
TIER = "desk"
TOL = {"fp32": 0.05, "fp16": 0.5}
STRICT = ("fp32",)


def read(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


PAGE = """<!doctype html><meta charset="utf-8"><title>mlm parity</title>
<pre id="results"></pre>
<script>globalThis.chrome = { runtime: { getURL: (p) => new URL(p, location.href).href } };
globalThis.NITPICKY_TIER = "browser";
// every WebAssembly memory the page makes (onnxruntime-web's heap: capped at 4 GB, and never shrinks, so its size is its peak)
const wasmMemories = [];
WebAssembly.Memory = new Proxy(WebAssembly.Memory, { construct(target, args) { const m = new target(...args); wasmMemories.push(m); return m; } });
const wasmMb = () => wasmMemories.map((m) => Math.round(m.buffer.byteLength / 2 ** 20));</script>
%s
<script type="module">
const out = document.getElementById("results");
try {
  const q = new URLSearchParams(location.search), name = q.get("dir"), wire = Number(q.get("wire") || 0);
  const root = await navigator.storage.getDirectory();
  const models = await root.getDirectoryHandle("models", { create: true });
  await models.removeEntry("grammar", { recursive: true }).catch(() => {});
  const grammar = await models.getDirectoryHandle("grammar", { create: true });
  for (const file of await (await fetch(`models/${name}/files.json`)).json()) {
    const r = await fetch(`models/${name}/${file}`);
    if (!r.ok) throw new Error(file + " " + r.status);
    await r.body.pipeTo(await (await grammar.getFileHandle(file, { create: true })).createWritable());
  }
  const { pairs, texts } = await (await fetch(`models/${name}/pairs.json`)).json();
  const g = NitpickyGrammar, S = NitpickySpell;
  await g.load();
  // --memory: what the page holds with Standard loaded, with the MLM loaded, and after checking `mem` texts and one long text (~1500 words)
  let memory = null;
  if (Number(q.get("mem"))) {
    // (measureUserAgentSpecificMemory never answers in headless Chrome; the runner samples the Chrome processes from outside instead)
    memory = { wasm_after_standard_mb: wasmMb() };
    let t = performance.now();
    document.title = "mem loading the MLM";
    await g.mlmRun(pairs[0][0], pairs[0][1]);  // loads the MLM and the detector
    memory.mlm_load_s = (performance.now() - t) / 1000;
    memory.wasm_after_mlm_mb = wasmMb();
    for (const [k, [src, std]] of pairs.slice(0, Number(q.get("mem"))).entries()) { document.title = `mem text ${k}`; await g.correct(src, { text: src }); await g.textStage(src, std); }
    memory.wasm_after_texts_mb = wasmMb();
    memory.js_heap_after_texts_mb = Math.round((performance.memory?.usedJSHeapSize || 0) / 2 ** 20);
    // ~1500 words in paragraphs of 6 texts (blank-line separated), as a long message is: a cold check, one word edited in the first
    // paragraph (the others from the paragraph memo), the same text again, and the stage's work and skips (mlmRun)
    const long = pairs.slice(0, 80), paras = [];
    for (let i = 0; i < long.length; i += 6) paras.push(long.slice(i, i + 6));
    const joined = (k) => paras.map((p) => p.map((x) => x[k]).join(" ")).join("\\n\\n");
    const src = joined(0), std = joined(1);
    document.title = "mem long text";
    t = performance.now();
    await g.textStage(src, std);
    memory.long_words = std.split(/\\s+/).length;
    memory.long_paragraphs = paras.length;
    memory.long_s = (performance.now() - t) / 1000;
    memory.js_heap_after_cold_mb = Math.round((performance.memory?.usedJSHeapSize || 0) / 2 ** 20);
    const edited = std.replace(/^(.*?) /, "$1, "), esrc = src.replace(/^(.*?) /, "$1, ");
    t = performance.now();
    await g.textStage(esrc, edited);
    memory.long_edit_s = (performance.now() - t) / 1000;
    t = performance.now();
    await g.textStage(esrc, edited);
    memory.long_again_s = (performance.now() - t) / 1000;
    const stats = await g.mlmRun(esrc, edited);
    memory.long_work = stats.work;
    memory.long_skipped = stats.skipped;
    memory.wasm_after_long_mb = wasmMb();
    memory.js_heap_mb = Math.round((performance.memory?.usedJSHeapSize || 0) / 2 ** 20);
  }
  // the tokenizer: ids, trimmed character offsets, which pieces start with a space
  const bpe = NitpickyBPE.create();
  bpe.load(JSON.parse(await (await (await grammar.getFileHandle("mlm-tokenizer.json")).getFile()).text()));
  const tokens = texts.map((t) => bpe.encodeText(t));
  const results = [];
  const t0 = performance.now();
  for (const [k, [src, std]] of (memory ? [] : pairs).entries()) {
    document.title = `${name} ${k}/${pairs.length}`;  // progress, for a look over the debugging port
    const t1 = performance.now();
    try {
      const run = await g.mlmRun(src, std);
      const final = NitpickyTextStage.textStage(src, run.text, { known: S.known, chat: S.isChat });
      const r = { mlm: run.text, text: final, reads: run.reads, ins: run.ins, skipped: run.skipped, seconds: (performance.now() - t1) / 1000 };
      if (k < wire) r.wired = await g.textStage(src, std);
      results.push(r);
    } catch (e) { results.push({ error: String(e && e.stack || e) }); }
  }
  // the runner fails a page whose text says FAILED or CRASHED; inside JSON strings those letters can be escapes
  out.textContent = "RESULT " + JSON.stringify({ results, tokens, memory, seconds: (performance.now() - t0) / 1000 }).replace(/F(?=AILED)|C(?=RASHED)/g, (c) => "\\\\u00" + c.charCodeAt(0).toString(16));
} catch (e) { out.textContent = "CRASHED " + (e && e.stack || e); }
</script>
"""


def node_layout(tmp, arm, jobs):
    """The browser page's site: scripts, and per job (a set) the arm's folder (hard links; the page writes it into OPFS) with its pairs."""
    from . import test_correct_parity as parity
    site = tmp / f"site-{arm}-{len(list(tmp.glob('site-*')))}"  # --long calls this twice in one temporary folder (groups A and B)
    (site / "grammar").mkdir(parents=True)
    for f in parity.SCRIPTS + ["tokenizer-rules.json"]:
        link(parity.EXT / f, site / f)
    for f in (parity.EXT / "grammar").iterdir():
        link(f, site / "grammar" / f.name)
    files = {n: SE2 / n for n in SHARED} | {n: src for n, src in ARMS[arm].items() if n not in NODE_SKIP}
    for name, (todo, texts) in jobs.items():
        folder = site / "models" / f"{arm}.{name}"
        folder.mkdir(parents=True)
        for dst, src in files.items():
            link(src, folder / dst)
        (folder / "files.json").write_text(json.dumps(sorted(files)), encoding="utf-8")
        (folder / "pairs.json").write_text(json.dumps({"pairs": todo, "texts": texts}), encoding="utf-8")
    (site / "mlm.html").write_text(PAGE % "\n".join(f'<script src="{f}"></script>' for f in parity.SCRIPTS), encoding="utf-8")
    return site


def sampled(cmd):
    """subprocess.run(cmd), with the peak of the working set and private memory summed over the Chrome processes it started (psutil), sampled every 2 s."""
    import time

    import psutil
    box = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    peak = {"working_set_mb": 0, "private_mb": 0}

    def sample():
        ws = pv = 0
        for p in psutil.process_iter(["name", "cmdline"]):
            try:
                if p.info["name"] == "chrome.exe" and any("nitpicky-tests-" in a for a in p.info["cmdline"] or []):
                    m = p.memory_full_info()
                    ws += m.rss
                    pv += m.private if hasattr(m, "private") else m.uss
            except (psutil.Error, OSError):
                pass
        peak["working_set_mb"], peak["private_mb"] = max(peak["working_set_mb"], ws // 2**20), max(peak["private_mb"], pv // 2**20)

    import threading
    out = {}
    reader = threading.Thread(target=lambda: out.update(zip(("out", "err"), box.communicate())))
    reader.start()
    while reader.is_alive():
        sample()
        time.sleep(2)
    reader.join()
    print("Chrome processes' peak (Windows working set, private bytes):", peak)
    return subprocess.CompletedProcess(cmd, box.returncode, out.get("out", ""), out.get("err", ""))


def run_node(tmp, arm, jobs, wire, memory=0):
    """{set: [per pair: mlm, text, reads, ins, seconds, wired?]}, {set: tokens}."""
    from . import test_correct_parity as parity
    parity.TIER = TIER
    site = node_layout(tmp, arm, jobs)
    names = [f"{arm}.{n}" for n in jobs]
    cmd = ["node", "extension/tests/run-page-tests.mjs", "--folder", str(site), "--timeout", "7200", *[f"mlm.html?dir={n}&wire={wire}&mem={memory}" for n in names]]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8") if not memory else sampled(cmd)
    results = [json.loads(line.strip()[len("RESULT "):]) for line in proc.stdout.splitlines() if line.strip().startswith("RESULT ")]
    if proc.returncode or len(results) != len(names):
        raise SystemExit(f"the JS page failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    errors = [r["error"] for res in results for r in res["results"] if "error" in r]
    assert not errors, f"the JS threw on {len(errors)} pairs, first: {errors[0][:400]}"
    if memory:
        print(f"{arm} memory (page: JavaScript and WebAssembly, Chrome measureUserAgentSpecificMemory), {memory} texts and a long one:", results[0]["memory"])
    return {n: r["results"] for n, r in zip(jobs, results)}, {n: r["tokens"] for n, r in zip(jobs, results)}


def layout(tmp, arm):
    folder = tmp / arm
    folder.mkdir(parents=True)
    for name in SHARED:
        link(SE2 / name, folder / name)
    for name, src in ARMS[arm].items():
        link(src, folder / name)
    return folder


def key(src, out):
    return json.dumps([src, out])


INS_WORK = 1500  # desktop/engine/src/mlm.rs: the insert pass's gap rows may cost this many pieces, else the pass is left out (Python has no budget)


@functools.lru_cache(maxsize=None)
def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(m.MODEL)


def insert_pass_left_out(src, out):
    """True where Rust leaves the insert pass out (mlm.rs inserts_fit): the gap rows of everyday_mlm.propose (one per gap whose right word
    starts with a space piece, each cut by windowed) cost more than INS_WORK pieces. Python keeps those inserts in the cache."""
    tok = _tok()
    words, gaps = m.free_spans(src, out)
    enc = tok(out, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    span = {}
    for s, e in words:
        t = [i for i, (a, b) in enumerate(offs) if a < e and s < b and b > a]
        if t and offs[t[0]][0] == s and offs[t[-1]][1] == e:
            span[(s, e)] = (t[0], t[-1] + 1)

    def lead(a):
        return tok.convert_ids_to_tokens(ids[a]).startswith("Ġ")

    rows = [len(m.windowed(ids, span[r][0], span[r][0], [tok.mask_token_id])) for l, r in gaps if l in span and r in span and lead(span[r][0])]
    return sum(rows) > INS_WORK


def pre_pass(item):
    """Rust's pre_class: a word is looked at when it is no acronym (acronym knob: n letters or fewer, no vowel) and a candidate clears
    cand_min and max_d and is no dialect swap. The cache holds the candidates that beat the original, so this sees those only: a word
    whose beating candidates all fail is not held to the cache."""
    w, k = item["w"], m.BF1
    if len(w) <= k["acronym"] and not any(ch in "aeiouy" for ch in w):
        return False
    return any(f >= k["cand_min"] and d <= k["max_d"] and not m.dialect_swap(w, c) for c, _, d, _, f in item["cands"])


def read_due(item, p, keep):
    """Whether Rust reads a cached word: not a start-case word (starts off), pre_pass, and for a real word the detector's probability p
    at rw_gate or more and the main tagger's keep below the keep knob (keep: text_context's, read from the ONNX tagger as Rust reads it)."""
    if item["cls"] == "start" or sp.term(item["w"]) or not pre_pass(item):  # a term is never read (G4); older cached passes hold some
        return False
    if item["cls"] == "real":
        return p >= m.BF1["rw_gate"] and keep[(item["s"], item["e"])] < m.BF1["keep"]
    return True


ONNX_LABELS = {}  # sentence -> label_probs, from the ONNX tagger (kept apart from spell.LABEL_CACHE, which holds the torch reads)


@functools.lru_cache(maxsize=1)
def onnx_tagger():
    from .tagger import Tagger
    tagger = Tagger(str(SE2), sp.VERBS, onnx=SE2 / "model.onnx")
    tagger.cache = {}
    return tagger


def onnx_keep(sentence, start):
    """The keep probability Rust reads: spell.keep_prob run on SE2's fp32 ONNX graph (the fp32 arm's model.onnx), not on spell's default context
    model. That default is the G8 checkpoint, not SE2, so reading the keep from it put near-threshold words, 'this' among them,
    on the wrong side of keep 0.98: the cache-only due words came to 1 in 24 on a 100-text sample, a test artifact. SE2's torch and ONNX keeps
    agree to 1e-6, so this is also what the Python pipeline reads."""
    saved = sp.LABEL_CACHE, sp.context_model
    sp.LABEL_CACHE, sp.context_model = ONNX_LABELS, onnx_tagger
    try:
        return sp.keep_prob(sentence, start)
    finally:
        sp.LABEL_CACHE, sp.context_model = saved


def text_context(src, out, cached, probs):
    """(the insert pass is left out, the tagger's keep probability for each real word read_due may need, from onnx_keep)."""
    keep = {}
    for i in cached["real"]:
        if i["cls"] == "real" and probs.get(f"{i['s']},{i['e']}", 0.0) >= m.BF1["rw_gate"] and pre_pass(i):
            keep[(i["s"], i["e"])] = onnx_keep(out, i["s"])
    return insert_pass_left_out(src, out), keep


def compare_proposals(pairs, got, props, rw, tol, ctx, side="Rust"):
    """Both directions, per text. Engine -> cache: every word and insert the engine reads or makes is in the cache. Cache -> engine: a word
    the engine should read is read (read_due), and an insert is made unless its pass is left out (ctx). A text the engine left out whole
    for TEXT_WORK (skipped) is held to nothing on the cache side. ctx: one (left out, keep) per pair, from text_context.
    Returns (words read, words that differ or are missing, inserts, inserts that differ or are missing, detector probabilities compared,
    detector probabilities that differ, examples, gate counts for proposal_failures: the engine's proposals the cache lacks, and the due words
    and due inserts the engine does not make, with the due totals)."""
    n_words = n_bad = n_ins = n_ins_bad = n_rw = n_rw_bad = 0
    only = due = due_miss = due_ins = ins_miss = 0
    shown = []
    for (src, out), g, (drop, keep) in zip(pairs, got, ctx):
        cached = props[key(src, out)]
        items = {(i["s"], i["e"]): i for i in cached["real"]}
        probs = rw[key(src, out)]
        read_at = {(r["s"], r["e"]) for r in g["reads"]}
        whole = not g.get("skipped", 0)  # a unit Rust leaves out for TEXT_WORK has no reads; the text is not held to the cache
        for k, want in items.items():  # cache -> side: a word the engine should have read
            if whole and read_due(want, probs.get(f"{k[0]},{k[1]}") or 0.0, keep):
                due += 1
                if k not in read_at:
                    n_bad += 1
                    due_miss += 1
                    if len(shown) < 12:
                        shown.append(f"  word {want['w']!r} at {k} in {out[:100]!r}: in the cache, not read by {side}")
        for r in g["reads"]:  # side -> cache
            n_words += 1
            want = items.get((r["s"], r["e"]))
            only += want is None
            top, want_top = r["cands"][:1], (want["cands"][:1] if want else [])
            bad = (want is None or want["w"] != r["w"] or abs(want["orig"] - r["orig"]) > tol
                   or (top[0][0] if top else None) != (want_top[0][0] if want_top else None)
                   or (top and want_top and abs(top[0][1] - want_top[0][1]) > tol))
            n_bad += bool(bad)
            if bad and len(shown) < 12:
                shown.append(f"  word {r['w']!r} at {r['s']} in {out[:100]!r}\n     Python {want and (want['orig'], want['cands'][:2])}\n     {side:<6} {(r['orig'], r['cands'][:2])}")
            p = probs.get(f"{r['s']},{r['e']}")  # the cache keeps a probability only for the words that had a candidate beating them
            if r["cls"] == "real" and p is not None:
                n_rw += 1
                n_rw_bad += abs(p - r["rw"]) > (0.01 if tol < 0.1 else 0.05)
        ins = {i["pos"]: i for i in cached["ins"]}
        ins_at = {i["pos"] for i in g["ins"]}
        for pos, want in ins.items():  # cache -> side, for inserts: made unless the pass is left out (the browser has no insert pass: nothing is due)
            if whole and not drop and side != "JS":
                due_ins += 1
                if pos not in ins_at:
                    n_ins_bad += 1
                    ins_miss += 1
                    if len(shown) < 12:
                        shown.append(f"  insert {want['w']!r} at {pos} in {out[:100]!r}: in the cache, not made by {side}")
        for i in g["ins"]:  # side -> cache (an insert made where the pass is left out counts too)
            n_ins += 1
            want = ins.get(i["pos"])
            only += want is None
            bad = drop or want is None or want["w"] != i["w"] or abs(want["lp"] - i["lp"]) > tol or abs(want["delta"] - i["delta"]) > 5 * tol
            n_ins_bad += bool(bad)
            if bad and len(shown) < 12:
                shown.append(f"  insert {i['w']!r} at {i['pos']} in {out[:100]!r}\n     Python {want}\n     {side:<6} {i}")
    return n_words, n_bad, n_ins, n_ins_bad, n_rw, n_rw_bad, shown, {"only": only, "due": due, "due_miss": due_miss, "due_ins": due_ins, "ins_miss": ins_miss}


def proposal_failures(stats, arm, name):
    """The fp32 gate on compare_proposals' counts (fp16 is only printed): the engine makes no word or insert proposal the cache lacks, and the
    cache-only due words and due inserts are each at most 1 in 100 of the due ones."""
    if arm not in STRICT:
        return []
    out = []
    if stats["only"]:
        out.append(f"{arm} {name}: Rust makes {stats['only']} word or insert proposals the cache lacks (the bar is 0)")
    if 100 * stats["due_miss"] > stats["due"]:
        out.append(f"{arm} {name}: {stats['due_miss']} of {stats['due']} due words are not read by Rust (the bar is 1 in 100)")
    if 100 * stats["ins_miss"] > stats["due_ins"]:
        out.append(f"{arm} {name}: {stats['ins_miss']} of {stats['due_ins']} due inserts are not made by Rust (the bar is 1 in 100)")
    return out


EDGES = ["Café 😀 naïve its fine.\r\nNext line, their going home.", "a  b\t\tc \n\n d", "  leading and trailing  ", "don't DON'T it's we're 'quoted' ‘curly’ don’t",
         "x\u00a0y\u2003z \u200b end", "www.site.com/path?x=1&y=2 me@site.com #tag @handle `code` $5.00 100% 3.14", "ÉÉÉ éé ñ 漢字 😀😀 👍🏽", "", " ", "\n",
         "I'm 5'10\" tall, aren't I?!", "word" * 300, "a " * 400]


def tokens(tmp, texts, node=None):
    """Rust's Bpe::encode_text (data/onnx/se2-heads/mlm-tokenizer.json) against Hugging Face's distilroberta-base and the detector's tokenizer:
    ids, trimmed character offsets and which pieces start with a space. (A literal "<mask>" in a text would be HF's special token; not tested.)
    node: the JS page's answers for EDGES + texts (bpe.js encodeText), instead of the Rust CLI's."""
    from transformers import AutoTokenizer
    texts = EDGES + texts
    if node is None:
        (tmp / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
        rust_engine.run("mlm-tokens", str(SE2 / "mlm-tokenizer.json"), str(tmp / "texts.json"), str(tmp / "tokens.json"))
        got = json.loads((tmp / "tokens.json").read_text(encoding="utf-8"))
    else:
        got = node
    assert len(got) == len(texts), (len(got), len(texts))
    bad = []
    for name in ("distilroberta-base", str(DATA / "data/realword/head")):
        tok = AutoTokenizer.from_pretrained(name)
        for text, g in zip(texts, got):
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            lead = [t.startswith("Ġ") for t in tok.convert_ids_to_tokens(enc["input_ids"])]
            want = {"ids": enc["input_ids"], "offsets": [list(o) for o in enc["offset_mapping"]], "lead": lead}
            if g != want:
                bad.append(f"{name}: {text[:80]!r}\n     HF   {str(want)[:300]}\n     {'JS' if node else 'Rust'} {str(g)[:300]}")
    print(f"tokenizer: {len(texts)} texts against 2 Hugging Face tokenizers: {len(bad)} differ")
    print("\n".join(bad[:5]))
    return [f"tokenizer: {len(bad)} differ"] if bad else []


def main():
    global TIER
    args = sys.argv[1:]
    node = "--node" in args
    if "--long" in args:
        return long_arm(int(args[args.index("--n") + 1]) if "--n" in args else 8)
    assert node or "--rust" in args, "name an engine: --rust or --node"
    TIER = "browser" if node else "desk"
    side = "JS" if node else "Rust"
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default  # noqa: E731
    missing = "--missing" in args
    assert not (missing and node), "--missing is for --rust (the browser has no insert pass)"
    arms, n, e2e, memory, check = opt("--arm", None), int(opt("--n", 0)), int(opt("--e2e", 0)), int(opt("--memory", 0)), int(opt("--check", 0))
    arms = [arms] if arms else list(ARMS)
    skip = {opt(f, None) for f in ("--arm", "--n", "--e2e", "--memory", "--check")}
    sets = ["kinds-dev"] if missing else [a for a in args if not a.startswith("--") and a not in skip] or ["dev", "casual-real-dev"]
    assert set(sets) <= set(SETS), sets
    from nitpicky_eval import ship
    props, rw = ship.pass_caches()
    failures = []
    refs = {}  # set -> (pairs, only, final, picked rows)
    for name in sets:
        if node:  # the browser tier's pairs are made by running the sentence stage; here: the writer's texts and the stored sentence outputs
            pairs = list(zip(read(f"runs/everyday-tags.{name}.se2.json")["texts"], read(f"runs/ship.browser.{name}.sentence.json")))
        else:
            pairs = [tuple(x) for x in ship.sentence_pairs(TIER, name, None)]
        only, final = read(f"runs/ship.{TIER}.{name}.mlm-only.json"), read(f"runs/ship.{TIER}.{name}.mlm.json")
        assert len(pairs) == len(only) == len(final), name
        pick = sorted(random.Random(7).sample(range(len(pairs)), n)) if n else list(range(len(pairs)))
        if missing:  # kinds-dev's rows of the "missing" kind (everyday_kinds.rows_of: the rows in the pairs' order)
            from nitpicky_eval import everyday_kinds as ek
            kinds = [r["kind"] for r in ek.rows_of(name)]
            assert len(kinds) == len(pairs), (len(kinds), len(pairs))
            pick = [k for k in pick if kinds[k] == "missing"]
        refs[name] = (pairs, only, final, pick)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sample = [o for name in sets for _, o in refs[name][0]][::7]
        if node and check:
            for name in sets:
                failures += node_check(tmp, name, check, refs[name][2])
        if memory:  # the page's memory with Standard and the MLM loaded, and the time of a long text (node only)
            assert node, "--memory is for --node"
            name = sets[0]
            for arm in arms:
                run_node(tmp, arm, {name: (refs[name][0][:max(memory, 80)], [])}, 0, memory)
            return
        if not node:
            failures += tokens(tmp, sample)
        for arm in arms:
            if node:
                got_of, tok_of = run_node(tmp, arm, {name: ([refs[name][0][k] for k in refs[name][3]], EDGES + sample) for name in sets}, e2e)
                if arm == arms[0]:
                    failures += tokens(tmp, sample, tok_of[sets[0]])
            else:
                folder = layout(tmp, arm)
            for name in sets:
                pairs, only, final, pick = refs[name]
                todo = [pairs[k] for k in pick]
                if node:
                    got = got_of[name]
                else:
                    (tmp / "pairs.json").write_text(json.dumps(todo), encoding="utf-8")
                    out = tmp / f"{arm}.{name}.json"
                    rust_engine.run("mlm", str(folder), str(tmp / "pairs.json"), str(out))
                    got = json.loads(out.read_text(encoding="utf-8"))
                assert len(got) == len(todo)
                decisions = [k for k, g in zip(pick, got) if g["mlm"] != only[k]]
                finals = [k for k, g in zip(pick, got) if g["text"] != final[k]]
                seconds = sum(g["seconds"] for g in got) / len(got)
                print(f"{arm} {name}: decisions differ {len(decisions)} of {len(pick)}; final texts differ {len(finals)} of {len(pick)}; "
                      f"{sum(g['mlm'] != p[1] for g, p in zip(got, todo))} changed by the MLM in {side}, {sum(only[k] != pairs[k][1] for k in pick)} in Python; "
                      f"{seconds:.2f} s a text")
                for k in (decisions or finals)[:15]:
                    g = got[pick.index(k)]
                    print(f"  [{k}] {pairs[k][1][:200]!r}\n     Python {only[k][:200]!r}\n     {side:<6} {g['mlm'][:200]!r}")
                ctx = [text_context(src, out, props[key(src, out)], rw[key(src, out)]) for src, out in todo]
                words, bad, ins, ins_bad, n_rw, n_rw_bad, shown, stats = compare_proposals(todo, got, props, rw, TOL[arm], ctx, side)
                print(f"{arm} {name}: population: {sum(d for d, _ in ctx)} of {len(todo)} texts have the insert pass left out (INS_WORK), "
                      f"{sum(bool(g.get('skipped')) for g in got)} left out whole (TEXT_WORK): not held to the cache")
                print(f"{arm} {name}: proposals: {bad} of {words} words differ or are missing (top candidate or score; both ways), {ins_bad} of {ins} inserts differ or are missing, "
                      f"{n_rw_bad} of {n_rw} detector probabilities differ")
                print("\n".join(shown))
                print(f"{arm} {name}: gate counts: engine proposals the cache lacks {stats['only']}; cache-only due words {stats['due_miss']} of "
                      f"{stats['due']}; cache-only due inserts {stats['ins_miss']} of {stats['due_ins']}")
                failures += proposal_failures(stats, arm, name)
                if missing:
                    over = lambda i: i["lp"] >= math.log(m.BF1["p_ins"]) and i["delta"] >= m.BF1["d_ins"]  # noqa: E731
                    py_n = sum(any(over(i) for i in props[key(*pairs[k])]["ins"]) for k in pick)
                    rs_n = sum(any(over(i) for i in g["ins"]) for g in got)
                    changed = sum(len(g["mlm"].split()) > len(p[1].split()) for g, p in zip(got, todo))
                    print(f"{arm} {name}: the 'missing' rows: {len(pick)}; texts with an insert over the thresholds: Python {py_n}, Rust {rs_n}; "
                          f"{changed} grew by a word in Rust")
                    if arm in STRICT and rs_n == 0:
                        failures.append(f"{arm} {name}: no applied inserts: the arm exercises nothing")
                if node and e2e:  # the wired stage (MLM then CAP1, textStage) on the first e2e pairs
                    wired = [k for k, g in zip(pick, got) if "wired" in g and g["wired"] != final[k]]
                    print(f"{arm} {name}: wired textStage on {sum('wired' in g for g in got)} pairs: {len(wired)} differ from the reference")
                    for k in wired[:10]:
                        print(f"  [{k}] {pairs[k][1][:200]!r}\n     Python {final[k][:200]!r}\n     JS     {got[pick.index(k)]['wired'][:200]!r}")
                    failures += [f"{arm} {name}: the wired stage differs on {len(wired)} pairs"] if arm in STRICT and wired else []
                if arm in STRICT:
                    if len(decisions) > 0.01 * len(pick):
                        failures.append(f"{arm} {name}: decisions differ on {len(decisions)} of {len(pick)} texts (the bar is 1 in 100)")
                    if len(finals) > 0.01 * len(pick):
                        failures.append(f"{arm} {name}: {len(finals)} of {len(pick)} final texts differ from the ship reference (the bar is 1 in 100)")
                if e2e and not node:
                    failures += end_to_end(tmp, folder, arm, name, final, e2e)
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")



def long_messages(pairs, only, per, n, size=30):
    """n messages of `size` consecutive texts (from the start of the set): (writer's text, sentence stage's text, Python's reference), with `per`
    texts a paragraph: a space between the texts of a paragraph, a line break between paragraphs."""
    out = []
    for m0 in range(n):
        ks = list(range(m0 * size, (m0 + 1) * size))
        groups = [ks[i:i + per] for i in range(0, len(ks), per)]
        join = lambda items: "\n".join(" ".join(items(k) for k in g) for g in groups)  # noqa: E731
        out.append((join(lambda k: pairs[k][0]), join(lambda k: pairs[k][1]), join(lambda k: only[k])))
    return out


def long_arm(n):
    """See the module docstring (--long)."""
    from nitpicky_eval import ship
    name, arm = "dev", "fp32"
    failures = []
    ref = {}
    for tier in ("desk", "browser"):
        pairs = (list(zip(read(f"runs/everyday-tags.{name}.se2.json")["texts"], read(f"runs/ship.browser.{name}.sentence.json"))) if tier == "browser"
                 else [tuple(x) for x in ship.sentence_pairs("desk", name, None)])
        ref[tier] = (pairs, read(f"runs/ship.{tier}.{name}.mlm-only.json"))
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        folder = layout(tmp, arm)
        for per, label in ((1, "A one text a paragraph"), (6, "B six texts a paragraph")):
            rust, jsx = {}, {}
            for tier in ("desk", "browser"):
                pairs, only = ref[tier]
                msgs = long_messages(pairs, only, per, n)
                # each message twice in a row: the second is the check at the next pause, from the memo
                (tmp / "long.json").write_text(json.dumps([[a, b] for a, b, _ in msgs for _ in (0, 1)]), encoding="utf-8")
                rust_engine.run("mlm", str(folder), str(tmp / "long.json"), str(tmp / "long.out.json"))
                got = json.loads((tmp / "long.out.json").read_text(encoding="utf-8"))
                rust[tier] = [got[2 * i] for i in range(len(msgs))]
                again = [got[2 * i + 1] for i in range(len(msgs))]
                assert [g["mlm"] for g in again] == [g["mlm"] for g in rust[tier]], "Rust: the second check gave another text"
                skipped = sum(bool(g.get("skipped")) for g in rust[tier])
                differ = sum(g["mlm"] != r for g, (_, _, r) in zip(rust[tier], msgs))
                print(f"long {label}, {tier} pairs, Rust fp32: {differ} of {len(msgs)} messages differ from Python's per-text whole reads "
                      f"({skipped} had paragraphs left unread for the budget); second check {sum(g['seconds'] for g in again) / sum(g['seconds'] for g in rust[tier]):.2f} of the first's time")
                if tier == "browser":  # the same messages through the browser's JS
                    k = min(4, len(msgs))
                    got_js, _ = run_node(tmp, arm, {name: ([[a, b] for a, b, _ in msgs[:k] for _ in (0, 1)], [])}, 0)
                    jsx = got_js[name]
                    assert [g["mlm"] for g in jsx[1::2]] == [g["mlm"] for g in jsx[0::2]], "JS: the second check gave another text"
                    jsx = jsx[0::2]
                    differ_js = sum(g["mlm"] != r for g, (_, _, r) in zip(jsx, msgs[:k]))
                    print(f"long {label}, browser pairs, JS fp32: {differ_js} of {k} messages differ from Python's per-text whole reads")
                    ident = [i for i in range(k) if jsx[i]["mlm"] != rust[tier][i]["mlm"]]
                    print(f"long {label}: JS and Rust texts differ on {len(ident)} of {k} messages (the bar is 0)")
                    for i in ident[:3]:
                        a, b = jsx[i]["mlm"], rust[tier][i]["mlm"]
                        at = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                        print(f"  message {i} first differs at {at}: JS {a[max(0, at - 60):at + 60]!r}\n     Rust {b[max(0, at - 60):at + 60]!r}")
                    failures += [f"long {label}: JS and Rust differ on {len(ident)} of {k} messages"] if ident else []
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")


def node_check(tmp, name, n, final):
    """check() in the browser page (llm-engine.js with the text stage relayed to NitpickyGrammar.textStage, as test_check_parity's page does) on n seeded
    writer texts of a set, fp16 folder with the MLM files: the suggestions applied against runs/ship.browser.<set>.mlm.json (the whole path: sentence
    stage, MLM, CAP1, the stage layered on the sentence suggestions). JS only: Rust's MLM is the desktop's (inserts on)."""
    from . import test_check_parity as tc
    from . import test_correct_parity as parity
    parity.TIER = "browser"
    texts = read(f"runs/everyday-tags.{name}.se2.json")["texts"]
    pick = sorted(random.Random(11).sample(range(len(texts)), min(n, len(texts))))
    site = tmp / f"site-check-{name}"
    (site / "grammar").mkdir(parents=True)
    for f in parity.SCRIPTS + ["tokenizer-rules.json"]:
        link(parity.EXT / f, site / f)
    for f in (parity.EXT / "grammar").iterdir():
        link(f, site / "grammar" / f.name)
    files = {n_: SE2 / n_ for n_ in parity.COMMON + ["head-punct.json", "mlm.json", "mlm-tokenizer.json", "mlm.f16.onnx", "detector.f16.onnx"]}
    files |= {"model.onnx": SE2 / "model.fp16.onnx", "easy.onnx": SE2 / "easy.fp16.onnx"}
    folder = site / "models" / name
    folder.mkdir(parents=True)
    for dst, src in files.items():
        link(src, folder / dst)
    (folder / "files.json").write_text(json.dumps(sorted(files)), encoding="utf-8")
    (folder / "steps.json").write_text(json.dumps([{"op": "check", "text": texts[k], "breaks": []} for k in pick]), encoding="utf-8")
    (site / "check.html").write_text(tc.PAGE % "\n".join(f'<script src="{f}"></script>' for f in parity.SCRIPTS), encoding="utf-8")
    got = parity.run_js(site, [name], page="check.html")[name]
    assert not got["failures"], got["failures"][:2]
    off = [k for k, r in zip(pick, got["results"]) if tc.final_text(texts[k], r["suggestions"]) != final[k]]
    print(f"fp16 {name}: check() in Chrome on {len(pick)} texts, the suggestions applied against the +mlm layer: differ {len(off)} of {len(pick)}; "
          f"{got['seconds'] / len(pick):.2f} s a text")
    for k in off[:10]:
        r = got["results"][pick.index(k)]
        print(f"  [{k}] {texts[k][:200]!r}\n     Python {final[k][:200]!r}\n     JS     {tc.final_text(texts[k], r['suggestions'])[:200]!r}")
    return [f"fp16 {name}: check() differs on {len(off)} of {len(pick)} texts"] if len(off) > 0.01 * len(pick) else []


def end_to_end(tmp, folder, arm, name, final, n):
    """check() on n seeded writer texts, from the sentence model on: the suggestions applied against the ship "+mlm" layer."""
    from nitpicky_model.edits import apply_edits
    texts = read(f"runs/everyday-tags.{name}.se2.json")["texts"]
    pick = sorted(random.Random(11).sample(range(len(texts)), min(n, len(texts))))
    (tmp / "steps.json").write_text(json.dumps([{"op": "check", "text": texts[k], "breaks": []} for k in pick]), encoding="utf-8")
    out = tmp / f"{arm}.{name}.check.json"
    rust_engine.run("check", str(folder), str(tmp / "steps.json"), str(out), "desk")
    got = json.loads(out.read_text(encoding="utf-8"))
    off = [k for k, r in zip(pick, got) if apply_edits(texts[k], sorted(r["suggestions"], key=lambda e: e["start"])) != final[k]]
    print(f"{arm} {name}: end to end (check on {len(pick)} texts, against the +mlm layer): differ {len(off)} of {len(pick)}")
    for k in off[:10]:
        r = got[pick.index(k)]
        print(f"  [{k}] {texts[k][:200]!r}\n     Python {final[k][:200]!r}\n     Rust   {apply_edits(texts[k], sorted(r['suggestions'], key=lambda e: e['start']))[:200]!r}")
    return [f"{arm} {name}: end to end differs on {len(off)} of {len(pick)} texts"] if arm in STRICT and len(off) > 0.01 * len(pick) else []


def selftest():
    """compare_proposals, insert_pass_left_out, read_due. Cache -> Rust: a word is due only where read_due says Rust reads it (a candidate
    clears the pre-filters; a real word has the detector gate and is not kept by the tagger; a start-case word is off); an insert is due
    unless its pass is left out; a text Rust left out whole for TEXT_WORK is held to nothing. Rust -> cache: a word or insert the cache
    lacks counts, and an insert made where the pass is predicted left out counts."""
    src, out = "src text", "out text"

    def cand(c, f=500):  # [word, MLM margin, edit distance, channel, count], as propose writes it
        return [c, -0.5, 1, -1.0, f]

    def word(s, e, w, cls, cands, orig=-2.0):
        return {"s": s, "e": e, "w": w, "orig": orig, "cands": cands, "cls": cls}

    real = [word(0, 3, "abc", "real", [cand("x")], -1.0),  # read: the detector gate passes, not kept
            word(4, 6, "de", "real", [cand("y")]),  # due: never read by the engine in these cases
            word(7, 9, "ff", "real", []),  # no candidate beats it: not due
            word(10, 12, "gh", "real", [cand("z")]),  # the detector says no slip: not due
            word(14, 17, "Hey", "start", [cand("q")]),  # start-case words are off: not due
            word(30, 34, "lamp", "real", [cand("w")]),  # the tagger keeps it (0.99): not due
            word(21, 24, "tsc", "unknown", [cand("v")]),  # an acronym (no vowel, 3 letters): not due
            word(25, 29, "bork", "unknown", [cand("u")])]  # an unknown word with a candidate: due
    cached = {"real": real, "ins": [{"pos": 2, "w": "z", "lp": -1.0, "delta": 0.5}]}
    props = {key(src, out): cached}
    rw = {key(src, out): {"0,3": 0.5, "4,6": 0.5, "10,12": 0.01, "30,34": 0.5}}
    keep = {(0, 3): 0.1, (4, 6): 0.1, (30, 34): 0.99}
    read_ = {"s": 0, "e": 3, "w": "abc", "orig": -1.0, "cands": [["x", -0.5]], "cls": "real", "rw": 0.5}
    z = {"pos": 2, "w": "z", "lp": -1.0, "delta": 0.5}

    def one(reads, ins, skipped=0, drop=False):
        return compare_proposals([(src, out)], [{"reads": reads, "ins": ins, "skipped": skipped}], props, rw, TOL["fp32"], [(drop, keep)])

    words, bad, ins, ins_bad, *_ = one([read_], [])
    assert bad == 2, f"'de' (keep 0.1) and 'bork' (unknown, a candidate) are due: {bad}"
    assert ins == 0 and ins_bad == 1, f"the cached insert 'z' is due and the pass makes none: {ins_bad}"
    assert one([read_], [], drop=True)[3] == 0, "a left-out pass: the cached insert is not due"
    assert one([read_], [z], drop=True)[3] == 1, "a left-out pass that makes an insert: counted"
    assert one([read_], [{"pos": 9, "w": "q", "lp": -1.0, "delta": 0.1}])[3] == 2, "'q' is not in the cache and 'z' is due: both count"
    extra = {"s": 40, "e": 41, "w": "q", "orig": -1.0, "cands": [], "cls": "real", "rw": 0.0}
    assert one([read_, extra], [])[1] == 3, "'de' and 'bork' are missing, and 'q' is not in the cache"
    assert one([read_], [], skipped=1)[1] == 0, "a text left out whole is not held to the cache"
    long = " ".join(["word"] * 400)
    assert insert_pass_left_out(long, long), "400 words: the gap rows cost more than INS_WORK"
    assert not insert_pass_left_out("Hey how are you doing?", "Hey how are you doing?"), "a short text keeps its pass"
    # the fp32 gate on the counts: Rust makes no proposal the cache lacks; cache-only due words and inserts are at most 1 in 100 of the due ones
    def gate(words, reads, ins, made, arm="fp32"):
        """proposal_failures for one text: cached real words (s, e) that are due (detector 0.5, tagger keep 0.1), the ones Rust reads, the cached
        insert positions, and the positions Rust makes."""
        real = [{"s": s, "e": e, "w": f"word{s}", "orig": -2.0, "cands": [cand("x")], "cls": "real"} for s, e in words]
        cached = {"real": real, "ins": [{"pos": p, "w": "z", "lp": -1.0, "delta": 0.5} for p in ins]}
        rd = [{"s": s, "e": e, "w": f"word{s}", "orig": -2.0, "cands": [["x", -0.5]], "cls": "real", "rw": 0.5} for s, e in reads]
        mk = [{"pos": p, "w": "z", "lp": -1.0, "delta": 0.5} for p in made]
        stats = compare_proposals([(src, out)], [{"reads": rd, "ins": mk, "skipped": 0}], {key(src, out): cached}, {key(src, out): {f"{s},{e}": 0.5 for s, e in words}},
                                  TOL["fp32"], [(False, {(s, e): 0.1 for s, e in words})])[7]
        return proposal_failures(stats, arm, "dev")
    assert gate([(0, 3)], [(0, 3)], [], []) == [], "every proposal agrees: no failure"
    assert len(gate([(0, 3)], [(0, 3), (5, 8)], [], [])) == 1, "a word Rust reads that the cache lacks fails (Rust-only)"
    assert len(gate([(0, 3)], [(0, 3)], [2], [2, 9])) == 1, "an insert Rust makes that the cache lacks fails (Rust-only)"
    two = [(10 * i, 10 * i + 3) for i in range(200)]
    assert gate(two, two[:198], [], []) == [], "2 cache-only due words of 200 is exactly 1 in 100: passes"
    assert len(gate(two, two[:197], [], [])) == 1, "3 cache-only due words of 200 fails"
    ins200 = list(range(200))
    assert gate([], [], ins200, ins200[:198]) == [], "2 cache-only inserts of 200 due is exactly 1 in 100: passes"
    assert len(gate([], [], ins200, ins200[:197])) == 1, "3 cache-only inserts of 200 due fails"
    assert gate([], [], ins200, ins200[:197], arm="fp16") == [], "fp16 is printed, not gated"
    # The browser (side JS) has no insert pass, so no insert is due from it
    js = compare_proposals([(src, out)], [{"reads": [], "ins": [], "skipped": 0}], {key(src, out): {"real": [], "ins": [{"pos": 1, "w": "z", "lp": -1.0, "delta": 0.5}]}},
                           {key(src, out): {}}, TOL["fp32"], [(False, {})], "JS")[7]
    assert js["due_ins"] == 0 and js["ins_miss"] == 0, js
    # the keep that decides "due" comes from onnx_keep (SE2's ONNX graph, as Rust reads it), once per qualifying real word
    real_keep, asked = onnx_keep, []
    globals()["onnx_keep"] = lambda text, start: asked.append((text, start)) or 0.3
    try:
        ctx_keep = text_context(src, out, {"real": [word(0, 3, "abc", "real", [cand("x")]), word(7, 9, "ff", "real", [])]}, {"0,3": 0.5, "7,9": 0.5})[1]
    finally:
        globals()["onnx_keep"] = real_keep
    assert ctx_keep == {(0, 3): 0.3} and asked == [(out, 0)], (ctx_keep, asked)
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
