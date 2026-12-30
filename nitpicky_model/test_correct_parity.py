"""The native grammar pipeline (desktop/engine/src/grammar.rs, `Grammar::correct`) must give the replies extension/public/grammar-engine.js
gives (`NitpickyGrammar.correct`: the tagger, the sound-alike and possessive heads, the easy model, spelling, contractions, tidy, the
run-on fixer and its flags).

The JS reference runs unmodified in headless Chrome (extension/tests/run-page-tests.mjs), its scripts in offscreen.html's order: the page
writes the model folder into its OPFS (models/grammar), where grammar-engine.js reads it. Rust runs the test CLI's `correct`.
Four model folders, laid out as the extension's models/grammar (hardlinks in a temporary folder): the fp32 exports (model.onnx with its
hidden output, easy.onnx) and the int8 ones, each whole and without head-punct.json and easy.onnx (those layers off). Two more, the
whole fp32 and int8 folders with the thorough model (G22, data/onnx/large-g22) in large/ (models/grammar-large on the page), run every
case with thorough on, plus a few with dialect or quotes (its voice guard: such verb-form changes come back in `optional`).

Cases: 300 cweb-tune sentences (seed 8) and 100 casual ones, every third with a document context (its unknown words as repeated); eval_sets/easy_mistakes.jsonl's wrong and right sentences and a few edge cases (emoji, CRLF, tokenized text, missing spaces,
contractions, quotes, a long run-on, document contexts on a typo); then "" and "   ".

A seventh folder, fp32-everyday (the fp32 files), runs 300 sentences of everyday dev (200 with
a word missing from the dictionary), each with its item's document words and capitals, and holds the JS and Rust replies to the
Python tier as nitpicky_eval.everyday_flags scores it (easy_merge.merge with the adopted layer, PyTorch fp32 models, the main
tagger's own label probabilities): content and run-on flags, exact.

The bar: on the fp32 folders (fp32-thorough too) at most 1 in 100 replies may differ (float noise between WebAssembly and native kernels,
every difference to be explained); the int8 folders are run and reported only (WASM int8 kernels differ from native on ~6% of
sentences). "" and "   " must come back unchanged from Rust without a model call (grammar.rs's test checks the no-call part);
grammar-engine.js is only told about whitespace-only sentences here, never held to them: its tidy() turns "   " into "".

Fp32-se2 and fp16-se2 (data/onnx/se2-heads: SE2 as the main tagger, HD1's heads; fp16 = model.fp16.onnx and
easy.fp16.onnx served as model.onnx and easy.onnx, as the extension's setup does). They run every generic case above (JS against Rust),
plus SE2_TEXTS dev and casual-real-dev texts sentence by sentence, joined as the extension's check joins them (fixes plus the run-on
flags that overlap no fix). Against runs/ship.<tier>.<set>.sentence.json, the real ship sentence stage (--tier desk: SP1 + BF1,
the default; --tier browser: SP_BROWSER + BF1), with se2-heads' spelling.json (sp, sp_browser, bf) and each case's whole message as `text`
(the message-level foreign_text check). fp32-se2-sp0 and fp16-se2-sp0 are the same folder with the SP0-era
spelling.json (no sp / bf keys), against runs/ship.desk.<set>.sp0.sentence.json (`ship build desk <sets> --sentence-only --sp0`).
fp32-se2 and fp32-se2-sp0 are held to the bar below for JS-against-Rust and for each engine against Python; the fp16 ones are reported.
The named rows, "were you able to discuss ..." (agree_case: stays "were", not "where") and "... motives denigy the ..." (keep_rerank:
"deny", not "density"), are always among the sampled texts and must come out as the Python ship reference has them.

Thorough (fp32-thorough / int8-thorough here) matches the Python tier consolidate.setup("thorough"): the large model only makes the main
edits, while the heads' vectors, the spelling layer's label probabilities and BF1's keep reads come from the main model (it reads each sentence too), in grammar-engine.js
and grammar.rs alike. The final-text check against Python (runs/ship.thorough.<set>.json, text stage included) is test_thorough_parity.py; the 12B's is test_voice12b_parity.py.

uv run --extra models python -m nitpicky_model.test_correct_parity [--tier desk|browser] [folder ...]   (default: the six older ones)
NITPICKY_DATA_ROOT=<a checkout with data/ and runs/>: read the models and samples there (both are git-ignored, so a git worktree has none).
"""
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines

from . import rust_engine
from .test_everyday import FIX, KEEP

EXT = Path("extension/public").resolve()
DATA = Path(os.environ.get("NITPICKY_DATA_ROOT", ".")).resolve()
MODELS = DATA / "data/onnx/browser2-heads"
SE2 = DATA / "data/onnx/se2-heads"
SE2_TEXTS = {"dev": 300, "casual-real-dev": 200}  # texts per set that fp32-se2 / fp16-se2 compare with the Python reference
FIXTURE = Path(__file__).with_name("parity_rows.json")  # Rows always compared, [{set, row, sha, why}]; see build_fixture()
LARGE = DATA / "data/onnx/large-g22"
CWEB = DATA / "runs/llm-probe-gemma4-12b.cweb-tune.input.txt"
CASUAL = DATA / "runs/llm-probe-gemma4-12b.casual.input.txt"
EASY = Path("eval_sets/easy_mistakes.jsonl")
EDGES = ["Café 😀 naïve its fine.\r\nNext line, their going home.", "We met at the station , then we left .", "I finished the draft.Can you check it,please?",
         "So,they sold cats,dogs,birds and fish.",
         "It was a five days trip.",
         "i dont think thats a good idea tbh",
         "He said “its fine” and left.", 'She said "your late" twice. he laughed.', "dont worry, im sure youre right and thats that.",
         "IM fine but @im and x/im are handles.", "I could of done it and I seen it yesterday.", "Its a long way.. but ok",
         "its a long way to go and their going to be late so we should leave now because the traffic gets really bad after five and nobody "
         "wants to sit in it for hours on end every single day of the week",
         "e.g. this is fine. so is that", "The dogs bone was buried near the cats bed.",
         "Paul caused a short circut.",  # the model's hyphen and the spelling fix: one span edit, as easy_merge.merge sees it
         # Chat lines with no end mark, a coinage, a risky first letter, a foreign sentence, an emoji tail
         "i love the new version", "do u have a cat", "I'll track who unfollowed me", "it might be time to koncede",
         "Flamengo fez 21 faltas jogando contra o Boavista, quase o dobro do adversario.", "they never gonna come back 😔",
         "Why is it stuck on black screen when I open it."]
# thorough only: verb-form changes inside quotes or in dialect are held (voiceHeld); the last has the same changes held by neither
VOICE = ['She said "he go to school every day" and left.', "“They was here yesterday,” he said.", "I ain't never seen nobody that run so fast.",
         "He don't know nothing about it, he just walk away.", "Nobody ever seen her since she leave town, y'all.",
         "They was here yesterday and he go home."]
SCRIPTS = ["writing-tools.js", "ai-tells.js", "llm-engine.js", "word-split.js", "bpe.js", "tagger-core.js",
           "tagger-engine.js", "heads.js", "runons.js", "spell.js", "rules.js", "memory.js", "rules-new.js", "text-stage.js", "mlm.js", "grammar-engine.js"]  # offscreen.html's order (memory.js)
COMMON = ["config.json", "tokenizer.json", "verb-form-vocab.txt", "head-soundalike.json", "head-possessive.json", "spelling.json"]
FOLDERS = {  # name -> {file in the grammar folder: file in MODELS}
    "fp32": {"model.onnx": "model.onnx", "easy.onnx": "easy.onnx", "head-punct.json": "head-punct.json"},
    "fp32-lacking": {"model.onnx": "model.onnx"},
    "int8": {"model.onnx": "model.int8-heads.onnx", "easy.onnx": "easy.int8.onnx", "head-punct.json": "head-punct.json"},
    "int8-lacking": {"model.onnx": "model.int8-heads.onnx"},
}
FOLDERS["fp32-thorough"], FOLDERS["int8-thorough"], FOLDERS["fp32-everyday"] = FOLDERS["fp32"], FOLDERS["int8"], FOLDERS["fp32"]
# The shipped Light folder (data/onnx/light-lre1-ship: Standard's spelling layer, the retrained easy tagger, config.json's "easy_wide"), JS against Rust, reported
FOLDERS["int8-light"] = FOLDERS["int8"]
SOURCE = {"int8-light": DATA / "data/onnx/light-lre1-ship"}
# the wide easy gate's kinds (lowercased names and months, a real word for another), which only the Light folder lets the easy model change
LIGHT_EXTRA = ["i went to paris in april and saw my sister.", "We flew form london to berlin last tuesday.", "she said it was to late to go.",
               "He is a diffrent person then he was last year.", "Thanks for the help, it ment alot to me.", "my brother lives in canada now.",
               "I will meet you at the station on monday morning.", "The weather was mad cold in december.", "I love reading books on the internet.",
               "Can you send me the file befor friday?", "We went to the see on saturday.", "i think its time to go home.",
               # a word misspelled into another word or a name, two slips in one sentence, an over-regular past tense
               "helo there! how you dong lad?", "Helo there, how are you doig?", "How are you dong today?", "I dont konw waht to do.", "Yuo are my best freind.",
               "The end fo the road is near.", "Where you going tonight?", "Did you catched the train?", "She he is is my brother.", "Its realy good.",
               "He runned to the shop and buyed milk.", "teh cat sat no the mat.", "Helo Kitty is a brand from Japan.", "The dong is the currency of Vietnam.",
               "Doig scored twice for Dundee.", "I am going ot the shop.", "Wat are you doing?", "I I think so.",
               "We shoud order pizza tonigt.", "is this teh right plcae?", "we ned mroe milk", "i have a gmail account", "la persona mas importante es mi madre", *FIX, *KEEP]
FOLDERS["fp32-se2"] = FOLDERS["fp32-se2-sp0"] = FOLDERS["fp32"]
FOLDERS["fp16-se2"] = FOLDERS["fp16-se2-sp0"] = {"model.onnx": "model.fp16.onnx", "easy.onnx": "easy.fp16.onnx", "head-punct.json": "head-punct.json"}
ROOT = dict.fromkeys(("fp32-se2", "fp16-se2", "fp32-se2-sp0", "fp16-se2-sp0"), SE2)  # where a folder's files come from (default MODELS)
SP0 = ("fp32-se2-sp0", "fp16-se2-sp0")  # these keep browser2-heads' SP0-era spelling.json (no sp / bf keys)
DEFAULT = [n for n in FOLDERS if n not in ROOT]
LARGE_FILE = {"fp32-thorough": "model.onnx", "int8-thorough": "model.int8-heads.onnx"}  # large/<this> for Rust; the page's is model.onnx
STRICT = ("fp32", "fp32-lacking", "fp32-thorough", "fp32-everyday", "fp32-se2", "fp32-se2-sp0")
TIER = "desk"  # --tier: which ship sentence reference and which SP set the se2 arms use (the engines get it too)
MUST_TEXTS = ["Only people with ideological motives denigy the existence of the Berber language.",  # keep_rerank: "deny", not "density"
              'were you able to discuss the "bad faith" proceedings issue yesterday?']  # agree_case: stays "were", not "where"
PAGE = """<!doctype html><meta charset="utf-8"><title>correct parity</title>
<pre id="results"></pre>
<script>globalThis.chrome = { runtime: { getURL: (p) => new URL(p, location.href).href } };
globalThis.NITPICKY_TIER = new URLSearchParams(location.search).get("tier") || undefined;</script>
%s
<script type="module">
const out = document.getElementById("results");
try {
  const name = new URLSearchParams(location.search).get("dir");
  const root = await navigator.storage.getDirectory();
  const models = await root.getDirectoryHandle("models", { create: true });
  for (const slot of ["grammar", "grammar-large"]) await models.removeEntry(slot, { recursive: true }).catch(() => {});
  for (const file of await (await fetch(`models/${name}/files.json`)).json()) {
    const r = await fetch(`models/${name}/${file}`);
    if (!r.ok) throw new Error(file + " " + r.status);
    const [slot, base] = file.startsWith("large/") ? ["grammar-large", file.slice(6)] : ["grammar", file];
    const folder = await models.getDirectoryHandle(slot, { create: true });
    await r.body.pipeTo(await (await folder.getFileHandle(base, { create: true })).createWritable());
  }
  const cases = await (await fetch(`models/${name}/cases.json`)).json();
  const replies = [];
  const t0 = performance.now();
  for (const c of cases) {
    document.title = `${name} ${replies.length}/${cases.length}`;  // progress, for a look over the debugging port
    try { replies.push(await NitpickyGrammar.correct(c.sentence, { thorough: c.thorough, doc: c.doc, caps: c.caps !== false, text: c.text })); }
    catch (e) { replies.push({ error: String(e && e.stack || e) }); }
  }
  const seconds = (performance.now() - t0) / 1000 / cases.length;
  // the runner fails a page whose text says FAILED or CRASHED; inside JSON strings those letters can be escapes
  out.textContent = "RESULT " + JSON.stringify({ replies, seconds }).replace(/F(?=AILED)|C(?=RASHED)/g, (c) => "\\\\u00" + c.charCodeAt(0).toString(16));
} catch (e) { out.textContent = "CRASHED " + (e && e.stack || e); }
</script>
"""


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def cases():
    rng = random.Random(8)
    sentences = rng.sample(read_lines(CWEB), 300) + rng.sample(read_lines(CASUAL), 100)
    spelling = json.loads((MODELS / "spelling.json").read_text(encoding="utf-8"))
    known = set(spelling["words"]) | {w.lower() for w in spelling["words"]}
    out = []
    for k, s in enumerate(sentences):
        # every third sentence gets a document context: its unknown words as repeated, some ever capitalized
        words = dict.fromkeys(w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s))
        doc = [[w, k % 2 == 0] for w in words if w not in known] if k % 3 == 1 else []
        out.append({"sentence": s, "thorough": False, "doc": doc})
    # the layers the samples rarely reach: the easy model's kinds, the heads, contractions, spacing, positions past the BMP
    easy = [r[k] for r in map(json.loads, EASY.read_text(encoding="utf-8").splitlines()) for k in ("wrong", "right")]
    out += [{"sentence": s, "thorough": False, "doc": []} for s in easy + EDGES]
    out.append({"sentence": "The recieve form was recieve by the clerk.", "thorough": False, "doc": [["recieve", False]]})
    out.append({"sentence": "We met Recieve at the recieve desk.", "thorough": False, "doc": [["recieve", True]]})
    out += [{"sentence": "", "thorough": False, "doc": []}, {"sentence": "   ", "thorough": False, "doc": []}]
    thorough = [dict(c, thorough=True) for c in out[:-2]] + [{"sentence": s, "thorough": True, "doc": []} for s in VOICE] + out[-2:]
    wide = out[:-2] + [{"sentence": s, "thorough": False, "doc": []} for s in LIGHT_EXTRA] + out[-2:]
    return {name: thorough if name in LARGE_FILE else wide if name == "int8-light" else out for name in FOLDERS if name != "fp32-everyday"}


def sp0_problem(name, texts, root=DATA):
    """None when the sp0 reference of a set was built from these input texts (its stamp: the sha256 and row count), else the stale message."""
    from nitpicky_eval import ship as sh
    return sh.sp0_stale(root / f"runs/ship.desk.{name}.sp0.sentence.json", root / f"runs/ship.desk.{name}.sp0.sentence.stamp.json", texts)


def same_model(a, b):
    """True when the two model files have the same SHA-256."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return hashlib.file_digest(fa, "sha256").hexdigest() == hashlib.file_digest(fb, "sha256").hexdigest()


def guard_models(tier="desk", explicit=False, se2=SE2):
    """The SE2 folder's models must not be browser2-heads' files: a folder swap would otherwise test one model as the other. Prints SKIP (naming
    the folder) instead of raising when se2-heads is missing, and for --tier browser with explicit folder args."""
    if not se2.is_dir() or (tier == "browser" and explicit):
        why = "folder missing" if not se2.is_dir() else "--tier browser with explicit folder args"
        print(f"SKIP data/onnx/se2-heads: {why}; the model guard is not run")
        return
    for f in ("model.onnx", "model.fp16.onnx"):
        assert not same_model(se2 / f, MODELS / f), f"data/onnx/se2-heads/{f} is the same file as browser2-heads/{f}"


def row_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def fixture():
    """{set: {row: {set, row, sha, why}}} from parity_rows.json: the run-on stop rows (SPLIT_STOPS, easy_merge.lone_stop) and the rows where a
    sentence follows a stop and starts lowercase in a text with capitals (case_rules' after_stop). Always compared, 0 may differ."""
    out = {}
    for r in json.loads(FIXTURE.read_text(encoding="utf-8")):
        out.setdefault(r["set"], {})[r["row"]] = r
    return out


def se2_ref(tier):
    """(cases, texts, want): the sentences of SE2_TEXTS' sampled texts (and the fixture rows) as cases, [(set, row, text, [(start, sentence,
    case index)], why)] (why: the fixture's reason, "" for a sampled text), and {arm: the Python reference text of each, None where the arm has
    none}: runs/ship.<tier>.<set>.sentence.json (SP1 or SP_BROWSER, BF1) and, for the -sp0 arms, runs/ship.desk.<set>.sp0.sentence.json (dev and
    casual-real-dev only: the fixture's kinds-dev rows have none). The MUST_TEXTS rows of dev are always sampled."""
    from nitpicky_eval import easy_merge as em
    rng, cases, texts, real, sp0 = random.Random(31), [], [], [], []
    fixed = fixture()
    for name, n in {**SE2_TEXTS, **{s: 0 for s in fixed if s not in SE2_TEXTS}}.items():
        tags = json.loads((DATA / f"runs/everyday-tags.{name}.se2.json").read_text(encoding="utf-8"))
        ref = json.loads((DATA / f"runs/ship.{tier}.{name}.sentence.json").read_text(encoding="utf-8"))
        old = None
        if name in SE2_TEXTS:
            msg = sp0_problem(name, tags["texts"])
            if msg:
                sys.exit(f"{name}: {msg}")
            old = json.loads((DATA / f"runs/ship.desk.{name}.sp0.sentence.json").read_text(encoding="utf-8"))
            assert len(old) == len(tags["texts"]), name
        assert len(ref) == len(tags["texts"]), name
        for k, r in fixed.get(name, {}).items():
            assert row_sha(tags["texts"][k]) == r["sha"], f"{name} row {k} is not the text parity_rows.json was built from: rebuild with `python -m nitpicky_model.test_correct_parity fixture`"
        must = [k for k, t in enumerate(tags["texts"]) if t in MUST_TEXTS]
        assert name != "dev" or len(must) == len(MUST_TEXTS), (name, must)
        for k in sorted(set(must) | set(rng.sample(range(len(ref)), n)) | set(fixed.get(name, {}))):
            text, doc, mine = tags["texts"][k], em.document([tags["texts"][k]]), []
            for start, s in tags["cut"][k]:
                # llm-engine.js request(): the document's repeated words in this sentence, in order, and whether it ever capitalizes each;
                # text: the whole message, for the message-level foreign_text check
                repeated = {w for w, c in doc[0].items() if c > 1}
                words = dict.fromkeys(m.group().lower() for m in em.WORD.finditer(s))
                mine.append((start, s, len(cases)))
                cases.append({"sentence": s, "thorough": False, "doc": [[w, w in doc[1]] for w in words if w in repeated], "caps": bool(doc[1]),
                              "text": text})
            texts.append((name, k, text, mine, fixed.get(name, {}).get(k, {}).get("why", "")))
            real.append(ref[k])
            sp0.append(old[k] if old else None)
    return cases, texts, {name: sp0 if name in SP0 else real for name in ROOT}


def build_fixture():
    """Writes parity_rows.json from the ship references (dev sets only): every text whose reference has a lone-stop edit that only SPLIT_STOPS
    allows (the rule is off in the old easy_kind), in the desk or browser reference, and every text with a sentence after a stop that starts
    with a lowercase dictionary word, in a text with capitals (case_rules' after_stop path)."""
    from nitpicky_eval import easy_merge as em
    from nitpicky_model.edits import span_edits
    from nitpicky_model.spell import known
    rows = []
    for name in ("dev", "casual-real-dev", "kinds-dev"):
        tags = json.loads((DATA / f"runs/everyday-tags.{name}.se2.json").read_text(encoding="utf-8"))
        refs = [json.loads((DATA / f"runs/ship.{t}.{name}.sentence.json").read_text(encoding="utf-8")) for t in ("desk", "browser")]
        for k, (text, cut) in enumerate(zip(tags["texts"], tags["cut"])):
            why = []
            for ref in refs:
                for e in span_edits(text, ref[k]):
                    old, new, after = text[e["start"]:e["end"]], e["replacement"], text[e["end"]:]
                    before = (re.findall(r"[\w']+", text[:e["start"]]) or [""])[-1]
                    em.SPLIT_STOPS["on"] = False
                    off = em.easy_kind(old, new, before, after)
                    em.SPLIT_STOPS["on"] = True
                    if em.easy_kind(old, new, before, after) and not off and "runon" not in why:
                        why.append("runon")
            if em.document([text])[1]:
                for start, s in cut[1:]:
                    m = re.match(r"[\"'(]?([a-z][a-z'’]*)", s)
                    if m and re.search(r"[.!?]", text[:start]) and known(m[1]) and "after_stop" not in why:
                        why.append("after_stop")
            if why:
                rows.append({"set": name, "row": k, "sha": row_sha(text), "why": "+".join(why)})
    FIXTURE.write_text("[" + chr(10) + ("," + chr(10)).join(" " + json.dumps(r) for r in rows) + chr(10) + "]" + chr(10), encoding="utf-8")
    print(f"{len(rows)} rows:", {w: sum(w in r["why"] for r in rows) for w in ("runon", "after_stop")})


def join(text, mine, replies):
    """The extension's check on one text: each sentence's fixes, plus its run-on flags that overlap no fix (everyday_flags.outputs)."""
    from nitpicky_eval.everyday_diagnose import shift
    from nitpicky_model.edits import apply_edits, suggestions
    final = []
    for start, s, i in mine:
        r = replies[i]
        fixes = suggestions(s, r["content"])
        flags = suggestions(s, r["flagged"]) if "flagged" in r else []
        hit = lambda e, f: (e["start"], e["end"], e["replacement"]) == (f["start"], f["end"], f["replacement"]) or e["start"] < f["end"] and f["start"] < e["end"]
        final += shift(fixes + [e for e in flags if not any(hit(e, f) for f in fixes)], start)
    return apply_edits(text, sorted(final, key=lambda e: e["start"]))


MUST = {"Paul caused a short circut."}


def everyday(n=300):
    """fp32-everyday's cases and the Python tier's answers: [{sentence, thorough, doc, caps}], [{content, flagged?}]."""
    from nitpicky_eval import easy_merge as em
    from nitpicky_eval import everyday_flags as ef
    from nitpicky_eval.everyday_diagnose import with_flags
    from nitpicky_model import spell
    from nitpicky_model.spell import known
    spell.SP.clear()  # SP1 (the Python default) is not ported
    rows = [json.loads(l) for l in (DATA / "data/everyday/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    prep = ef.prepare(rows, "dev")
    ef.load_labels()
    poss = em.possessive_edits(prep["name"], prep["flat"])
    at = [(t, start, s) for t, cut in zip(prep["texts"], prep["cut"]) for start, s in cut]
    unknown = [k for k, (_, _, s) in enumerate(at) if any(not known(w) for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s))]
    rng = random.Random(26)
    picked = [k for k, (_, _, s) in enumerate(at) if s in MUST][:n]  # the CLI confirmation's one Python/Rust difference, fixed
    picked += rng.sample([k for k in unknown if k not in set(picked)], 2 * n // 3 - len(picked))
    picked += rng.sample([k for k in range(len(at)) if k not in set(picked)], n - len(picked))
    cases, want = [], []
    for k in sorted(picked):
        text, start, s = at[k]
        doc = em.document([text])
        merged = em.merge(s, prep["main"][k], prep["easy"][k], True, True, quote_guard=True, sound=prep["sound"][k], possessive=poss[k],
                          doc=doc, spell_guard=True, after_stop=bool(ef.STOP.search(text[:start])))
        flags = em.runons().flags
        want.append({"content": merged, **({"flagged": em.case_rules(with_flags(merged, flags), bool(doc[1]))} if flags else {})})
        # llm-engine.js request(): the document's repeated words in this sentence, in order, and whether it ever capitalizes each
        repeated = {w for w, c in doc[0].items() if c > 1}
        words = dict.fromkeys(m.group().lower() for m in em.WORD.finditer(s))
        cases.append({"sentence": s, "thorough": False, "doc": [[w, w in doc[1]] for w in words if w in repeated], "caps": bool(doc[1])})
    return cases, want


def layout(tmp, names, todo):
    """Each model folder twice, with its cases: as a grammar folder for Rust (tmp/<name>) and served to the page (tmp/site/models/<name>)."""
    site = tmp / "site"
    (site / "grammar").mkdir(parents=True)
    for f in SCRIPTS + ["tokenizer-rules.json"]:
        link(EXT / f, site / f)
    for f in (EXT / "grammar").iterdir():
        link(f, site / "grammar" / f.name)
    for name in names:
        files = {f: f for f in COMMON} | FOLDERS[name]
        for folder in (tmp / name, site / "models" / name):
            folder.mkdir(parents=True)
            for dst, src in files.items():
                link((MODELS if name in SP0 and dst == "spelling.json" else SOURCE.get(name) or ROOT.get(name, MODELS)) / src, folder / dst)
        served = sorted(files)
        if name in LARGE_FILE:
            for folder, dst in ((tmp / name, LARGE_FILE[name]), (site / "models" / name, "model.onnx")):
                (folder / "large").mkdir()
                link(LARGE / LARGE_FILE[name], folder / "large" / dst)
            served.append("large/model.onnx")
        (site / "models" / name / "files.json").write_text(json.dumps(served), encoding="utf-8")
        (site / "models" / name / "cases.json").write_text(json.dumps(todo[name]), encoding="utf-8")
    (site / "correct.html").write_text(PAGE % "\n".join(f'<script src="{f}"></script>' for f in SCRIPTS), encoding="utf-8")
    return site


def run_js(site, names, page="correct.html"):
    proc = subprocess.run(["node", "extension/tests/run-page-tests.mjs", "--folder", str(site), "--timeout", "3600",
                           *[f"{page}?dir={n}&tier={TIER}" for n in names]], capture_output=True, text=True, encoding="utf-8")
    results = [json.loads(line.strip()[len("RESULT "):]) for line in proc.stdout.splitlines() if line.strip().startswith("RESULT ")]
    if proc.returncode or len(results) != len(names):
        # the whole runner output: its "== page: FAILED" lines come before the RESULT lines, and the last 3,000 characters hid which arm failed
        Path("runs/correct-js-failed.log").write_text(proc.stdout + "\n--- stderr\n" + proc.stderr, encoding="utf-8")  # the whole output, for a look
        errors = sorted({e[:300] for line in proc.stdout.splitlines() if line.strip().startswith("RESULT ") for e in re.findall(r'"error":"((?:[^"\\]|\\.)*)"', line)})
        raise SystemExit(f"the JS page failed (exit {proc.returncode}, {len(results)} of {len(names)} RESULT lines); whole output in runs/correct-js-failed.log\n"
                         + "\n".join(l if len(l) < 600 else l[:300] + " ... " + l[-300:] for l in proc.stdout.splitlines())
                         + f"\ndistinct page errors: {errors}\n{proc.stderr}")
    return dict(zip(names, results))


def main():
    global TIER
    args = sys.argv[1:]
    if "--tier" in args:
        TIER = args[args.index("--tier") + 1]
        assert TIER in ("desk", "browser"), TIER
        del args[args.index("--tier"):args.index("--tier") + 2]
    guard_models(TIER, explicit=bool(args))
    names = args or DEFAULT
    assert set(names) <= set(FOLDERS), f"folders: {list(FOLDERS)}"
    todo, python, se2 = cases(), None, None
    if "fp32-everyday" in names:
        todo["fp32-everyday"], python = everyday()
    if set(names) & set(ROOT):
        extra, texts, want = se2_ref(TIER)
        base = len(todo["fp32-se2"])  # the reference cases come after the generic ones: join() reads replies[base:]
        for name in ROOT:
            todo[name] = todo[name] + extra
        # an arm keeps the texts it has a reference for (the -sp0 arms have none for the fixture's kinds-dev rows)
        se2 = {name: ([t for t, w in zip(texts, want[name]) if w is not None], [w for w in want[name] if w is not None], base) for name in ROOT}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        site = layout(tmp, names, todo)
        js = run_js(site, names)
        rust = {}
        for name in names:
            out = tmp / f"{name}.out.json"
            rust_engine.run("correct", str(tmp / name), str(site / "models" / name / "cases.json"), str(out), TIER)
            rust[name] = json.loads(out.read_text(encoding="utf-8"))  # the replies, as the JS gives them
    compare(todo, js, rust, python, se2)


def compare(cases_of, js, rust, python=None, se2=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")  # the cases print with their emoji on a Windows console
    failures = []
    for name in rust:
        todo = cases_of[name]
        got, want = rust[name], js[name]["replies"]
        assert len(got) == len(want) == len(todo), f"{name}: {len(got)} Rust and {len(want)} JS replies for {len(todo)} cases"
        errors = [r["error"] for r in want if "error" in r]
        if errors:
            failures.append(f"{name}: the JS threw on {len(errors)} cases, first: {errors[0][:300]}")
        blank = [k for k, c in enumerate(todo) if not c["sentence"].strip()]
        for k in blank:
            if got[k] != {"content": todo[k]["sentence"]}:
                failures.append(f"{name}: {todo[k]['sentence']!r} gave {got[k]} (want it unchanged)")
        bad = [k for k in range(len(todo)) if k not in blank and got[k] != want[k]]
        checked = len(todo) - len(blank)
        changed = sum(w.get("content") != todo[k]["sentence"] or "flagged" in w for k, w in enumerate(want) if k not in blank)
        held = sum("optional" in w for w in want)
        print(f"{name}: {checked - len(bad)} of {checked} replies identical ({changed} with a change or flag, {held} with held edits in JS); "
              f"{js[name]['seconds']:.3f} s a sentence in Chrome; JS on blanks: "
              f"{[want[k] for k in blank]}")
        for k in bad:
            print(f"  [{k}] {todo[k]['sentence'][:200]!r} doc={todo[k]['doc']}\n     JS   {want[k]}\n     Rust {got[k]}")
        if name in LARGE_FILE and not held:
            failures.append(f"{name}: the JS held no edit, so the voice guard went untested")
        voice_bad = [k for k in bad if todo[k]["sentence"] in VOICE and todo[k]["thorough"]]
        if name in STRICT and voice_bad:
            failures.append(f"{name}: {len(voice_bad)} of the VOICE cases differ (they must match exactly)")
        if name in STRICT and len(bad) > 0.01 * checked:
            failures.append(f"{name}: {len(bad)} of {checked} replies differ (the bar is 1 in 100)")
        if name == "fp32-everyday" and python is not None:
            view = lambda r: {k: r[k] for k in ("content", "flagged") if k in r}
            for side, replies in (("JS", want), ("Rust", got)):
                off = [k for k in range(len(todo)) if view(replies[k]) != python[k]]
                print(f"{name}: Python and {side} agree on {len(todo) - len(off)} of {len(todo)}")
                for k in off:
                    print(f"  [{k}] {todo[k]['sentence'][:200]!r} caps={todo[k]['caps']}\n     Python {python[k]}\n     {side:<6} {view(replies[k])}")
                if off:
                    failures.append(f"{name}: {len(off)} of {len(todo)} {side} replies differ from Python's (the bar is exact)")
        if name in ROOT and se2:
            texts, ref, base = se2[name]
            what = "the Python SP0 sentence stage" if name in SP0 else f"the Python ship.{TIER} sentence stage"
            for side, replies in (("JS", want), ("Rust", got)):
                made = [join(text, mine, replies[base:]) for _, _, text, mine, _ in texts]
                off = [k for k in range(len(texts)) if made[k] != ref[k]]
                print(f"{name}: {side} against {what}: differ {len(off)} of {len(texts)} final texts")
                for k, (_, _, t, _, _) in enumerate(texts):
                    if t in MUST_TEXTS:
                        print(f"  named row {t[:60]!r}: Python {ref[k][:90]!r}  {side} {made[k][:90]!r}")
                for k in off[:25]:
                    print(f"  {texts[k][0]}[{texts[k][1]}] {texts[k][2][:200]!r}\n     Python {ref[k][:200]!r}\n     {side:<6} {made[k][:200]!r}")
                fixed = [k for k in range(len(texts)) if texts[k][4]]
                fixed_off = [k for k in off if texts[k][4]]
                print(f"{name}: {side} fixture rows (run-on stops, a sentence after a stop): differ {len(fixed_off)} of {len(fixed)}")
                if name in STRICT and fixed_off:
                    failures.append(f"{name}: {len(fixed_off)} of {len(fixed)} {side} fixture rows differ from Python's (the bar is 0)")
                if name in STRICT and len(off) > 0.01 * len(texts):
                    failures.append(f"{name}: {len(off)} of {len(texts)} {side} texts differ from Python's (the bar is 1 in 100)")
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")


def selftest():
    """The sp0 stamp check and the model guard, on temporary files (no models needed)."""
    from nitpicky_eval import ship as sh
    texts = ["a b", "c"]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "runs").mkdir()
        (root / "runs/ship.desk.dev.sp0.sentence.json").write_text(json.dumps(["a b", "c"]), encoding="utf-8")
        (root / "runs/ship.desk.dev.sp0.sentence.stamp.json").write_text(json.dumps(sh.sp0_stamp(texts)), encoding="utf-8")
        assert sp0_problem("dev", texts, root) is None
        assert sp0_problem("dev", ["a b", "changed"], root) == sh.STALE_SP0, "changed input texts must be stale"
        (root / "runs/ship.desk.dev.sp0.sentence.stamp.json").unlink()
        assert sp0_problem("dev", texts, root) == sh.STALE_SP0, "a missing stamp must be stale"
        a, b, c = root / "a.onnx", root / "b.onnx", root / "c.onnx"
        a.write_bytes(b"same"), b.write_bytes(b"same"), c.write_bytes(b"other")
        assert same_model(a, b) and not same_model(a, c), "same_model compares content"
        import contextlib
        import io
        for args, tier, explicit in ((dict(se2=root / "no-such-folder"), "desk", False), (dict(), "browser", True)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                guard_models(tier, explicit=explicit, **args)  # SKIP, not an error, for a missing folder and for --tier browser with folder args
            assert "SKIP" in buf.getvalue() and "data/onnx/se2-heads" in buf.getvalue(), buf.getvalue()
    rows = fixture()  # the committed rows: kinds-dev's run-on texts, and texts with a sentence after a stop
    assert sum("runon" in r["why"] for v in rows.values() for r in v.values()) >= 50 and sum("after_stop" in r["why"] for v in rows.values() for r in v.values()) >= 30, "parity_rows.json is too thin"
    assert row_sha("a") != row_sha("b") and len(row_sha("a")) == 12
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif sys.argv[1:] == ["fixture"]:
        build_fixture()
    else:
        main()
