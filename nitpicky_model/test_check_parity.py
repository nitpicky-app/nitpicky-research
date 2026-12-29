"""The native checking flow (desktop/engine/src/check.rs, `Checker`) must give what extension/public/llm-engine.js's check() and
checkNow() give on the extension's default path (the grammar tagger): the sentences of a whole text, the "References" cut, each
sentence's request with the document's repeated words, the answer cache (MAX_CACHED 4,000, re-asked when an unknown word's
standing changes), the suggestions (describe, run-on flags) at their places in the whole text, and the status (partial: a sentence too
long to check, cut at the model's 80 pieces, or changed too much).

The JS reference runs unmodified in headless Chrome, as test_correct_parity.py does it (offscreen.html's scripts, the model folder in
OPFS), with chrome.runtime.sendMessage standing in for background.js's nitpicky-tag relay to NitpickyGrammar.correct, so llm-engine.js's
own complete() runs. A check step calls check() until its queue has drained (status no longer "checking") and reads the last call's
suggestions and status; a count step awaits checkNow(). Both sides report how many sentences each step sent to the model ("asked").
One engine per side for all steps, in order, so the cache carries from step to step.

Steps: texts of 2-6 sentences from the 300 cweb-tune + 100 casual sentences of test_correct_parity (plus 130 more cweb-tune ones, so
the cache passes 500, a long essay's worth), joined by spaces, line breaks, CRLF, blank lines or rich-editor blocks (`breaks`); then a text with a
References section, a ~90-word sentence (cut at 80 pieces -> partial), an over-1,200-character sentence (tooLong -> partial), "" and
"   " (no model call), emoji and combining accents, the cache cases (one sentence edited -> only it is re-asked; an unknown word's
standing changes -> its sentence is re-asked), the first text again (still remembered: nothing asked); then checkNow on 50 texts.

The bar: on the fp32 folder at most 1 in 100 steps may differ (float noise, every difference to be explained), and the
named cases must behave as stated on both sides; the int8 folder is run and reported only.

Check() runs text-stage.js / text_stage.rs once the sentence answers
are in (the page's sendMessage stands in for background.js's nitpicky-text-stage relay to NitpickyGrammar.textStage) and layers its edits
on the sentence suggestions. fp32-se2 and fp16-se2 (data/onnx/se2-heads, as test_correct_parity) run the generic steps and then the
sampled dev / casual-real-dev texts of test_correct_parity's SE2_TEXTS through check(); each side's final text (the suggestions applied) is
held to runs/ship.<tier>.<set>.cap.json, the Python ship reference with CAP1 and without the MLM / MC8 layers
(`python -m nitpicky_eval.ship build <tier> dev,casual-real-dev --cap`). fp32-se2 is held to the 1 in 100 bar against it for each engine;
fp16-se2 is reported.

uv run --extra models python -m nitpicky_model.test_check_parity [--tier desk|browser] [folder ...]   (default: fp32 int8)

"""
import json
import os
import random
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines

from . import rust_engine
from . import test_correct_parity as parity
from .test_correct_parity import CASUAL, COMMON, CWEB, DATA, EXT, MODELS, ROOT, SCRIPTS, link, run_js

FOLDERS = {  # name -> {file in the grammar folder: file in MODELS}
    "fp32": {"model.onnx": "model.onnx", "easy.onnx": "easy.onnx", "head-punct.json": "head-punct.json"},
    "int8": {"model.onnx": "model.int8-heads.onnx", "easy.onnx": "easy.int8.onnx", "head-punct.json": "head-punct.json"},
}
FOLDERS["fp32-se2"] = parity.FOLDERS["fp32-se2"]
FOLDERS["fp16-se2"] = parity.FOLDERS["fp16-se2"]
STRICT = ("fp32", "fp32-se2")
DEFAULT = ["fp32", "int8"]  # the SE2 arms are named on the command line
LONG = ("Their going to the old market near the river early tomorrow morning because my aunt wants fresh bread and some apples and a "
        "few pears for the big family dinner that she is planning for the whole weekend with all of our cousins from the north who are "
        "driving down in two cars packed with children and dogs and far too many bags for such a short visit to a small house that has "
        "only one bathroom and a tiny kitchen where nobody can really cook anything at all without bumping into each other they was")
PAGE = """<!doctype html><meta charset="utf-8"><title>check parity</title>
<pre id="results"></pre>
<script>
// background.js's nitpicky-tag relay to offscreen.js (NitpickyGrammar.correct), so llm-engine.js's complete() runs as in the extension
let asked = 0;
// A folder without masked-LM graphs is Light and gets no CAP1; the se2 arms are Standard's sentence stage + CAP1 without them
const CAP1_FORCED = /se2/.test(new URLSearchParams(location.search).get("dir")) ? { cap1: true } : {};
// Every check carries the writer's memory, here an empty one: the results must be what they were without it
const EMPTY_MEMORY = { dictionary: [], ignored: [], dialect: "us" };
const failures = [];
globalThis.NITPICKY_TIER = new URLSearchParams(location.search).get("tier") || undefined;
globalThis.chrome = { runtime: { id: "parity", getURL: (p) => new URL(p, location.href).href, sendMessage: async (m) => {
  if (m.type === "nitpicky-text-stage") {  // background.js's relay to the offscreen page's NitpickyGrammar.textStage
    const trace = new NitpickyLLM.Trace(m.merged);  // as offscreen.js: the reply carries the rules of its changes
    let more = false;
    try { return { merged: await NitpickyGrammar.textStage(m.original, m.merged, { ...CAP1_FORCED, trace, onMore: () => { more = true; } }), owners: trace.owners(), more }; } catch (e) { failures.push(String(e && e.stack || e)); return { error: true }; }
  }
  asked++;
  try {
    const result = await NitpickyGrammar.correct(m.sentence, { thorough: !!m.thorough, doc: m.doc || [], caps: m.caps !== false, text: m.text });
    return { content: result.content, flagged: result.flagged, optional: result.optional, maybe: result.maybe, unknown: result.unknown, cut: result.cut, owners: result.owners };
  } catch (e) { failures.push(String(e && e.stack || e)); return { error: true }; }
} } };
</script>
%s
<script type="module">
const out = document.getElementById("results");
try {
  const name = new URLSearchParams(location.search).get("dir");
  const root = await navigator.storage.getDirectory();
  const models = await root.getDirectoryHandle("models", { create: true });
  await models.removeEntry("grammar", { recursive: true }).catch(() => {});
  const grammar = await models.getDirectoryHandle("grammar", { create: true });
  for (const file of await (await fetch(`models/${name}/files.json`)).json()) {
    const r = await fetch(`models/${name}/${file}`);
    if (!r.ok) throw new Error(file + " " + r.status);
    await r.body.pipeTo(await (await grammar.getFileHandle(file, { create: true })).createWritable());
  }
  const llm = NitpickyLLM, steps = await (await fetch(`models/${name}/steps.json`)).json(), results = [];
  const chars = (text, k) => Array.from(text.slice(0, k)).length;  // UTF-16 offset -> characters
  const units = (text, k) => Array.from(text).slice(0, k).join("").length;  // characters -> UTF-16 offset
  const t0 = performance.now();
  for (const s of steps) {
    document.title = `${name} ${results.length}/${steps.length}`;
    const before = asked;
    if (s.op === "count") {
      results.push({ count: await llm.checkNow(s.text), asked: asked - before });
      continue;
    }
    const breaks = s.breaks.map((k) => units(s.text, k));
    let found;
    for (;;) {  // the field's queue: check, wait for its answers, check again for what it now shows
      found = llm.check(s.text, breaks, { memory: EMPTY_MEMORY });
      if (llm.status() !== "checking") break;
      while (llm.status() === "checking") await new Promise((r) => setTimeout(r, 1));
    }
    const status = llm.status();
    const said = (e) => ({ start: chars(s.text, e.start), end: chars(s.text, e.end), replacement: e.replacement, reason: e.reason, type: e.type, ...(e.rule ? { rule: e.rule } : {}) });
    results.push({ suggestions: found.map(said), ...(llm.maybe.length ? { maybe: llm.maybe.map(said) } : {}), partial: status === "partial", asked: asked - before, ...(status === "offline" ? { offline: true } : {}) });
  }
  const seconds = (performance.now() - t0) / 1000;
  // the runner fails a page whose text says FAILED or CRASHED; inside JSON strings those letters can be escapes
  out.textContent = "RESULT " + JSON.stringify({ results, failures, seconds }).replace(/F(?=AILED)|C(?=RASHED)/g, (c) => "\\\\u00" + c.charCodeAt(0).toString(16));
} catch (e) { out.textContent = "CRASHED " + (e && e.stack || e); }
</script>
"""


def steps():
    """The steps, and the indexes of the named cases: {name: step index}."""
    rng = random.Random(8)  # test_correct_parity's sentences, then 130 more cweb-tune ones
    cweb = read_lines(CWEB)
    sentences = rng.sample(cweb, 300) + rng.sample(read_lines(CASUAL), 100)
    sentences += random.Random(12).sample([s for s in cweb if s not in sentences], 130)
    rng = random.Random(12)
    texts, at = [], 0
    while at < len(sentences):
        group = sentences[at:at + rng.randint(2, 6)]
        at += len(group)
        how = rng.choice([" ", " ", " ", "\n", "\r\n", " \n\n", "blocks"])
        if how == "blocks":  # a rich editor's blocks: no separator in its plain text, a break at each block's start
            text, breaks = "".join(group), []
            for s in group[:-1]:
                breaks.append((breaks[-1] if breaks else 0) + len(s))
        else:
            text, breaks = how.join(group), []
        texts.append((text, breaks))
    out = [{"op": "check", "text": t, "breaks": b} for t, b in texts]
    named = {}

    def add(name, text, breaks=(), op="check"):
        named[name] = len(out)
        out.append({"op": op, "text": text, "breaks": list(breaks)} if op == "check" else {"op": op, "text": text})

    references = ("Their going home today. I seen it yesterday.\n\nReferences\nSmith, J. (2020). Teh study of thing's. Journal of stuff, 3, "
                  "1-9.\nJones, K. (2019). A other title.")
    add("references", references)
    add("cut", LONG)
    add("cut in a text", f"This one is short. {LONG}\nShe go home.")
    add("too long", "She go home. " + "word " * 250 + "end.")
    add("empty", "")
    add("blank", "   ")
    add("emoji", "Café 😀 naïve its fine.\r\nCafé is nice, their going home. 😀😀 She go home. 👍🏽 I seen it.")
    cache = ["The cat sat on teh mat today.", "She go to school every day.", "We was happy about it all."]
    add("cache first", " ".join(cache))
    add("cache edited", " ".join([cache[0], "She goes to school every day now.", cache[2]]))
    add("doc both", "We met Zorblatt at the front desk. Then zorblatt left early.")
    add("doc one", "We met Zorblatt at the front desk.")  # zorblatt: repeated and capitalized -> once: re-asked
    add("doc again", "We met Zorblatt at the front desk.")
    # tab-separated lines once got "' ' for a tab" suggestions labelled capitalization
    add("spacing", "2\tGitHub Typo Corpus\tLarge collection of natural typo edits\nShe  went\u00a0home \t today.\n3\tTheir going\thome.")
    add("tab row", "1\t2\t3\t4\t5\t6\t7\t8\tTheir going home")  # the tabs alone used to pass the change cap: "Couldn't check all"
    # An all-lowercase text gets no capital from any edit; the same sentence in a text with a
    # capital elsewhere is asked again (its answer depended on the document having none)
    lower = "i think teh plan is good. we dont go now and i dont know why."  # one sentence: no break before a lowercase word
    add("lower alone", lower)
    add("lower with caps", lower + " Then We left.")
    add("remembered", texts[0][0], texts[0][1])
    for t, _ in rng.sample(texts, 48):
        out.append({"op": "count", "text": t})
    add("count references", references, op="count")
    add("count emoji", out[named["emoji"]]["text"], op="count")
    return out, named


def expectations(named, results):
    """The named cases' behaviour, on one side's results: a list of problems."""
    r = lambda name: results[named[name]]  # noqa: E731
    problems = []
    # partial False on texts that ARE read: a cut signal stuck on would otherwise pass on both sides alike
    want = {"empty": (0, False), "blank": (0, False), "cut": (None, True), "cut in a text": (None, True), "too long": (None, True),
            "tab row": (1, False), "cache first": (3, False), "cache edited": (1, False), "doc both": (2, False), "doc one": (1, None), "doc again": (0, None),
            "lower with caps": (2, None)}
    for name, (asked, partial) in want.items():
        if asked is not None and r(name)["asked"] != asked:
            problems.append(f"{name}: asked {r(name)['asked']}, want {asked}")
        if partial is not None and r(name)["partial"] != partial:
            problems.append(f"{name}: partial {r(name)['partial']}, want {partial}")
    for name in ("empty", "blank"):
        if r(name)["suggestions"]:
            problems.append(f"{name}: suggestions {r(name)['suggestions']}")
    spacing = [x for x in r("spacing")["suggestions"] if not x["replacement"].strip() or x["reason"].startswith("This capitalization")]
    if spacing or not r("spacing")["suggestions"]:
        problems.append(f"spacing: whitespace suggestions {spacing}, or the real fix is missing: {r('spacing')['suggestions']}")
    if not r("tab row")["suggestions"]:
        problems.append("tab row: its fix is missing")
    if r("remembered")["asked"]:
        problems.append("remembered: the first text was asked again after 500+ others")
    if r("references")["asked"] != 2:
        problems.append(f"references: asked {r('references')['asked']}, want 2 (the references are never read)")
    capitals = [x for x in r("lower alone")["suggestions"] if x["replacement"] != x["replacement"].lower()]
    if capitals or not r("lower alone")["suggestions"]:
        problems.append(f"lower alone: capitals {capitals}, or no fix at all: {r('lower alone')['suggestions']}")
    if not any(x["replacement"] != x["replacement"].lower() for x in r("lower with caps")["suggestions"]):
        problems.append(f"lower with caps: no capital once the text has one: {r('lower with caps')['suggestions']}")
    if not any(s["start"] < 30 for s in r("cut")["suggestions"]):
        problems.append(f"cut: no fix in its first part: {r('cut')['suggestions']}")
    return problems


def se2_steps():
    """The SE2 arms' extra steps: the sampled texts of test_correct_parity's SE2_TEXTS as checks, and [(set, row, python final text)] for them:
    runs/ship.<tier>.<set>.cap.json, the sentence stage with CAP1 (no MLM / MC8)."""
    _, texts, _ = parity.se2_ref(parity.TIER)
    rows = [(name, k, text) for name, k, text, *_ in texts if name in parity.SE2_TEXTS]  # the fixture rows of kinds-dev have no .cap reference
    cap = {}
    for name in parity.SE2_TEXTS:
        read = lambda kind: json.loads((DATA / f"runs/ship.{parity.TIER}.{name}.{kind}.json").read_text(encoding="utf-8"))  # noqa: E731
        cap[name], sentence = read("cap"), read("sentence")
        # CAP1 changes only a few rows of a set, and the sample may hold none: every one it changes is checked too
        have = {k for n, k, _ in rows if n == name}
        tags = json.loads((DATA / f"runs/everyday-tags.{name}.se2.json").read_text(encoding="utf-8"))["texts"]
        rows += [(name, k, tags[k]) for k in range(len(tags)) if cap[name][k] != sentence[k] and k not in have]
    return [{"op": "check", "text": text, "breaks": []} for _, _, text in rows], [(name, k, text, cap[name][k]) for name, k, text in rows]


def layout(tmp, todo):
    """Each model folder twice: as a grammar folder for Rust (tmp/<name>) and served to the page (tmp/site/models/<name>)."""
    site = tmp / "site"
    (site / "grammar").mkdir(parents=True)
    for f in SCRIPTS + ["tokenizer-rules.json"]:
        link(EXT / f, site / f)
    for f in (EXT / "grammar").iterdir():
        link(f, site / "grammar" / f.name)
    for name in todo:
        files = {f: f for f in COMMON} | FOLDERS[name]
        for folder in (tmp / name, site / "models" / name):
            folder.mkdir(parents=True)
            for dst, src in files.items():
                link(ROOT.get(name, MODELS) / src, folder / dst)
        (site / "models" / name / "files.json").write_text(json.dumps(sorted(files)), encoding="utf-8")
        (site / "models" / name / "steps.json").write_text(json.dumps(todo[name]), encoding="utf-8")
    (site / "check.html").write_text(PAGE % "\n".join(f'<script src="{f}"></script>' for f in SCRIPTS), encoding="utf-8")
    return site


def main():
    args = sys.argv[1:]
    if "--tier" in args:
        parity.TIER = args[args.index("--tier") + 1]
        assert parity.TIER in ("desk", "browser"), parity.TIER
        del args[args.index("--tier"):args.index("--tier") + 2]
    names = args or DEFAULT
    assert set(names) <= set(FOLDERS), f"folders: {list(FOLDERS)}"
    generic, named = steps()
    extra, python = se2_steps() if set(names) & set(ROOT) else ([], [])
    todo = {name: generic + (extra if name in ROOT else []) for name in names}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        site = layout(tmp, todo)
        js = run_js(site, names, page="check.html")
        rust = {}
        for name in names:
            out = tmp / f"{name}.out.json"
            # A folder without MLM graphs is Light and gets no CAP1; the se2 arms are Standard's sentence stage + CAP1 without them
            # (the JS page forces it, CAP1_FORCED; the Rust CLI reads NITPICKY_CAP1)
            os.environ["NITPICKY_CAP1"] = "1" if "se2" in name else "0"
            rust_engine.run("check", str(tmp / name), str(site / "models" / name / "steps.json"), str(out), parity.TIER)
            rust[name] = json.loads(out.read_text(encoding="utf-8"))
    compare(todo, named, js, rust, python, len(generic))


def final_text(text, suggestions):
    """The text with a check()'s suggestions applied (none is held on these paths)."""
    from nitpicky_model.edits import apply_edits
    return apply_edits(text, sorted(suggestions, key=lambda e: e["start"]))


def compare(todo_of, named, js, rust, python=(), base=0):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    failures = []
    for name in todo_of:
        got, want, todo = rust[name], js[name]["results"], todo_of[name]
        assert len(got) == len(want) == len(todo), f"{name}: {len(got)} Rust and {len(want)} JS results for {len(todo)} steps"
        if js[name]["failures"]:
            failures.append(f"{name}: the JS grammar threw {len(js[name]['failures'])} times, first: {js[name]['failures'][0][:300]}")
        for side, results in (("JS", want), ("Rust", got)):
            for p in expectations(named, results):
                print(f"  {name} {side}: {p}")
                if name in STRICT:
                    failures.append(f"{name} {side}: {p}")
        bad = [k for k in range(len(todo)) if got[k] != want[k]]
        checks = [w for w in want if "suggestions" in w]
        counts = [w for w in want if "count" in w]
        print(f"{name}: {len(todo) - len(bad)} of {len(todo)} steps identical ({len(checks)} checks with "
              f"{sum(len(w['suggestions']) for w in checks)} suggestions and {sum(w['partial'] for w in checks)} partial, "
              f"{len(counts)} counts); {sum(w['asked'] for w in want)} model calls in JS, {sum(g['asked'] for g in got)} in Rust; "
              f"{js[name]['seconds']:.0f} s in Chrome")
        for k in bad:
            print(f"  [{k}] {todo[k]['op']} {todo[k]['text'][:200]!r}\n     JS   {want[k]}\n     Rust {got[k]}")
        if name in STRICT and len(bad) > 0.01 * len(todo):
            failures.append(f"{name}: {len(bad)} of {len(todo)} steps differ (the bar is 1 in 100)")
        if name in ROOT:
            for side, results in (("JS", want), ("Rust", got)):
                made = [final_text(text, results[base + i]["suggestions"]) for i, (_, _, text, _) in enumerate(python)]
                off = [i for i, (_, _, _, ref) in enumerate(python) if made[i] != ref]
                print(f"{name}: {side} against the Python ship.{parity.TIER} CAP layer (sentence stage + CAP1): differ {len(off)} of {len(python)} final texts")
                for i in off[:25]:
                    print(f"  {python[i][0]}[{python[i][1]}] {python[i][2][:200]!r}\n     Python {python[i][3][:200]!r}\n     {side:<6} {made[i][:200]!r}")
                if name in STRICT and len(off) > 0.01 * len(python):
                    failures.append(f"{name}: {len(off)} of {len(python)} {side} texts differ from Python's (the bar is 1 in 100)")
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
