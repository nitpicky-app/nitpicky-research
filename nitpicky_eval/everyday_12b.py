"""The 12B (Q4_K_M GGUF) on everyday dev as the desktop serves it, alone and with Standard.

run: llama-server with the desktop's 12B preset (supervisor.rs preset_ini: --device none, one slot, 4096 context, 12 threads,
ngram-simple lookup 2/16), the engine CLI's `careful` op (Checker::check_careful, the /nitpicky/careful path: the engine's sentences,
the prompt, voice_12b_edits) asking it through a recording proxy, so every sentence's raw answer is kept too. The jobs are the dev
texts, then the sentences of Standard's changed dev outputs not already asked (for "Standard, then the 12B on its result"). Port 8080 is never used.
score: from the saved answers ($0), the 12B raw, each voice filter alone, all of them (= careful), and Standard combined with each
(a: the 12B on Standard's result; b: Standard plus the 12B's real-word and missing-word edits where Standard made none; c: Standard
plus every 12B edit where Standard made none). Fiction, casual, BEA dev and CoNLL come from the probe's saved outputs (the HF model
the GGUF was made from, runs/llm-probe-gemma4-12b.*.txt; L1) and the Standard tier recomputed as everyday_t6 'ref' does.

uv run --no-sync python -m nitpicky_eval.everyday_12b run 0 30      (jobs 0-29; one slice per call, each under 9 minutes)
uv run --extra models python -m nitpicky_eval.everyday_12b score    -> runs/everyday-12b.json
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .baselines import free_port
from .everyday import MODELS, STANDARD, apply, norm, score as everyday_score

GGUF = "data/models/nitpicky-grammar-12b.Q4_K_M.gguf"
DEV = Path("data/everyday/dev.jsonl")
STD = Path("runs/everyday-cli.dev.json")  # the shipped Standard tier on dev (44.94; = the Python tier)
CLI = Path("desktop/target/release/nitpicky-engine-cli.exe")
FLAGS = ["--device", "none", "--parallel", "1", "-c", "4096", "-t", "12",
         "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "16"]
PROMPT = re.compile(r"^Fix grammatical errors in this sentence: (.*)\nCorrected:$", re.S)


def rows():
    return [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines()]


def jobs():
    std = json.loads(STD.read_text(encoding="utf-8"))["outputs"]
    rs = rows()
    from .everyday_diagnose import sentences
    texts = [r["text"] for r in rs]
    asked = {s for parts in sentences(texts) for _, s in parts}
    changed = [std[r["id"]] for r in rs if std[r["id"]] != r["text"]]
    # then each sentence of Standard's changed outputs that the dev texts didn't already ask, on its own
    return texts + list(dict.fromkeys(s for parts in sentences(changed) for _, s in parts if s not in asked))


def proxy(upstream, answers):
    """A local HTTP proxy to llama-server that keeps {sentence: raw answer} of every /completion."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def forward(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            req = urllib.request.Request(upstream + self.path, body or None, {"Content-Type": "application/json"}, method=self.command)
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    code, data = r.status, r.read()
            except urllib.error.HTTPError as e:
                code, data = e.code, e.read()
            if self.path == "/completion" and code == 200:
                m = PROMPT.match(json.loads(body)["prompt"])
                answers[m[1]] = json.loads(data)["content"]
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = forward

    server = ThreadingHTTPServer(("127.0.0.1", free_port()), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run(lo, hi, all_texts=None, out="runs/everyday-12b"):
    lo, hi = int(lo), int(hi)
    texts = (all_texts if all_texts is not None else jobs())[lo:hi]
    port = free_port()
    assert port != 8080
    llama = subprocess.Popen([shutil.which("llama-server"), "-m", GGUF, "--port", str(port), "--alias", "nitpicky-grammar-12b.Q4_K_M",
                              *FLAGS], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    answers, prox = {}, None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                break
            except OSError:
                assert llama.poll() is None, f"llama-server exited with {llama.returncode}"
                time.sleep(1)
        prox = proxy(f"http://127.0.0.1:{port}", answers)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "grammar").mkdir()
            for dst, src in STANDARD.items():  # Checker needs a grammar folder; check_careful only asks the 12B
                shutil.copy(MODELS / src, tmp / "grammar" / dst)
            (tmp / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
            t0 = time.time()
            subprocess.run([str(CLI), "careful", str(tmp / "grammar"), f"http://127.0.0.1:{prox.server_address[1]}",
                            str(tmp / "texts.json"), str(tmp / "out.json")], check=True, timeout=540)
            results = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
            wall = time.time() - t0
    finally:
        llama.kill()
        llama.wait()
        if prox:
            prox.shutdown()
    Path(f"{out}.{lo}-{hi}.json").write_text(json.dumps(
        {"range": [lo, hi], "texts": texts, "results": results, "answers": answers, "seconds": wall}), encoding="utf-8")
    secs = [r["seconds"] for r in results]
    print(f"jobs {lo}-{hi}: {len(answers)} sentences asked in {wall:.0f} s ({wall / max(1, len(answers)):.2f} s a sentence; "
          f"slowest text {max(secs):.1f} s)")


# --- scoring, from saved answers

def first_line(answer):
    """max.py correct()'s answer line, as Server::grammar takes it."""
    return " ".join(answer.strip().split("\n")[0].split())


def filtered(src, hyp, cap=True, tells=True, formal=True, swaps=True, hyphen=True):
    """The 12B's answer through the chosen voice filters (all on = max.voice, the careful path)."""
    from rapidfuzz.distance import Levenshtein
    from nitpicky_model.edits import MAX_SHARE, MIN_ALLOWED, apply_edits, formalizes, span_edits, swaps_words, without_hyphen_joins
    from nitpicky_eval.voice import added_tells
    from nitpicky_model.rules_new import respelled
    hyp = hyp.strip()
    s, h = re.sub(r"\s+", " ", src), re.sub(r"\s+", " ", hyp)
    if cap and Levenshtein.distance(s, h) > max(MIN_ALLOWED, MAX_SHARE * len(s)):
        return src
    def inserted(o, n):  # swaps="insert": an edit that only adds one or two words keeps its words in order ("don't" -> "don't want")
        a, b = o.split(), n.split()
        it = iter(b)
        return 0 < len(b) - len(a) <= 2 and all(w in it for w in a)
    swapped = lambda o, n: swaps_words(o, n) and not (swaps == "insert" and inserted(o, n))
    # A respelling of a mangled word ("mc donalds" -> "McDonald's") is no formalizing or swap, as in edits.suggestions (rules_new.respelled)
    drop = lambda o, n: (tells and added_tells(o, n)) or (not respelled(o, n) and ((formal and formalizes(o, n)) or (swaps and swapped(o, n))))
    out = apply_edits(src, [e for e in span_edits(src, hyp, keep_spacing=True) if not drop(src[e["start"]:e["end"]], e["replacement"])])
    return without_hyphen_joins(src, out) if hyphen else out


FILTERS = ("cap", "tells", "formal", "swaps", "hyphen")
# "careful, inserts kept": all filters, but the word-swap filter lets an added word or two through (tuned after seeing one item's
# "want" dropped by it: a dev-informed variant, not the served path).
CONFIGS = {"raw": None, **{f"{f} only": {g: g == f for g in FILTERS} for f in FILTERS}, "careful (all filters)": {},
           "careful, inserts kept": {"swaps": "insert"}}
COMBINED = ("raw", "careful (all filters)", "careful, inserts kept")


def per_text(text, parts, answers, cfg):
    """The text with each of its sentences replaced by the 12B config's version of it (sentences it didn't ask stay)."""
    out, cursor = [], 0
    for start, sent in parts:
        out.append(text[cursor:start])
        a = answers.get(sent)
        new = sent if a is None else (first_line(a) or sent)
        out.append(new if cfg is None else filtered(sent, new, **cfg))
        cursor = start + len(sent)
    return "".join(out) + text[cursor:]


def merged(src, std, other, keep=lambda src, e: True):
    """Standard's output plus the other system's edits (on src) that touch no Standard edit and pass `keep`."""
    from nitpicky_model.edits import apply_edits, span_edits
    mine = span_edits(src, std)
    extra = [e for e in span_edits(src, other) if keep(src, e) and not any(e["start"] < m["end"] and m["start"] < e["end"] for m in mine)]
    return apply_edits(src, sorted(mine + extra, key=lambda e: e["start"]))


def routed(src, e):
    from nitpicky_model.edits import apply_edits
    from .everyday import kind
    return kind(src, apply_edits(src, [e])) in ("realword", "missing")


def combos(src, std, alone, after):
    """{(a), (b), (c)} for one text: after = the 12B config on Standard's output (None where it wasn't run)."""
    return {"a": after, "b": merged(src, std, alone, routed), "c": merged(src, std, alone)}


def bench_sets():
    """Fiction (voice), casual, BEA dev, CoNLL: inputs, the Standard tier's outputs, the probe's raw outputs (same order)."""
    from . import b1
    from . import everyday_t6 as t6
    from . import everyday_flags as ef
    from .__main__ import read_lines
    main = t6.setup("ref")
    n = ef.load_labels()
    out = {}
    for bench in ("voice", "casual", "bea19-dev", "conll14"):
        inputs = read_lines(Path(f"runs/{main}.{bench}.filtered.input.txt"))
        probe_in = read_lines(Path(f"runs/llm-probe-gemma4-12b.{bench}.input.txt"))
        assert [norm(s) for s in probe_in] == [norm(s) for s in inputs], bench
        out[bench] = (inputs, b1.tier_with(main, bench, inputs), read_lines(Path(f"runs/llm-probe-gemma4-12b.{bench}.txt")))
    ef.save_labels(n)
    return out


def bench_score(bench, inputs, outs, memo, full=False):
    from .baselines import BENCHMARKS
    from .grammar import read_m2, score
    from .sweep import m2_block
    from .voice import only_added_commas
    if bench in ("voice", "casual"):
        return sum(norm(o) != norm(s) and not only_added_commas(s.split(), o.split()) for s, o in zip(inputs, outs)) / len(inputs) * 100
    srcs, _ = read_m2(BENCHMARKS[bench])
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
    got = score(fh.name, BENCHMARKS[bench])
    return got if full else got["f0.5"] * 100  # full: ERRANT's whole answer (tp, fp, fn, precision, recall, f0.5; fractions)


def score_all(only=None):
    """only='dev': everyday dev only, no benchmarks (a quick look)."""
    from .everyday_diagnose import sentences
    rs, std = rows(), json.loads(STD.read_text(encoding="utf-8"))["outputs"]
    answers, results, texts, seconds = {}, {}, [], 0.0
    for f in sorted(Path("runs").glob("everyday-12b.*-*.json"), key=lambda p: json.loads(p.read_text(encoding="utf-8"))["range"][0]):
        got = json.loads(f.read_text(encoding="utf-8"))
        assert got["range"][0] == len(texts), f"{f} starts at {got['range'][0]}, not {len(texts)}"
        texts += got["texts"]
        answers.update(got["answers"])
        results.update({t: r for t, r in zip(got["texts"], got["results"])})
        seconds += got["seconds"]
    assert texts == jobs(), f"{len(texts)} of {len(jobs())} jobs done"
    every = list(dict.fromkeys(texts + list(std.values())))
    parts = dict(zip(every, sentences(every)))
    served = {r["id"]: apply(r["text"], results[r["text"]]["suggestions"]) for r in rs}
    systems = {"Standard (shipped)": ({r["id"]: std[r["id"]] for r in rs}, ("std",))}
    for name, cfg in CONFIGS.items():
        alone = {r["id"]: per_text(r["text"], parts[r["text"]], answers, cfg) for r in rs}
        after = {r["id"]: per_text(std[r["id"]], parts[std[r["id"]]], answers, cfg) for r in rs}
        systems[f"12B {name}"] = (alone, ("alone", cfg))
        if name in COMBINED:
            for k in "abc":
                systems[f"Standard + 12B {name} ({k})"] = (
                    {r["id"]: combos(r["text"], std[r["id"]], alone[r["id"]], after[r["id"]])[k] for r in rs}, ("combo", cfg, k))
    same = sum(norm(served[i]) == norm(systems["12B careful (all filters)"][0][i]) for i in served)
    systems["12B careful, as the CLI served it"] = (served, ("served",))
    owner_ids = [r["id"] for r in rs if r["source"] == "owner"]
    report = {"served_vs_recomputed_same": same, "n": len(rs), "sentences_asked": len(answers), "seconds": seconds,
              "seconds_per_sentence": seconds / len(answers), "systems": {}}
    # Fiction, casual, BEA dev, CoNLL from saved outputs (the probe for the 12B; (a) needs new 12B runs there, so it isn't scored).
    memo, benches = {}, ({} if only == "dev" else bench_sets())
    version = lambda cfg, s, p: first_line(p) if cfg is None else filtered(s, first_line(p) or s, **cfg)
    for name, (outs, spec) in systems.items():
        b = {}
        for bench, (inputs, tier, probe) in benches.items():
            if spec[0] == "std":
                o = tier
            elif spec[0] == "alone":
                o = [version(spec[1], s, p) for s, p in zip(inputs, probe)]
            elif spec[0] == "combo" and spec[2] != "a":
                o = [combos(s, t, version(spec[1], s, p), None)[spec[2]] for s, t, p in zip(inputs, tier, probe)]
            else:
                continue
            b[bench] = bench_score(bench, inputs, o, memo)
        styles = {}
        for r in rs:
            if r.get("style"):
                styles.setdefault(r["style"], []).append(norm(outs[r["id"]]) != norm(r["text"]))
        report["systems"][name] = {"score": everyday_score(outs, rs), "owner": {i: outs[i] for i in owner_ids}, "bench": b,
                                   "twin_alarms_by_style": {k: 100 * sum(v) / len(v) for k, v in styles.items()}}
        print(name, {k: round(v, 2) for k, v in b.items()}, flush=True)
    Path("runs/everyday-12b.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    table(report)


def table(report):
    print(f"careful as served = recomputed on {report['served_vs_recomputed_same']}/{report['n']} texts; "
          f"{report['sentences_asked']} sentences, {report['seconds_per_sentence']:.2f} s a sentence")
    print("config | dev | real-word | missing | run-on | spelling | capital | false alarms | fiction % | casual % | BEA | CoNLL")
    for name, v in report["systems"].items():
        s, b, k = v["score"], v.get("bench", {}), v["score"]["kinds"]
        f = lambda x: f"{b[x]:.2f}" if x in b else "-"
        print(f"{name} | {s['score']:.2f} | {k['realword']['fixed']:.1f} | {k['missing']['fixed']:.1f} | {k['runon']['fixed']:.1f} | "
              f"{k['spelling']['fixed']:.1f} | {k['capital']['fixed']:.1f} | {s['false_alarm']:.1f} | {f('voice')} | {f('casual')} | "
              f"{f('bea19-dev')} | {f('conll14')}")


def selftest():
    assert first_line("  The cat sat.\nmore") == "The cat sat."
    assert filtered("He go home.", "He goes home.") == "He goes home."
    assert filtered("wood pigeon flew.", "wood-pigeon flew.") == "wood pigeon flew."
    assert filtered("wood pigeon flew.", "wood-pigeon flew.", hyphen=False) == "wood-pigeon flew."
    assert filtered("I can't go.", "I cannot go.") == "I can't go." and filtered("I can't go.", "I cannot go.", formal=False) == "I cannot go."
    assert per_text("Hi there. How are you dong?", [(0, "Hi there."), (10, "How are you dong?")], {"How are you dong?": " How are you doing?\n"}, None) \
        == "Hi there. How are you doing?"
    assert merged("He go to scool.", "He goes to scool.", "He go to school.") == "He goes to school."
    assert merged("He go to scool.", "He goes to scool.", "He went to scool.") == "He goes to scool."  # same span: Standard's
    assert merged("We don't our model.", "We don't our model.", "We don't want our model.", routed) == "We don't want our model."
    assert merged("Are you dong?", "Are you dong?", "Are you doing?", routed) == "Are you doing?"
    assert filtered("We don't our model.", "We don't want our model.") == "We don't our model."
    assert filtered("We don't our model.", "We don't want our model.", swaps="insert") == "We don't want our model."
    assert filtered("I like the cat.", "I love the cat.", swaps="insert") == "I like the cat."
    assert merged("I like teh cat.", "I like teh cat.", "I like the cat.", routed) == "I like teh cat."  # spelling: not routed
    print("selftest ok")


if __name__ == "__main__":
    {"run": run, "score": score_all, "selftest": selftest, "table": lambda: table(json.loads(Path("runs/everyday-12b.json").read_text()))}[sys.argv[1]](*sys.argv[2:])
