"""The desktop's 12B careful stage must give what max.py's voice version gives: the 12B's answer through suggestions() and
without_hyphen_joins() (desktop/engine/src/edits.rs voice_12b against nitpicky_model.max.voice), on every saved 12B answer.

uv run --extra models python -m nitpicky_model.test_voice12b_parity [--arm fp32|fp16] [--n N]

The Rust `careful` op (Checker::check_careful: the 12B's sentence answers, then the text
stage, MLM and CAP1 without MC8 as consolidate.setup("12b")) on N seeded everyday dev texts, held to runs/ship.12b.dev.json (`ship build 12b`: the
saved 12B answers, runs/everyday-12b.*-*.json, through the voice filters, then the MLM and CAP1). The 12B NEVER runs here: llama-server is
replaced by a stand-in on a free port (never 8080) that answers each prompt from the saved answers (a sentence without one comes back unchanged,
as in the reference). The reference includes the spelling layer (Python's "12b" tier merges the voice text with Standard's spelling, desktop Checker::merge_careful). The
folder is Standard's (data/onnx/se2-heads: SE2 for the MLM's keep reads, spelling data, MLM graphs); fp32 is gated at 1 in 100, fp16 reported.

Pairs: each input line of runs/llm-probe-gemma4-12b.{cweb-tune,casual,conll14,bea19-dev} with its answer from .progress.jsonl, the
answer cleaned as max.py's correct() cleans it (first line, whitespace collapsed, the input if empty), plus EXTRA's accented cases.
NITPICKY_DATA_ROOT names the checkout whose git-ignored runs/ hold them; it defaults to the current folder.
"""
import json
import os
import random
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import rust_engine
from .edits import apply_edits, suggestions
from .max import voice

SETS = ("cweb-tune", "casual", "conll14", "bea19-dev")
# Where Python's Unicode \b (max.py) and the JS's ASCII one disagree: a contraction, a casual word or a tell against an accented letter.
EXTRA = [("Chloé'd like it.", "Chloé would like it."), ("Zoë'll come too.", "Zoë will come too."),
         ("I said okã then left.", "I said oka then left."), ("We use Ïleverage here.", "We use leverage here.")]


def pairs():
    root = Path(os.environ.get("NITPICKY_DATA_ROOT", "."))
    out = []
    for name in SETS:
        progress, inputs = (root / f"runs/llm-probe-gemma4-12b.{name}.{x}" for x in ("progress.jsonl", "input.txt"))
        if not (progress.exists() and inputs.exists()):
            print(f"{name}: missing, skipped")
            continue
        texts = inputs.read_text(encoding="utf-8").split("\n")
        answers = {r["i"]: r["out"] for r in map(json.loads, progress.read_text(encoding="utf-8").splitlines()) if r}
        print(f"{name}: {len(answers)} answers for {len([t for t in texts if t])} input lines")
        for i in sorted(answers):
            text = texts[i]
            out.append((text, " ".join(answers[i].strip().split("\n")[0].split()) or text))  # max.py correct()'s answer line
    return out


def stand_in(answers):
    """A llama-server stand-in on a free port (not 8080): /models lists one grammar model, /completion answers the saved raw answer to the
    prompt's sentence (the sentence itself when none is saved). Returns (server, number of prompts asked)."""
    from nitpicky_eval.baselines import free_port
    prompt, asked = re.compile(r"^Fix grammatical errors in this sentence: (.*)\nCorrected:$", re.S), []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"data": [{"id": "nitpicky-grammar-12b-stand-in", "source": "local"}]})

        def do_POST(self):
            sentence = prompt.match(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"])[1]
            asked.append(sentence)
            self.reply({"content": answers.get(sentence, sentence)})

    port = free_port()
    assert port != 8080
    server = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, asked


def careful_stage(arm, n):
    """The `careful` op on n seeded dev texts against runs/ship.12b.dev.json; the failures (fp32 only)."""
    from nitpicky_eval import everyday_layers as el
    from . import dialect, test_mlm_parity as mp
    from .edits import apply_edits
    texts, final = mp.read("runs/everyday-tags.dev.se2.json")["texts"], mp.read("runs/ship.12b.dev.json")
    final = [dialect.fix(t, "us") for t in final]  # the engine writes US spellings by default (fb82491); the reference has no dialect pass
    assert len(texts) == len(final)
    pick = sorted(random.Random(11).sample(range(len(texts)), min(n, len(texts))) if n else range(len(texts)))
    server, asked = stand_in(el.answers_of("everyday-12b.*-*.json"))
    try:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            folder = mp.layout(tmp, arm)
            (tmp / "texts.json").write_text(json.dumps([texts[k] for k in pick]), encoding="utf-8")
            rust_engine.run("careful", str(folder), f"http://127.0.0.1:{server.server_address[1]}", str(tmp / "texts.json"), str(tmp / "out.json"))
            got = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
    finally:
        server.shutdown()
    made = {k: apply_edits(texts[k], sorted(r["suggestions"], key=lambda e: e["start"])) for k, r in zip(pick, got)}
    off = [k for k in pick if made[k] != final[k]]
    print(f"{arm}: careful stage on {len(pick)} dev texts ({len(asked)} stand-in answers) against the ship.12b reference: differ {len(off)} of {len(pick)}; "
          f"{sum(final[k] != texts[k] for k in pick)} changed in Python, {sum(made[k] != texts[k] for k in pick)} in Rust; "
          f"{sum(r['seconds'] for r in got) / len(got):.2f} s a text")
    for k in off[:10]:
        print(f"  [{k}] {texts[k][:200]!r}\n     Python {final[k][:200]!r}\n     Rust   {made[k][:200]!r}")
    return [f"{arm}: {len(off)} of {len(pick)} careful-stage final texts differ from the ship.12b reference (the bar is 1 in 100)"] if arm == "fp32" and len(off) > 0.01 * len(pick) else []


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    given = pairs() + EXTRA
    expected = [voice(t, o) for t, o in given]
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "pairs.json"), Path(d, "out.json")
        src.write_text(json.dumps(given, ensure_ascii=False), encoding="utf-8")
        rust_engine.run("voice12b", str(src), str(dst))
        got = json.loads(dst.read_text(encoding="utf-8"))
    assert len(got) == len(given), (len(got), len(given))
    wrong = [(p, e, g) for p, e, g in zip(given, expected, got) if e != g]
    for (t, o), e, g in wrong[:8]:
        print(repr(t), "\n  answer:", repr(o), "\n  python:", repr(e), "\n  rust  :", repr(g))
    joins = sum(e != " ".join(apply_edits(t, suggestions(t, o)).split()) for (t, o), e in zip(given, expected))
    print(f"{len(given) - len(wrong)} of {len(given)} pairs identical; the hyphen filter changed {joins}")
    assert not wrong, f"{len(wrong)} of {len(given)} pairs differ"
    assert joins, "no hyphen join was dropped: the test doesn't cover without_hyphen_joins"
    args = sys.argv[1:]
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default  # noqa: E731
    failures = []
    for arm in [opt("--arm", None)] if "--arm" in args else ["fp32", "fp16"]:
        failures += careful_stage(arm, int(opt("--n", 300)))
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
