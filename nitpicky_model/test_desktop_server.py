"""End-to-end check: desktop/server's nitpicky-serve in front of a real llama-server and models, on port 8080.

uv run --extra models python -m nitpicky_model.test_desktop_server [--with-12b] [--state-dir DIR]

Needs llama-server on PATH, data/models/nitpicky-rewriter-1.7b.Q8_0.gguf and the grammar tagger folder data/onnx/browser2-heads (the
CLI's count_errors). If anything already listens on 127.0.0.1:8080 it stops and says so: that may be your own server.
Checks, in order: /models as the extension asks it lists the rewriter; writing-tools.js's exact rewrite request (built by Node from the
extension's own code, sent as background.js sends it) streams a non-empty rewrite through the gate, first chunk before the last; a web
Origin gets 403; /slots gets 404; the Rust engine's rewrite_with_model (engine-cli rewrite) through the gate takes 1 or 2 tries.
--with-12b (about 9 GB of RAM) also loads nitpicky-grammar-12b.Q4_K_M.gguf: engine-cli careful (check_careful) on the first 5
CWEB-tune sentences (the first may take 120 s, the 12B loading) plus ERRORS (so the comparison isn't only "no change"), the same
answers asked of the 12B directly and run through max.py's voice version must give the same text as Rust's suggestions, and the
median seconds per CWEB sentence after loading is printed.
"""
import argparse
import http.client
import json
import os
import queue
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESKTOP = ROOT / "desktop"
SERVE = DESKTOP / "target" / "release" / "nitpicky-serve.exe"
CLI = DESKTOP / "target" / "release" / "nitpicky-engine-cli.exe"
MODELS = ROOT / "data" / "models"
GRAMMAR_DIR = ROOT / "data" / "onnx" / "browser2-heads"
EXTENSION = ROOT / "extension" / "public"
CWEB = ROOT / "runs" / "llm-probe-gemma4-12b.cweb-tune.input.txt"
PORT = 8080
URL = f"http://127.0.0.1:{PORT}"
REWRITER = "nitpicky-rewriter-1.7b.Q8_0"
GRAMMAR = "nitpicky-grammar-12b.Q4_K_M"
# 30 words, one passage (under the rewriter's 90-word limit).
PASSAGE = ("The meeting went long because nobody had read the notes before, so we spent the first hour going over things that "
           "everyone should have known already, which was really frustrating.")
# Hand-made sentences with plain mistakes, and an open compound the hyphen filter keeps ("wood pigeon"), after the CWEB ones.
ERRORS = ["She dont like the apples and they was late for the meeting.", "We seen a wood pigeon in the garden yesterday morning."]
# What Chrome adds to an extension service worker's fetch to a host_permissions URL (the extension sets only Content-Type).
EXTENSION_HEADERS = {"Origin": "chrome-extension://test", "Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty",
                     "Accept": "*/*", "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0.0.0"}

# background.js's nitpicky-rewrite body: JSON.stringify({ ...rewriteRequest(text), model: model.id, stream: true }).
NODE = """
for (const f of ["ai-tells.js", "rules.js", "rules-new.js", "llm-engine.js", "writing-tools.js"]) require(process.argv[1] + "/" + f);
const [text, model] = [process.argv[2], process.argv[3]];
process.stdout.write(JSON.stringify({ ...globalThis.NitpickyTools.rewriteRequest(text), model, stream: true }));
"""


def env_with_cargo():
    return {**os.environ, "PATH": str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ["PATH"]}


def port_in_use(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def request(method, path, body=None, headers=None, timeout=120):
    """(status, headers, body bytes); one connection per request, as the gate wants."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, resp.getheaders(), data


class Serve:
    """nitpicky-serve as a child: its stdout lines on a queue, stopped with `quit` (or killed, which the Job Object follows)."""

    def __init__(self, config_path):
        self.proc = subprocess.Popen([str(SERVE), str(config_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8")
        self.lines = queue.Queue()
        threading.Thread(target=lambda: [self.lines.put(line.rstrip("\n")) for line in self.proc.stdout], daemon=True).start()
        self.states = {}

    def next_line(self, timeout):
        """The next stdout line as JSON; fails at once (with the exit code and stderr) if nitpicky-serve exits first."""
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=0.2)
                break
            except queue.Empty:
                code = self.proc.poll()
                assert code is None, f"nitpicky-serve exited with {code}: {self.proc.stderr.read().strip()}"
                if time.time() > deadline:
                    raise
        print("  serve:", line)
        found = json.loads(line)
        assert "error" not in found, found
        return found

    def wait_state(self, model, wanted, timeout):
        """Reads status lines until `model` is in one of `wanted` states."""
        deadline = time.time() + timeout
        while self.states.get(model) not in wanted:
            left = deadline - time.time()
            assert left > 0, f"{model} not {wanted} within {timeout} s: {self.states}"
            try:
                self.states = self.next_line(left)["models"] or {}  # null: llama-server busy for 5 s
            except queue.Empty:
                pass

    def quit(self):
        self.proc.stdin.write("quit\n")
        self.proc.stdin.flush()
        return self.proc.wait(timeout=30)

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def pid_running(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return f'"{pid}"' in out


def rewrite_stream():
    """The extension's rewrite through the gate: (text, first chunk's time, last chunk's time, request body)."""
    body = subprocess.run(["node", "-e", NODE, str(EXTENSION), PASSAGE, REWRITER], capture_output=True, check=True,
                          encoding="utf-8").stdout
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    conn.request("POST", "/completion", body=body.encode("utf-8"), headers={**EXTENSION_HEADERS, "Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, (resp.status, resp.read()[:300])
    assert not [h for h, _ in resp.getheaders() if h.lower().startswith("access-control-allow-")], resp.getheaders()
    text, times = "", []
    while line := resp.readline():
        line = line.decode("utf-8")
        if line.startswith("data: ") and "[DONE]" not in line:
            times.append(time.time())
            text += json.loads(line[6:]).get("content", "")
    conn.close()
    return text.strip(), times, body


def careful_check(tmp):
    """engine-cli careful on 5 CWEB-tune sentences, then the same answers asked of the 12B directly through max.py's voice version."""
    from .edits import apply_edits
    from .max import voice
    sentences = [t for t in CWEB.read_text(encoding="utf-8").split("\n") if t.strip()][:5] + ERRORS
    src, dst = tmp / "careful-texts.json", tmp / "careful-out.json"
    src.write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    t0 = time.time()
    subprocess.run([str(CLI), "careful", str(GRAMMAR_DIR), URL, str(src), str(dst)], check=True, timeout=900)
    print(f"  careful: {time.time() - t0:.1f} s for {len(sentences)} sentences")
    results = json.loads(dst.read_text(encoding="utf-8"))
    assert len(results) == len(sentences), results
    seconds = [r["seconds"] for r in results]
    print("  seconds per sentence:", [round(s, 2) for s in seconds])
    assert seconds[0] <= 120, f"the first sentence (with the 12B's load) took {seconds[0]:.1f} s"
    wrong = []
    for text, r in zip(sentences, results):
        # Server::grammar's request, as the engine sends it (no Origin).
        prompt = f"Fix grammatical errors in this sentence: {text}\nCorrected:"
        n_predict = max(64, len(text.encode("utf-16-le")) // 2)
        body = {"prompt": prompt, "temperature": 0, "top_k": 1, "repeat_penalty": 1.0, "n_predict": n_predict, "stop": ["\n"],
                "model": GRAMMAR, "stream": False}
        status, _, raw = request("POST", "/completion", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}, 300)
        assert status == 200, (status, raw[:300])
        answer = json.loads(raw)["content"]
        answer = " ".join(answer.strip().split("\n")[0].split()) or text  # max.py correct()'s answer line
        expected = voice(text, answer)
        got = " ".join(apply_edits(text, sorted(r["suggestions"], key=lambda e: e["start"])).split())
        print(f"  {text!r}\n    12B: {answer!r}\n    suggestions: {[(text[e['start']:e['end']], e['replacement']) for e in r['suggestions']]}")
        if got != expected:
            wrong.append((text, answer, expected, got))
    for text, answer, expected, got in wrong:
        print("MISMATCH", repr(text), "\n  12B   :", repr(answer), "\n  python:", repr(expected), "\n  rust  :", repr(got))
    assert not wrong, f"{len(wrong)} of {len(sentences)} sentences differ from max.py's voice version"
    assert any(r["suggestions"] for r in results), "no suggestion at all: the comparison only saw unchanged sentences"
    median = statistics.median(seconds[1:5])
    print(f"12B careful stage: median {median:.2f} s per sentence after loading (first, with the load: {seconds[0]:.1f} s)")
    return median


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--with-12b", action="store_true", help="also load the 12B (about 9 GB of RAM) and check the careful stage")
    ap.add_argument("--state-dir", help="nitpicky-serve's state_dir (default: a temporary folder)")
    args = ap.parse_args()
    if port_in_use(PORT):
        print(f"STOPPED: something already listens on 127.0.0.1:{PORT} (maybe your own llama-server). Free the port and run again.")
        sys.exit(1)
    assert shutil.which("llama-server"), "llama-server isn't on PATH"
    assert (MODELS / f"{REWRITER}.gguf").is_file(), f"{MODELS / REWRITER}.gguf is missing"
    if args.with_12b:
        assert (MODELS / f"{GRAMMAR}.gguf").is_file(), f"{MODELS / GRAMMAR}.gguf is missing"
    subprocess.run(["cargo", "build", "--release", "-p", "nitpicky-server", "-p", "nitpicky-engine-cli"], cwd=DESKTOP, env=env_with_cargo(),
                   check=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        state = Path(args.state_dir) if args.state_dir else tmp / "state"
        config = tmp / "config.json"
        config.write_text(json.dumps({"model_dir": str(MODELS), "state_dir": str(state), "port": PORT, "grammar_12b": args.with_12b, "rewriter": "1.7b"}),
                          encoding="utf-8")
        serve = Serve(config)
        try:
            ready = serve.next_line(60)
            assert ready["mode"] == "managed" and ready["port"] == PORT and isinstance(ready["llama_server_pid"], int), ready
            pid = ready["llama_server_pid"]
            serve.wait_state(REWRITER, ("loaded",), 120)
            if args.with_12b:
                assert serve.states.get(GRAMMAR) == "unloaded", serve.states  # loaded on its first use, not at start
            print("ok: nitpicky-serve ready, rewriter loaded")

            status, headers, data = request("GET", "/models", headers=EXTENSION_HEADERS)
            assert status == 200, (status, data[:300])
            ids = [m["id"] for m in json.loads(data)["data"]]
            assert REWRITER in ids, data[:300]
            assert not [h for h, _ in headers if h.lower().startswith("access-control-allow-")], headers
            # The gate keeps only id, object, source and status.value: no paths (user name, install folder) and no private ports.
            assert b"C:\\\\" not in data and b"C:/" not in data and b'"args"' not in data and b'"preset":' not in data, data[:500]
            print("ok: /models with Origin chrome-extension://test lists", ids, "(no paths or args)")

            text, times, body = rewrite_stream()
            print("  request:", body)
            print("  rewrite:", repr(text))
            assert text, "empty rewrite"
            assert len(times) > 1 and times[0] < times[-1], times
            print(f"ok: streamed rewrite, {len(times)} chunks, first {times[-1] - times[0]:.2f} s before the last")

            for method, path in (("GET", "/models"), ("POST", "/completion")):
                status, _, data = request(method, path, body=b"{}" if method == "POST" else None, headers={"Origin": "https://example.com"})
                assert status == 403, (method, path, status, data)
            print("ok: Origin https://example.com gets 403 (GET /models, POST /completion)")
            status, _, data = request("GET", "/slots", headers=EXTENSION_HEADERS)
            assert status == 404, (status, data)
            print("ok: /slots gets 404")

            src, dst = tmp / "passage.txt", tmp / "rewrite.json"
            src.write_text(PASSAGE, encoding="utf-8")
            subprocess.run([str(CLI), "rewrite", URL, str(src), str(dst), "--grammar", str(GRAMMAR_DIR)], check=True, timeout=600)
            out = json.loads(dst.read_text(encoding="utf-8"))
            print("  engine rewrite:", out)
            assert out["tries"] in (1, 2) and out["text"].strip(), out
            print(f"ok: engine-cli rewrite through the gate, {out['tries']} tries")

            if args.with_12b:
                careful_check(tmp)
                print("ok: careful stage equals max.py's voice version on this GGUF's own answers")

            code = serve.quit()
            assert code == 0, f"nitpicky-serve exited with {code}"
            assert not pid_running(pid), f"llama-server {pid} still running after quit"
            assert not port_in_use(PORT), f"port {PORT} still taken after quit"
            print("ok: quit stops nitpicky-serve and llama-server, port free")
        finally:
            serve.kill()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
