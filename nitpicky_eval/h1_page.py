"""A local page for judging the blind pairs (runs/h1-pairs.json), and the score once the answers are saved.

uv run --no-sync python -m nitpicky_eval.h1_page          -> runs/h1-judge.html (open it in a browser; nothing is uploaded)
uv run --no-sync python -m nitpicky_eval.h1_page score <answers.json>   (the file the page's Save button downloads)
uv run --no-sync python -m nitpicky_eval.h1_page for-ai   -> runs/h1-for-ai.txt, runs/h1-for-ai-swapped.txt (paste into an AI)
uv run --no-sync python -m nitpicky_eval.h1_page reply <reply.txt> [--swapped]   (an AI's answers, pasted into a text file)
"""
import json
import sys
from collections import Counter
from pathlib import Path

PAGE = """<!doctype html><meta charset="utf-8"><title>Which still sounds like the writer?</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--card:#fff;--line:#e4e1d8;--accent:#3b5bdb}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1c;--line:#34332e;--accent:#8ea2ff}}
body{background:var(--bg);color:var(--fg);font:17px/1.55 Georgia,serif;max-width:760px;margin:0 auto;padding:24px 16px}
h1{font:600 20px system-ui,sans-serif}.muted{color:var(--muted);font:14px system-ui,sans-serif}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.label{font:600 13px system-ui,sans-serif;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
button{font:15px system-ui,sans-serif;padding:10px 16px;margin:6px 8px 0 0;border-radius:8px;border:1px solid var(--line);
background:var(--card);color:var(--fg);cursor:pointer}button:hover{border-color:var(--accent)}
.bar{font:14px system-ui,sans-serif;margin:8px 0}
</style>
<h1>Which version still sounds like the writer?</h1>
<p class="muted">Read the original, then the two corrected versions. Pick the one that keeps the writer's own voice better
(both may fix the errors). Your answers stay in this browser; press Save at the end to download them.</p>
<div class="bar" id="progress"></div>
<div id="item"></div>
<script>
const PAIRS = __PAIRS__;
let answers = {};
try { answers = JSON.parse(localStorage.getItem("h1-answers") || "{}"); } catch {}
const save = () => { try { localStorage.setItem("h1-answers", JSON.stringify(answers)); } catch {} };
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
function show() {
  const next = PAIRS.find((p) => !(p.id in answers));
  document.getElementById("progress").textContent = `${Object.keys(answers).length} of ${PAIRS.length} judged`;
  const box = document.getElementById("item");
  if (!next) {
    box.innerHTML = `<div class="card">All done.<br><button id="dl">Save answers</button><button id="undo">Undo last</button></div>`;
    document.getElementById("dl").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 1)], { type: "application/json" }));
      a.download = "h1-answers.json"; a.click();
    };
  } else {
    box.innerHTML = `<div class="card"><div class="label">Original</div>${esc(next.original)}</div>
      <div class="card"><div class="label">A</div>${esc(next.A)}</div><div class="card"><div class="label">B</div>${esc(next.B)}</div>
      <button data-v="A">A sounds more like the writer</button><button data-v="B">B sounds more like the writer</button>
      <button data-v="same">No difference</button><button id="undo">Undo last</button>`;
    box.querySelectorAll("button[data-v]").forEach((b) => b.onclick = () => { answers[next.id] = b.dataset.v; save(); show(); });
  }
  const undo = document.getElementById("undo");
  if (undo) undo.onclick = () => { const ids = Object.keys(answers); if (ids.length) { delete answers[ids[ids.length - 1]]; save(); show(); } };
}
show();
</script>"""


def build():
    pairs = json.loads(Path("runs/h1-pairs.json").read_text(encoding="utf-8"))
    Path("runs/h1-judge.html").write_text(PAGE.replace("__PAIRS__", json.dumps(pairs, ensure_ascii=False)), encoding="utf-8")
    print(f"runs/h1-judge.html: {len(pairs)} pairs; open it in a browser")


def tally(answers, key):
    """{comparison: Counter(voice / other / same)} from {id: 'A'|'B'|'same'} and the key {id: {'A': version, 'B': version}}."""
    out = {}
    for i, choice in answers.items():
        sides = key[str(i)]
        other = sides["A"] if sides["B"] == "voice" else sides["B"]
        out.setdefault(f"voice vs {other}", Counter())["same" if choice == "same" else "voice" if sides[choice] == "voice" else other] += 1
    return out


def score(path):
    key = json.loads(Path("runs/h1-key.json").read_text(encoding="utf-8"))
    for name, c in tally(json.loads(Path(path).read_text(encoding="utf-8")), key).items():
        print(f"{name}: {dict(c)} of {sum(c.values())}")


INSTRUCTIONS = """You are judging writing corrections. For each item below there is an ORIGINAL passage written by a learner of English,
and two corrected versions, A and B. Both may fix the mistakes. Decide which version still sounds more like the original writer:
their own words, their sentence structure and their tone, rather than someone else's rewrite. Do not reward extra polish.

Answer with one line per item, in exactly this form and nothing else:
<id>: A
<id>: B
<id>: same
(use 'same' only if you truly see no difference in how much of the writer's voice is kept)
"""


def for_ai():
    """Two paste-ready files: the pairs as shown on the page, and the same with A and B swapped (cancels position bias)."""
    pairs = json.loads(Path("runs/h1-pairs.json").read_text(encoding="utf-8"))
    for name, swap in (("runs/h1-for-ai.txt", False), ("runs/h1-for-ai-swapped.txt", True)):
        body = [INSTRUCTIONS]
        for p in pairs:
            a, b = (p["B"], p["A"]) if swap else (p["A"], p["B"])
            body.append(f"--- item {p['id']} ---\nORIGINAL: {p['original']}\nA: {a}\nB: {b}\n")
        Path(name).write_text("\n".join(body), encoding="utf-8")
    print("runs/h1-for-ai.txt and runs/h1-for-ai-swapped.txt written (no key inside)")


def read_reply(text, swapped=False):
    """{id: 'A'|'B'|'same'} from an AI's reply ('12: A' lines), in the page's A/B terms (a swapped file's answers are flipped back)."""
    import re
    flip = {"A": "B", "B": "A", "same": "same"}
    out = {}
    for m in re.finditer(r"(?m)^\W*(\d+)\W*[:\-]\s*(A|B|same)\b", text, flags=re.I):
        choice = {"a": "A", "b": "B"}.get(m.group(2).lower(), "same")
        out[m.group(1)] = flip[choice] if swapped else choice
    return out


def score_reply(path, swapped=False):
    key = json.loads(Path("runs/h1-key.json").read_text(encoding="utf-8"))
    answers = read_reply(Path(path).read_text(encoding="utf-8"), swapped)
    print(f"{path}: {len(answers)} of {len(key)} items answered")
    for name, c in tally(answers, key).items():
        print(f"  {name}: {dict(c)} of {sum(c.values())}")


def test():
    assert read_reply("1: A\n 2 - b\n3: same\nnoise\n") == {"1": "A", "2": "B", "3": "same"}
    assert read_reply("1: A\n2: B", swapped=True) == {"1": "B", "2": "A"}
    key = {"1": {"A": "voice", "B": "polished"}, "2": {"A": "max", "B": "voice"}, "3": {"A": "polished", "B": "voice"}}
    got = tally({"1": "A", "2": "A", "3": "same"}, key)
    assert got == {"voice vs polished": Counter({"voice": 1, "same": 1}), "voice vs max": Counter({"max": 1})}, got
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    {"score": lambda: score(sys.argv[2]), "test": test, "for-ai": for_ai,
     "reply": lambda: score_reply(sys.argv[2], "--swapped" in sys.argv)}.get(sys.argv[1] if len(sys.argv) > 1 else "", build)()
