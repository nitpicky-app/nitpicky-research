"""A blind test. 30 test passages, each with three rewrites in a hidden order: our default student (RW2b),
Smaug (the teacher), and untrained Qwen3-1.7B. Pick the one that reads more clearly while still saying the same thing in the writer's
own voice, or "none is good". Only passages where all three really rewrote (>= 10% of words changed) are used: a copy isn't a rewrite.
Every model sits in every slot equally often (the six orders in turn), so no slot wins by habit.

uv run --no-sync python -m nitpicky_eval.rw4_page                 -> runs/rw4-judge.html (open in a browser; nothing is uploaded)
uv run --no-sync python -m nitpicky_eval.rw4_page score <answers.json>
uv run --no-sync python -m nitpicky_eval.rw4_page for-ai          -> runs/rw4-for-ai.txt, runs/rw4-for-ai-rotated.txt (paste into an AI)
uv run --no-sync python -m nitpicky_eval.rw4_page reply <reply.txt> [--rotated]
"""
import json
import random
import re
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

MODELS = {"student": "rw2b-x6", "smaug": "smaug", "qwen": "qwen3-1.7b"}  # runs/<name>.rewrite.progress.jsonl
ITEMS, KEY = Path("runs/rw4-items.json"), Path("runs/rw4-key.json")
ORDERS = list(permutations(MODELS))

PAGE = """<!doctype html><meta charset="utf-8"><title>Which rewrite is best?</title>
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
<h1>Which rewrite is best?</h1>
<p class="muted">Read the original, then three rewrites of it. Pick the one that reads more clearly while still saying the same thing,
in the writer's own voice. If none of them is better than the original, pick "None is good". Your answers stay in this browser;
press Save at the end to download them.</p>
<div class="bar" id="progress"></div>
<div id="item"></div>
<script>
const ITEMS = __ITEMS__;
let answers = {};
try { answers = JSON.parse(localStorage.getItem("rw4-answers") || "{}"); } catch {}
const save = () => { try { localStorage.setItem("rw4-answers", JSON.stringify(answers)); } catch {} };
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
function show() {
  const next = ITEMS.find((p) => !(p.id in answers));
  document.getElementById("progress").textContent = `${Object.keys(answers).length} of ${ITEMS.length} judged`;
  const box = document.getElementById("item");
  if (!next) {
    box.innerHTML = `<div class="card">All done.<br><button id="dl">Save answers</button><button id="undo">Undo last</button></div>`;
    document.getElementById("dl").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 1)], { type: "application/json" }));
      a.download = "rw4-answers.json"; a.click();
    };
  } else {
    box.innerHTML = `<div class="card"><div class="label">Original</div>${esc(next.original)}</div>` +
      ["1", "2", "3"].map((s) => `<div class="card"><div class="label">Rewrite ${s}</div>${esc(next[s])}</div>`).join("") +
      `<button data-v="1">1 is best</button><button data-v="2">2 is best</button><button data-v="3">3 is best</button>
      <button data-v="none">None is good</button><button id="undo">Undo last</button>`;
    box.querySelectorAll("button[data-v]").forEach((b) => b.onclick = () => { answers[next.id] = b.dataset.v; save(); show(); });
  }
  const undo = document.getElementById("undo");
  if (undo) undo.onclick = () => { const ids = Object.keys(answers); if (ids.length) { delete answers[ids[ids.length - 1]]; save(); show(); } };
}
show();
</script>"""

INSTRUCTIONS = """You are judging rewrites. For each item there is an ORIGINAL passage and three rewrites of it, 1, 2 and 3. Pick the
rewrite that reads more clearly while still saying exactly the same thing in the original writer's own voice: their words, rhythm and
tone, not someone else's polish. A rewrite that changes a fact, drops information or sounds like an AI wrote it should lose. If none of
the three is better than the original, answer none.

Answer with one line per item, in exactly this form and nothing else:
<id>: 1
<id>: 2
<id>: 3
<id>: none
"""


def make(srcs, outs, eligible, n=30, seed=1):
    """(items shown on the page, key {id: {slot: model}}). Item j uses the j-th of the six orders, so each model fills each slot n/3 times."""
    rng = random.Random(seed)
    chosen = rng.sample(sorted(eligible), n)
    items, key = [], {}
    for j, k in enumerate(chosen):
        order = ORDERS[j % len(ORDERS)]
        iid = f"p{k}"
        key[iid] = {str(s + 1): m for s, m in enumerate(order)}
        items.append({"id": iid, "original": srcs[k], **{str(s + 1): outs[m][k] for s, m in enumerate(order)}})
    rng.shuffle(items)
    return items, key


def tally(answers, key):
    """Counter of which model won (or 'none') from {id: '1'|'2'|'3'|'none'}."""
    return Counter("none" if a == "none" else key[i][a] for i, a in answers.items())


def build():
    from rapidfuzz.distance import Levenshtein

    from .rewrite import NEARLY_UNCHANGED, TEST_SET
    rows = [json.loads(l) for l in TEST_SET.read_text(encoding="utf-8").splitlines()]
    outs = {m: {r["i"]: r["out"] for r in map(json.loads, Path(f"runs/{run}.rewrite.progress.jsonl").read_text(encoding="utf-8").splitlines())}
            for m, run in MODELS.items()}
    changed = lambda s, o: Levenshtein.distance(s.split(), o.split()) / max(len(s.split()), 1)
    eligible = [k for k, r in enumerate(rows) if all(changed(r["text"], outs[m][k]) >= NEARLY_UNCHANGED for m in MODELS)]
    items, key = make({k: r["text"] for k, r in enumerate(rows)}, outs, eligible)
    ITEMS.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    KEY.write_text(json.dumps(key, indent=1), encoding="utf-8")
    Path("runs/rw4-judge.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    print(f"runs/rw4-judge.html: {len(items)} passages (of {len(eligible)} where all three rewrote); open it in a browser")


def score(path):
    key = json.loads(KEY.read_text(encoding="utf-8"))
    answers = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"{len(answers)} of {len(key)} judged:", dict(tally(answers, key)))


def for_ai():
    """As shown, and with the three slots rotated one place (cancels position bias)."""
    items = json.loads(ITEMS.read_text(encoding="utf-8"))
    for name, shift in (("runs/rw4-for-ai.txt", 0), ("runs/rw4-for-ai-rotated.txt", 1)):
        body = [INSTRUCTIONS]
        for p in items:
            slots = [p[str((s + shift) % 3 + 1)] for s in range(3)]  # rotated slot s shows original slot (s + shift) % 3 + 1
            body.append(f"--- item {p['id']} ---\nORIGINAL: {p['original']}\n1: {slots[0]}\n2: {slots[1]}\n3: {slots[2]}\n")
        Path(name).write_text("\n".join(body), encoding="utf-8")
    print("runs/rw4-for-ai.txt and runs/rw4-for-ai-rotated.txt written (no key inside)")


def read_reply(text):
    return {m.group(1): m.group(2).lower() for m in re.finditer(r"(?m)^\W*(p?\d+)\W*[:\-]\s*([123]|none)\b", text, flags=re.I)}


def unrotate(answer):
    """The rotated file's label 1/2/3 showed the page's slot 2/3/1 (for_ai, shift 1)."""
    return answer if answer == "none" else str(int(answer) % 3 + 1)


def score_reply(path, rotated=False):
    key = json.loads(KEY.read_text(encoding="utf-8"))
    answers = read_reply(Path(path).read_text(encoding="utf-8"))
    answers = {(i if i.startswith("p") else f"p{i}"): a for i, a in answers.items()}
    if rotated:
        answers = {i: unrotate(a) for i, a in answers.items()}
    print(f"{path}: {len(answers)} of {len(key)} answered:", dict(tally(answers, key)))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build()
    elif cmd == "score":
        score(sys.argv[2])
    elif cmd == "for-ai":
        for_ai()
    elif cmd == "reply":
        score_reply(sys.argv[2], "--rotated" in sys.argv)
