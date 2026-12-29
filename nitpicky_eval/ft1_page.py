"""A local page for labelling the 300-item sample (data/fresh/owner-sample.jsonl), and the tally.

The sample is NOT part of the sealed test set: it is held aside from the same sources and filters (nitpicky_eval.ft1 build), so the sealed
file stays unread. It gives measured corrections: how often the kind tag is right, how often the editor's fix is right, and how often
a "correct" twin, a casual chat line or a fiction line still holds a slip (so false alarms on those can be corrected).

uv run --no-sync python -m nitpicky_eval.ft1_page            -> data/fresh/owner-page.html (open it in a browser; nothing is uploaded)
uv run --no-sync python -m nitpicky_eval.ft1_page score <answers.json>   (the file the page's Save button downloads)
uv run --no-sync python -m nitpicky_eval.ft1_page test
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

SAMPLE = Path("data/fresh/owner-sample.jsonl")
PAGE_OUT = Path("data/fresh/owner-page.html")
KINDS = ("spelling", "missing", "realword", "punctuation", "runon", "capital")

PAGE = """<!doctype html><meta charset="utf-8"><title>Label the fresh-test sample</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--card:#fff;--line:#e4e1d8;--accent:#3b5bdb}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1c;--line:#34332e;--accent:#8ea2ff}}
body{background:var(--bg);color:var(--fg);font:17px/1.55 Georgia,serif;max-width:760px;margin:0 auto;padding:24px 16px}
h1{font:600 20px system-ui,sans-serif}.muted{color:var(--muted);font:14px system-ui,sans-serif}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0;white-space:pre-wrap}
.label{font:600 13px system-ui,sans-serif;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
button{font:15px system-ui,sans-serif;padding:9px 14px;margin:6px 8px 0 0;border-radius:8px;border:1px solid var(--line);
background:var(--card);color:var(--fg);cursor:pointer}button:hover{border-color:var(--accent)}button.on{border-color:var(--accent);background:var(--accent);color:#fff}
.bar{font:14px system-ui,sans-serif;margin:8px 0}.q{font:600 15px system-ui,sans-serif;margin-top:14px}
</style>
<h1>Label the fresh-test sample (300 items)</h1>
<p class="muted">About 1 to 2 hours. These items are not in the sealed test set. Answers stay in this browser (localStorage); press Save at the end
to download them. "Slip" means any mistake a careful proofreader would fix: spelling, a missing or wrong word, punctuation, capitals, a run-on.
Slang, fragments and casual style are not slips.</p>
<div class="bar" id="progress"></div>
<div id="item"></div>
<script>
const ITEMS = __ITEMS__, KINDS = __KINDS__;
let answers = {};
try { answers = JSON.parse(localStorage.getItem("ft1-answers") || "{}"); } catch {}
const save = () => { try { localStorage.setItem("ft1-answers", JSON.stringify(answers)); } catch {} };
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
const done = (it) => { const a = answers[it.id]; return a && (it.type === "error" ? a.kind && a.fix : a.slip); };
let draft = {};
function group(name, options, current) {
  return options.map(([v, text]) => `<button data-g="${name}" data-v="${v}" class="${current === v ? "on" : ""}">${text}</button>`).join("");
}
function show() {
  const next = ITEMS.find((it) => !done(it));
  document.getElementById("progress").textContent = `${ITEMS.filter(done).length} of ${ITEMS.length} labelled`;
  const box = document.getElementById("item");
  if (!next) {
    box.innerHTML = `<div class="card">All done.<br><button id="dl">Save answers</button><button id="undo">Undo last</button></div>`;
    document.getElementById("dl").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 1)], { type: "application/json" }));
      a.download = "ft1-answers.json"; a.click();
    };
  } else {
    const a = answers[next.id] || {};
    if (next.type === "error") {
      box.innerHTML = `<div class="card"><div class="label">Original (a real writer's text)</div>${esc(next.text)}</div>
        <div class="card"><div class="label">The editor's fix</div>${esc(next.fixed)}</div>
        <div class="q">Tagged as: <b>${next.kind}</b>. Is that the right kind of mistake?</div>
        ${group("kind", [["yes", "Yes"], ...KINDS.filter((k) => k !== next.kind).map((k) => [k, "No, it is " + k]), ["other", "No, something else"]], a.kind)}
        <div class="q">Is the editor's fix right and complete?</div>
        ${group("fix", [["right", "Right and complete"], ["partly", "Right but other slips remain"], ["wrong", "Wrong or a style change"]], a.fix)}
        <div><button id="undo">Undo last</button></div>`;
    } else {
      const what = next.type === "twin" ? "This is the corrected text of a real edit." : next.type === "casual" ? "A real chat message." : "A line of a novel (about 100 years old).";
      box.innerHTML = `<div class="card"><div class="label">${what}</div>${esc(next.text)}</div>
        <div class="q">Does it hold a slip?</div>
        ${group("slip", [["none", "No, it is fine"], ["slip", "Yes, a slip"], ["unsure", "Not sure"]], a.slip)}
        <div><button id="undo">Undo last</button></div>`;
    }
    box.querySelectorAll("button[data-g]").forEach((b) => b.onclick = () => {
      answers[next.id] = { ...(answers[next.id] || {}), [b.dataset.g]: b.dataset.v }; save(); show(); });
  }
  const undo = document.getElementById("undo");
  if (undo) undo.onclick = () => {
    const last = [...ITEMS].reverse().find((it) => it.id in answers);
    if (last) { delete answers[last.id]; save(); show(); } };
}
show();
</script>"""


def items():
    """The page's items, in a fixed shuffled order: error items, twins, casual lines, fiction lines."""
    rows = [json.loads(l) for l in SAMPLE.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        t = "twin" if r["id"].endswith("-ok") else "error" if r["text"] != r["fixed"] else r["kind"]
        out.append({"id": r["id"], "type": t, "kind": r["kind"], "text": r["text"], "fixed": r["fixed"], "source": r["source"]})
    import random
    random.Random(5).shuffle(out)
    return out


def build():
    its = items()
    html = PAGE.replace("__ITEMS__", json.dumps([{k: v for k, v in i.items() if k != "source"} for i in its], ensure_ascii=False)).replace("__KINDS__", json.dumps(KINDS))
    PAGE_OUT.write_text(html, encoding="utf-8")
    print(f"{PAGE_OUT}: {len(its)} items ({dict(Counter(i['type'] for i in its))}); open it in a browser")


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def tally(answers, its):
    """Rates with 95% Wilson intervals: kind tag right (per kind), fix right and complete (per kind), slip rate of twins, casual, fiction."""
    by = {i["id"]: i for i in its}
    c = defaultdict(Counter)
    for id_, a in answers.items():
        i = by[id_]
        if i["type"] == "error":
            c[("kind tag right", i["kind"])]["n"] += 1
            c[("kind tag right", i["kind"])]["k"] += a["kind"] == "yes"
            c[("fix right and complete", i["kind"])]["n"] += 1
            c[("fix right and complete", i["kind"])]["k"] += a["fix"] == "right"
        else:
            c[("holds a slip", i["type"])]["n"] += a["slip"] in ("none", "slip")
            c[("holds a slip", i["type"])]["k"] += a["slip"] == "slip"
            c[("holds a slip", i["type"])]["unsure"] += a["slip"] == "unsure"
    out = {}
    for (what, group), v in sorted(c.items()):
        lo, hi = wilson(v["k"], v["n"])
        out[f"{what} / {group}"] = {"k": v["k"], "n": v["n"], "rate": round(100 * v["k"] / v["n"], 1) if v["n"] else None,
                                    "ci95": [round(100 * lo, 1), round(100 * hi, 1)], "unsure": v["unsure"]}
    return out


def score(path):
    answers = json.loads(Path(path).read_text(encoding="utf-8"))
    its = items()
    print(f"{len(answers)} of {len(its)} labelled")
    for name, v in tally(answers, its).items():
        print(f"{name}: {v['k']}/{v['n']} = {v['rate']}% (95% {v['ci95'][0]}-{v['ci95'][1]})" + (f", {v['unsure']} unsure" if v["unsure"] else ""))


def test():
    its = [{"id": "e1", "type": "error", "kind": "spelling"}, {"id": "e2", "type": "error", "kind": "spelling"},
           {"id": "t1", "type": "twin", "kind": "spelling"}, {"id": "t2", "type": "twin", "kind": "spelling"}, {"id": "c1", "type": "casual", "kind": "casual"}]
    got = tally({"e1": {"kind": "yes", "fix": "right"}, "e2": {"kind": "capital", "fix": "partly"}, "t1": {"slip": "slip"},
                 "t2": {"slip": "unsure"}, "c1": {"slip": "none"}}, its)
    assert got["kind tag right / spelling"]["k"] == 1 and got["kind tag right / spelling"]["n"] == 2
    assert got["fix right and complete / spelling"]["k"] == 1
    assert got["holds a slip / twin"]["k"] == 1 and got["holds a slip / twin"]["n"] == 1 and got["holds a slip / twin"]["unsure"] == 1
    assert got["holds a slip / casual"]["rate"] == 0.0
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    {"score": lambda: score(sys.argv[2]), "test": test}.get(sys.argv[1] if len(sys.argv) > 1 else "", build)()
