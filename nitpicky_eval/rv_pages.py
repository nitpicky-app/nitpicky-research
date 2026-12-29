"""Our blind labelling pages, and RV4's open-model judges on the GPU machine (descriptive only).

  python -m nitpicky_eval.rv_pages build        data/rv/rv4-pairs.json (+ key), runs/rv/rv4-owner.html
  python -m nitpicky_eval.rv_pages build3       data/rv/rv3-items.json, runs/rv/rv3-owner.html (after the systems are scored)
  python -m nitpicky_eval.rv_pages gen-data     private dataset your-name/nitpicky-rv-eval (dev half + both rewriter adapters)
  python -m nitpicky_eval.rv_pages gen-push     the 4B and 1.7B adapters rewrite dev on a T4 (training/job_rv_gen.py)
  python -m nitpicky_eval.rv_pages judge-push   the RV4 judges on two GPUs (training/job_rv4_judge.py, private)
  python -m nitpicky_eval.rv_pages judge-fetch  its output -> runs/rv/rv4-judgments.jsonl, tallied -> runs/rv/rv4-judges.json
  python -m nitpicky_eval.rv_pages owner ANSWERS.json   our RV4 answers against the judges: kappa per axis
  python -m nitpicky_eval.rv_pages drift ANSWERS.json   our RV3 labels against the drift check: AUC, flags

Pages are self-contained HTML (nothing uploaded); answers stay in the browser until "Save answers" downloads them.
RV4 pairs: 100 dev passages, 50 x (current 1.7B with one retry vs untrained Qwen3-1.7B) and 50 x (current 1.7B with one retry vs
the 4B), only where both rewrote (>= 10% of words) and differ; A/B order random per item and hidden.
RV3 items: 150 dev rewrites (50 each from the 1.7B with one retry, the 4B and untrained Qwen), half flagged by the drift check.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .rv import changed, load, rows

PAIRS, KEY = Path("data/rv/rv4-pairs.json"), Path("data/rv/rv4-key.json")
RV3_ITEMS = Path("data/rv/rv3-items.json")
SYSTEMS = {"cur": "nitpicky-rewriter-1.7b.retry1", "qwen": "qwen3-1.7b.first", "4b": "nitpicky-rewriter-4b-gpu.retry1"}
SLUG = "your-name/nitpicky-rv4-judge"

STYLE = """<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--card:#fff;--line:#e4e1d8;--accent:#3b5bdb;--on:#e8ecff}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1c;--line:#34332e;--accent:#8ea2ff;--on:#262b45}}
body{background:var(--bg);color:var(--fg);font:17px/1.55 Georgia,serif;max-width:760px;margin:0 auto;padding:24px 16px}
h1{font:600 20px system-ui,sans-serif}.muted{color:var(--muted);font:14px system-ui,sans-serif}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0;overflow-wrap:anywhere}
.label{font:600 13px system-ui,sans-serif;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.q{font:15px system-ui,sans-serif;margin:14px 0 4px}
button{font:15px system-ui,sans-serif;padding:9px 14px;margin:4px 6px 0 0;border-radius:8px;border:1px solid var(--line);
background:var(--card);color:var(--fg);cursor:pointer}button:hover,button:focus-visible{border-color:var(--accent)}
button.on{background:var(--on);border-color:var(--accent)}.bar{font:14px system-ui,sans-serif;margin:8px 0}
</style>"""

SCRIPT = """<script>
const ITEMS = __ITEMS__, QUESTIONS = __QUESTIONS__, STORE = "__STORE__";
let answers = {}, current = {};
try { answers = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch {}
const save = () => { try { localStorage.setItem(STORE, JSON.stringify(answers)); } catch {} };
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
function show() {
  const next = ITEMS.find((p) => !(p.id in answers));
  document.getElementById("progress").textContent = `${Object.keys(answers).length} of ${ITEMS.length} done`;
  const box = document.getElementById("item");
  if (!next) {
    box.innerHTML = `<div class="card">All done.<br><button id="dl">Save answers</button><button id="undo">Undo last</button></div>`;
    document.getElementById("dl").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 1)], { type: "application/json" }));
      a.download = STORE + ".json"; a.click();
    };
  } else {
    current = {};
    box.innerHTML = next.texts.map(([label, text]) => `<div class="card"><div class="label">${label}</div>${esc(text)}</div>`).join("") +
      QUESTIONS.map((q, k) => `<div class="q">${q.ask}</div>` + q.options.map(([v, t]) => `<button data-q="${k}" data-v="${v}">${t}</button>`).join("")).join("") +
      `<div class="q"><button id="undo">Undo last</button></div>`;
    box.querySelectorAll("button[data-q]").forEach((b) => b.onclick = () => {
      current[QUESTIONS[b.dataset.q].key] = b.dataset.v;
      box.querySelectorAll(`button[data-q="${b.dataset.q}"]`).forEach((x) => x.classList.toggle("on", x === b));
      if (QUESTIONS.every((q) => q.key in current)) { answers[next.id] = current; save(); show(); }
    });
  }
  const undo = document.getElementById("undo");
  if (undo) undo.onclick = () => { const ids = Object.keys(answers); if (ids.length) { delete answers[ids[ids.length - 1]]; save(); show(); } };
}
show();
</script>"""

RV4_QUESTIONS = [
    {"key": "overall", "ask": "Which is better: clearer, same meaning, still the writer's?", "options": [["A", "A"], ["B", "B"], ["original", "Neither beats the original"]]},
    {"key": "voice", "ask": "Which still sounds more like the writer?", "options": [["A", "A"], ["B", "B"], ["same", "Same"]]},
    {"key": "meaning", "ask": "Which keep the original's meaning?", "options": [["both", "Both"], ["A", "Only A"], ["B", "Only B"], ["neither", "Neither"]]},
]
RV3_QUESTIONS = [{"key": "register", "ask": "Compared with the original, the rewrite's register (tone, formality) is:",
                  "options": [["same", "The same"], ["chattier", "Chattier / more casual"], ["stiffer", "Stiffer / more formal"]]}]


def page(title, intro, items, questions, store):
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{title}</title>{STYLE}<h1>{title}</h1><p class=\"muted\">{intro}</p><div class=\"bar\" id=\"progress\"></div>"
            f'<div id="item"></div>' + SCRIPT.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(questions)).replace("__STORE__", store))


def build(seed=1130):
    rng = random.Random(seed)
    data = {r["id"]: r for r in rows()}
    out = {k: load(v) for k, v in SYSTEMS.items()}
    pairs, key = [], {}
    for other in ("qwen", "4b"):
        ok = [i for i, r in data.items() if all(changed(r["text"], out[s][i]["out"]) >= 0.1 for s in ("cur", other))
              and out["cur"][i]["out"] != out[other][i]["out"]]
        for i in rng.sample(sorted(ok), 50):
            x, y = ("cur", other) if rng.random() < 0.5 else (other, "cur")
            pid = f"rv4-{len(pairs):03d}"
            pairs.append({"id": pid, "src": data[i]["text"], "x": out[x][i]["out"], "y": out[y][i]["out"]})
            key[pid] = {"passage": i, "x": x, "y": y, "slice": data[i]["slice"]}
    rng.shuffle(pairs)
    PAIRS.write_text(json.dumps(pairs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    KEY.write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    items = [{"id": p["id"], "texts": [["Original", p["src"]], ["Rewrite A", p["x"]], ["Rewrite B", p["y"]]]} for p in pairs]
    Path("runs/rv/rv4-owner.html").write_text(page(
        "Which rewrite is better?", "100 passages, each with two rewrites in a hidden order. For each, say which is better (or that "
        "neither beats the original), which still sounds more like the writer, and which keep the meaning. About 20-30 minutes. "
        "Answers stay in this browser; press Save at the end.", items, RV4_QUESTIONS, "rv4-owner"), encoding="utf-8")
    print(len(pairs), "RV4 pairs -> runs/rv/rv4-owner.html")


def build3(seed=1130):
    rng = random.Random(seed)
    data = {r["id"]: r for r in rows()}
    out = {k: load(v) for k, v in SYSTEMS.items()}
    # RV3: 150 rewrites, half flagged as drift, so the labels can show both what the check catches and what it misses
    from .rv_register import drifted
    rv3, rv3key = [], {}
    for s in ("cur", "4b", "qwen"):
        per = {p["id"]: p for p in json.loads(Path(f"runs/rv/{SYSTEMS[s]}.dev.score.json").read_text(encoding="utf-8"))["per"]}
        cand = [i for i in data if changed(data[i]["text"], out[s][i]["out"]) >= 0.1]
        flagged = [i for i in cand if per[i]["drift"]]
        calm = [i for i in cand if not per[i]["drift"]]
        pick = rng.sample(flagged, min(25, len(flagged)))
        pick += rng.sample(calm, 50 - len(pick))
        for i in pick:
            iid = f"rv3-{len(rv3):03d}"
            rv3.append({"id": iid, "texts": [["Original", data[i]["text"]], ["Rewrite", out[s][i]["out"]]]})
            rv3key[iid] = {"passage": i, "system": s, "drift": per[i]["drift"]}
    rng.shuffle(rv3)
    RV3_ITEMS.write_text(json.dumps({"items": rv3, "key": rv3key}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path("runs/rv/rv3-owner.html").write_text(page(
        "Same register, chattier or stiffer?", "150 rewrites. For each, compare the rewrite's tone and formality with the original's, "
        "not its quality. About 15-20 minutes. Answers stay in this browser; press Save at the end.", rv3, RV3_QUESTIONS, "rv3-owner"),
        encoding="utf-8")
    print(len(rv3), "RV3 items -> runs/rv/rv3-owner.html")


def judge_push(only=""):
    from training.launch_push import ROOT, launch
    folder = ROOT / "data" / "job-push" / "rv4-judge"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    script = (ROOT / "training" / "job_rv4_judge.py").read_text(encoding="utf-8")
    assert "'''" not in json.dumps(pairs, ensure_ascii=False)
    (folder / "job_rv4_judge.py").write_text(script.replace("__PAIRS__", json.dumps(pairs, ensure_ascii=False)).replace("__ONLY__", only), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": SLUG, "title": SLUG.split("/")[1], "code_file": "job_rv4_judge.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    return launch("kernels", "push", "-p", str(folder))


def push_kernel(script, slug, datasets=()):
    """A private GPU script kernel (internet on), with optional private datasets attached."""
    from training.launch_push import ROOT, launch
    folder = ROOT / "data" / "job-push" / slug.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / Path(script).name).write_text((ROOT / script).read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": slug, "title": slug.split("/")[1], "code_file": Path(script).name, "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": list(datasets), "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    return launch("kernels", "push", "-p", str(folder))


def gen_data():
    """The private dataset your-name/nitpicky-rv-eval: the dev half (never the test half) and the two rewriter adapters."""
    import shutil
    from training.launch_push import ROOT, launch
    folder = ROOT / "data" / "job-push" / "rv-eval-data"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy(ROOT / "data/rv/dev.jsonl", folder)
    shutil.copytree(ROOT / "data/job-llm/rw3/train4b-out/Qwen3.5-4B-adapter", folder / "Qwen3.5-4B-adapter")
    shutil.copytree(ROOT / "data/job-llm/out/Qwen3-1.7B-rw2x6-adapter", folder / "Qwen3-1.7B-rw2x6-adapter")
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky rv eval", "id": "your-name/nitpicky-rv-eval",
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    return launch("datasets", "create", "-p", str(folder), "--dir-mode", "tar", "-q")


def parse(g):
    """The judge's JSON verdict, or its key-value lines when it left the braces out (Phi-4 did on 37 of 200)."""
    if isinstance(g.get("verdict"), dict):
        return g["verdict"]
    found = dict(re.findall(r'"(meaning|voice|clarity|ai_sound|overall)"\s*:\s*"([^"]*)"', g.get("reply", "")))
    return found if "overall" in found else None


def _verdict(v, x_is_a):
    """A judge's verdict in terms of the pair's x/y (A = x in order "xy")."""
    if not isinstance(v, dict):
        return None
    flip = lambda s: {"A": "x" if x_is_a else "y", "B": "y" if x_is_a else "x"}.get(s, s)
    return {k: flip(str(v.get(k))) for k in ("meaning", "voice", "clarity", "ai_sound", "overall")}


def tally():
    key = json.loads(KEY.read_text(encoding="utf-8"))
    got = [json.loads(l) for l in Path("runs/rv/rv4-judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {}
    for g in got:
        by.setdefault((g["judge"], g["id"]), {})[g["order"]] = _verdict(parse(g), g["order"] == "xy")
    report = {}
    for judge in sorted({j for j, _ in by}):
        res = {"parsed": 0, "order_consistent": Counter(), **{a: Counter() for a in ("overall", "voice", "meaning", "clarity", "ai_sound")}}
        for (j, pid), orders in by.items():
            if j != judge or None in (orders.get("xy"), orders.get("yx")):
                continue
            res["parsed"] += 1
            k = key[pid]
            name = lambda v: k[v] if v in ("x", "y") else v  # x/y -> the system it was
            for axis in ("overall", "voice", "meaning", "clarity", "ai_sound"):
                a, b = orders["xy"][axis], orders["yx"][axis]
                res["order_consistent"][axis] += a == b
                other = k["x"] if k["x"] != "cur" else k["y"]
                res[axis][f"cur_vs_{other}:" + (name(a) if a == b else "tie(order)")] += 1
        report[judge] = {"parsed": res["parsed"], "order_consistent": dict(res["order_consistent"]),
                         **{a: dict(sorted(res[a].items())) for a in ("overall", "voice", "meaning", "clarity", "ai_sound")}}
    Path("runs/rv/rv4-judges.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def owner(path):
    """Our RV4 answers against each judge's order-consistent verdicts (inconsistent = 'same'/'original'): Cohen's kappa."""
    ans = json.loads(Path(path).read_text(encoding="utf-8"))
    got = [json.loads(l) for l in Path("runs/rv/rv4-judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {}
    for g in got:
        by.setdefault((g["judge"], g["id"]), {})[g["order"]] = _verdict(parse(g), g["order"] == "xy")
    to_xy = {"A": "x", "B": "y"}  # the page shows x as A
    for judge in sorted({j for j, _ in by}):
        for axis, tie in (("voice", "same"), ("overall", "original")):
            pairs = []
            for pid, a in ans.items():
                o = by.get((judge, pid), {})
                if None in (o.get("xy"), o.get("yx")):
                    continue
                j = o["xy"][axis] if o["xy"][axis] == o["yx"][axis] else tie
                pairs.append((to_xy.get(a[axis], a[axis]), j))
            if pairs:
                print(judge, axis, f"kappa {kappa(*map(list, zip(*pairs))):.2f} on {len(pairs)} (pass >= 0.4)")


def drift(path):
    """Our RV3 labels against the drift check: flags on 'same', catches on 'chattier'/'stiffer' (RV3's pass rule)."""
    ans = json.loads(Path(path).read_text(encoding="utf-8"))
    key = json.loads(RV3_ITEMS.read_text(encoding="utf-8"))["key"]
    same = [key[i]["drift"] for i, a in ans.items() if a["register"] == "same"]
    shift = [key[i]["drift"] for i, a in ans.items() if a["register"] != "same"]
    print(f"owner said same: {len(same)}, flagged {sum(same) / max(len(same), 1):.1%} (pass <= 5%);"
          f" owner said shifted: {len(shift)}, caught {sum(shift) / max(len(shift), 1):.1%}."
          " Note: half the items were picked flagged, so these rates are for this sample, not the population.")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "build3":
        build3()
    elif cmd == "gen-data":
        sys.exit(gen_data())
    elif cmd == "gen-push":
        sys.exit(push_kernel("training/job_rv_gen.py", "your-name/nitpicky-rv-gen", ["your-name/nitpicky-rv-eval"]))
    elif cmd == "judge-push":
        sys.exit(judge_push(sys.argv[2] if len(sys.argv) > 2 else ""))
    elif cmd == "judge-fetch":
        from training.launch_push import launch
        out = Path("data/job-push/rv4-judge-out")
        launch("kernels", "output", SLUG, "-p", str(out.resolve()))
        Path("runs/rv/rv4-judgments.jsonl").write_bytes((out / "judgments.jsonl").read_bytes())
        tally()
    elif cmd == "owner":
        owner(sys.argv[2])
    elif cmd == "drift":
        drift(sys.argv[2])
    else:
        raise SystemExit(__doc__)
