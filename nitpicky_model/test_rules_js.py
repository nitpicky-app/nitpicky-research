"""Every browser rule's example (extension/public/rules.json: text, on, off, and the keys isolate / fed / tier / browser) run through
the extension's own check in headless Chrome (extension/tests/engine/test-rules.js: NitpickyLLM.check -> NitpickyGrammar.correct per sentence -> the text
stage), once with the rule on and once off. The text after the suggestions must equal example.on / example.off. nitpicky_model/test_rules.py holds the Python
reference to the same file (desk 51 of 51, browser 49 of 49), so JS equal to the file is JS equal to Python.

The model folder is data/onnx/se2-heads (fp32 main and easy models, the heads, the f16 masked-LM graphs), laid out as the extension's models/grammar, the way
test_correct_parity's fp32-se2 arm lays it out; "dialect" (tier thorough) runs on a second page with the large model (data/onnx/large-g22) in models/grammar-large.

uv run --no-sync python -m nitpicky_model.test_rules_js [id,id,...]    (default: every rule of the browser app; no thorough page when ids are named without dialect)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .test_correct_parity import COMMON, DATA, EXT, SCRIPTS, SE2, LARGE, link

FILES = ["model.onnx", "easy.onnx", "head-punct.json", "mlm.f16.onnx", "detector.f16.onnx", "mlm.json", "mlm-tokenizer.json"]
PAGE = """<!doctype html><meta charset="utf-8"><title>rules</title>
<pre id="results"></pre>
<script>globalThis.chrome = { runtime: { getURL: (p) => new URL(p, location.href).href } };</script>
%s
<script src="test-rules.js"></script>
<script type="module">
const out = document.getElementById("results");
try {
  const q = new URLSearchParams(location.search);
  const root = await navigator.storage.getDirectory();
  const models = await root.getDirectoryHandle("models", { create: true });
  for (const slot of ["grammar", "grammar-large"]) await models.removeEntry(slot, { recursive: true }).catch(() => {});
  for (const file of await (await fetch("models/se2/files.json")).json()) {
    const r = await fetch("models/se2/" + file);
    if (!r.ok) throw new Error(file + " " + r.status);
    const [slot, base] = file.startsWith("large/") ? ["grammar-large", file.slice(6)] : ["grammar", file];
    const folder = await models.getDirectoryHandle(slot, { create: true });
    await r.body.pipeTo(await (await folder.getFileHandle(base, { create: true })).createWritable());
  }
  const rows = await runRuleExamples({ only: q.get("only") ? q.get("only").split(",") : null, thorough: q.get("thorough") === "1", log: (m) => { document.title = m; } });
  out.textContent = "RESULT " + JSON.stringify(rows).replace(/F(?=AILED)|C(?=RASHED)/g, (c) => "\\\\u00" + c.charCodeAt(0).toString(16));
} catch (e) { out.textContent = "CRASHED " + (e && e.stack || e); }
</script>
"""


def build(tmp, thorough):
    site = tmp / "site"
    (site / "grammar").mkdir(parents=True)
    for f in SCRIPTS + ["tokenizer-rules.json", "rules.json"]:
        link(EXT / f, site / f)
    link(EXT.parent / "tests" / "engine" / "test-rules.js", site / "test-rules.js")
    for f in (EXT / "grammar").iterdir():
        link(f, site / "grammar" / f.name)
    (site / "models" / "se2").mkdir(parents=True)
    served = []
    for f in COMMON + FILES:
        link(SE2 / f, site / "models" / "se2" / f)
        served.append(f)
    if thorough:
        (site / "models" / "se2" / "large").mkdir()
        link(LARGE / "model.onnx", site / "models" / "se2" / "large" / "model.onnx")
        served.append("large/model.onnx")
    (site / "models" / "se2" / "files.json").write_text(json.dumps(sorted(served)), encoding="utf-8")
    (site / "rules.html").write_text(PAGE % "\n".join(f'<script src="{f}"></script>' for f in SCRIPTS), encoding="utf-8")
    return site


def run(only, thorough):
    with tempfile.TemporaryDirectory() as t:
        site = build(Path(t), thorough)
        query = ("only=" + ",".join(only) + "&" if only else "") + ("thorough=1" if thorough else "thorough=0")
        proc = subprocess.run(["node", "extension/tests/run-page-tests.mjs", "--folder", str(site), "--timeout", "3600", f"rules.html?{query}"],
                              capture_output=True, text=True, encoding="utf-8")
    results = [json.loads(line.strip()[len("RESULT "):]) for line in proc.stdout.splitlines() if line.strip().startswith("RESULT ")]
    if proc.returncode or len(results) != 1:
        raise SystemExit(f"the JS page failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return results[0]


def main():
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    rules = {r["id"]: r for r in json.loads((EXT / "rules.json").read_text(encoding="utf-8"))}
    wanted = [i for i in (only or rules) if "browser" in rules[i]["apps"]]
    thorough = [i for i in wanted if rules[i]["example"].get("tier") == "thorough"]
    rows = []
    if [i for i in wanted if i not in thorough]:
        rows += run([i for i in wanted if i not in thorough], False)
    if thorough:
        assert LARGE.is_dir(), f"{LARGE} is missing"
        rows += run(thorough, True)
    # The rule ids of the on-run's suggestions are the Python reference's (shared/fixtures/rule-ids.json)
    ids = json.loads((EXT.parents[1] / "shared" / "fixtures" / "rule-ids.json").read_text(encoding="utf-8"))
    for r in rows:
        want = ids[r["id"]]["browser"]["rules"] if ids[r["id"]] else None
        if want is not None and r.get("rules") != want:
            r["ok"] = False
            r["on"] = f"{r['on']!r} (rule ids {r.get('rules')})"
            r["want_on"] = f"{r['want_on']!r} (rule ids {want})"
    bad = [r for r in rows if not r["ok"]]
    for r in rows:
        print(("ok   " if r["ok"] else "FAIL ") + r["id"])
        if not r["ok"]:
            for side in ("on", "off"):
                if r[side] != r[f"want_{side}"]:
                    print(f"       {side}: got  {r[side]!r}\n       {side}: want {r[f'want_{side}']!r}")
    assert len(rows) == len(wanted), (len(rows), len(wanted))
    print(f"{len(rows) - len(bad)} of {len(rows)} browser rules' examples hold, on and off")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
