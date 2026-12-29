"""The demo text (shared/fixtures/demo_text.json) through the extension's real engine path, in
headless Chrome as test_check_parity.py runs it: llm-engine.js check() -> NitpickyGrammar.correct per sentence (tagger, heads, easy model, spelling,
the new pre edits / gates / too_fix) -> the whole-message text stage (masked-LM check, CAP1, the text rules). The suggestions applied to the text
must give the fixture's `expected`, the same text the Python desk pipeline gives (test_harper_demo.py): ten fixes and no style changes.

Folders: "se2-std" (data/onnx/se2-heads with its masked-LM graphs: Standard), "light" (data/onnx/browser2-heads, no MLM: Light, no CAP1) and, when
data/onnx/light2 is there, "light2" (the refreshed Light, int8 graphs). Light's model never proposes "the the" or "faster that",
so its ten fixes come from the rules dup and than (rules_new.RULES, the same defaults as the JS): with both on, Light gives the fixture's text exactly.
Slow: Chrome and the models (a few minutes).

uv run --extra models python -m nitpicky_model.test_harper_demo_js [--tier desk|browser] [se2-std] [light]
"""
import json
import sys
import tempfile
from pathlib import Path

from . import test_check_parity as tc
from . import test_correct_parity as parity
from . import rules_new
from .edits import apply_edits

FIXTURE = Path(__file__).resolve().parents[1] / "shared" / "fixtures" / "demo_text.json"
parity.TIER = "browser"  # the extension's own tier (SP_BROWSER)
MLM = {f: f for f in ("mlm.f16.onnx", "detector.f16.onnx", "mlm.json", "mlm-tokenizer.json")}
tc.FOLDERS["se2-std"] = {**parity.FOLDERS["fp32"], **MLM}
tc.FOLDERS["light"] = parity.FOLDERS["fp32"]
LIGHT2 = parity.DATA / "data/onnx/light2"
if (LIGHT2 / "model.int8-heads.onnx").exists():
    tc.FOLDERS["light2"] = parity.FOLDERS["int8"]  # int8 graphs, as the app ships Light
    parity.ROOT["light2"] = LIGHT2
LIGHTS = ("light", "light2")
parity.ROOT["se2-std"] = parity.SE2  # (ROOT also makes test_check_parity read se2 spelling for it)


def main():
    args = sys.argv[1:]
    if "--tier" in args:
        parity.TIER = args[args.index("--tier") + 1]
        del args[args.index("--tier"):args.index("--tier") + 2]
    names = args or ["se2-std", "light"] + (["light2"] if "light2" in tc.FOLDERS else [])
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    start = "but also I wanted to tell you about the old garden."  # Standard capitalizes the message start, Light does not
    steps = [{"op": "check", "text": fx["text"], "breaks": []}, {"op": "check", "text": start, "breaks": []}]
    todo = {name: steps for name in names}
    with tempfile.TemporaryDirectory() as d:
        site = tc.layout(Path(d), todo)
        js = tc.run_js(site, names, page="check.html")
    failures = []
    for name in names:
        got = apply_edits(fx["text"], sorted(js[name]["results"][0]["suggestions"], key=lambda e: e["start"]))
        print(name, "JS failures:", js[name]["failures"], f"({js[name]['seconds']:.0f} s)")
        cap = [e["replacement"] for e in js[name]["results"][1]["suggestions"] if e["start"] == 0 and e["replacement"][:1] == "B"]
        if bool(cap) != (name not in LIGHTS):
            failures.append(f"{name}: CAP1 should be {'off' if name in LIGHTS else 'on'}, the start text gave {js[name]['results'][1]['suggestions']}")
        want = fx["expected"]
        if name in LIGHTS:  # Light's model does not propose these two: they come from the rules dup and than (while those are on; the eight others are other rules and spelling)
            if not rules_new.RULES["dup"]:
                want = want.replace("where the standard", "where the the standard")
            if not rules_new.RULES["than"]:
                want = want.replace("faster than Grammarly", "faster that Grammarly")
        if got != want:
            failures.append(f"{name}:\n--- got ---\n{got}\n--- expected ---\n{want}")
        else:
            print(f"{name}: the fixture's expected text" + ("" if name not in LIGHTS or all(rules_new.RULES[k] for k in ("dup", "than")) else ", but for the rules still off") + ", exactly")
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
