"""The inventory test. extension/public/rules.json is the one list of rules the apps show under "Customize rules";
every engine must know exactly its ids.

  - the file is well formed (ids, groups, names, plain wording, defaults, apps, off notes for voice rules, an example per rule);
  - nitpicky_model.rules.PY_SWITCHES has an entry for every id and for no other id;
  - every example's on and off outputs differ (the toggle is real; the outputs themselves are re-run by test_rules.py);
  - switching one id changes only that id in the Python reference, and apply() puts everything back;
  - the JS engine's RULE_IDS (extension/public/rules.js, globalThis.NitpickyRules.RULE_IDS) equals the file's ids;
  - the Rust engine's RULE_IDS, printed by `nitpicky-engine-cli rules` (one id per line), equals them too.
The last two are expected failures until JS and Rust have them: they are strict, so the day one passes it reports
"unexpectedly passes" and the marker must come off (xfail(...) in main). A rule added to the file without an engine fails them loudly.

uv run --no-sync python -m nitpicky_model.test_rules_inventory
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES_JSON = ROOT / "extension" / "public" / "rules.json"
JS_ENGINE = ROOT / "extension" / "public" / "rules.js"
RUST_CLI = ROOT / "desktop" / "target" / "release" / "nitpicky-engine-cli.exe"
GROUPS = ("checks", "adds", "voice")
JARGON = re.compile(r"\b(flag|flags|CAP\d|SP\d|BF\d|PF\d|MLM|MC8|GECToR|tagger|DeBERTa|F0\.5|SCOWL|head)\b|\b[A-Z]{2,}\d\b|\bflag \d", re.I)
CARD_TIP_SETTINGS = re.compile(r"off by default|on by default|does nothing on|test sets?|numbers|scores?\b|\bLight\b", re.I)
KEBAB = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")


def rule_list():
    from nitpicky_model import rules
    return rules.load()


def ids():
    return [r["id"] for r in rule_list()]


def test_file_is_well_formed():
    assert RULES_JSON.exists(), f"{RULES_JSON} does not exist"
    got = rule_list()
    assert got, "no rules"
    seen = set()
    for r in got:
        i = r["id"]
        assert KEBAB.match(i) and i not in seen, f"id {i!r} is not kebab-case or is a duplicate"
        seen.add(i)
        assert r["group"] in GROUPS, (i, r["group"])
        for key in ("name", "description"):
            assert isinstance(r[key], str) and r[key].strip(), (i, key)
            assert not JARGON.search(r[key]), f"{i}.{key} has jargon: {r[key]!r}"
        assert r["description"].endswith("."), (i, "description is one sentence ending in a full stop")
        assert isinstance(r["default"], bool), (i, "default")
        assert r["apps"] and set(r["apps"]) <= {"browser", "desktop"}, (i, r["apps"])
        if r["group"] == "voice":
            assert isinstance(r.get("off_note"), str) and r["off_note"].strip() and not JARGON.search(r["off_note"]), (i, "voice rules need an off_note in plain words")
        else:
            assert "off_note" not in r, (i, "only voice rules have an off_note")
        if "tip" in r:
            assert isinstance(r["tip"], str) and not JARGON.search(r["tip"]), (i, "tip")
        if "cardTip" in r:  # the card's Tip line (the card shows cardTip only, never `tip`, which is written for the settings list)
            assert isinstance(r["cardTip"], str) and r["cardTip"].strip() and not JARGON.search(r["cardTip"]), (i, "cardTip")
            assert not CARD_TIP_SETTINGS.search(r["cardTip"]), (i, "cardTip must not read like the settings list")
        assert set(r) <= {"id", "group", "name", "description", "example", "default", "apps", "off_note", "tip", "cardTip", "main"}, (i, sorted(r))
        if r["id"] in ("cap1", "capitals", "spelling-dialect", "dialect"):
            assert "cardTip" in r, (i, "its `tip` is for the settings list; the card needs its own")
    # display order: the three groups in order, each group's rules together
    order = [GROUPS.index(r["group"]) for r in got]
    assert order == sorted(order), "rules.json must list checks, then adds, then voice"


def test_every_id_has_a_python_switch():
    from nitpicky_model import rules
    assert set(rules.PY_SWITCHES) == set(ids()), (sorted(set(rules.PY_SWITCHES) ^ set(ids())))
    assert set(rules.PY_VALUES) == set(rules.PY_SWITCHES)


def test_every_id_has_an_example_that_differs():
    for r in rule_list():
        ex = r["example"]
        assert set(ex) - {"isolate", "tier", "fed", "browser"} == {"text", "on", "off"}, (r["id"], sorted(ex))
        if "browser" in ex:  # the browser tier's own example (a rule whose desk example does not hold there); only for a rule the browser has
            assert "browser" in r["apps"] and set(ex["browser"]) <= {"text", "on", "off", "isolate", "fed"} and ex["browser"]["on"] != ex["browser"]["off"], (r["id"], "browser example")
        assert set(ex.get("isolate", [])) <= set(ids()) - {r["id"]}, (r["id"], "isolate names another rule's id")
        assert all(isinstance(ex[k], str) and ex[k] for k in ("text", "on", "off")), (r["id"], "empty example field")
        assert ex["on"] != ex["off"], f"{r['id']}: the example's on and off outputs are the same"
        # a rule that adds a fix: its default decides which side is the app's normal output; the other side is what the toggle changes
        assert ex["text"] != ex["on"] or ex["text"] != ex["off"], (r["id"], "the example never changes the text")


def test_effective_overrides_and_unknown_ids():
    from nitpicky_model import rules
    base = rules.effective({})
    assert set(base) == set(ids()) and all(base[r["id"]] == r["default"] for r in rule_list())
    flip = {ids()[0]: not base[ids()[0]], "no-such-rule": True, ids()[1]: "yes"}  # an unknown id and a non-bool are ignored
    got = rules.effective(flip)
    assert got[ids()[0]] == flip[ids()[0]] and got[ids()[1]] == base[ids()[1]] and "no-such-rule" not in got


def test_one_switch_changes_one_rule_and_apply_restores():
    from nitpicky_model import rules
    before = {i: rules.PY_VALUES[i]() for i in ids()}
    for r in rule_list():
        i = r["id"]
        with rules.apply({i: not before[i], "no-such-rule": False}):
            inside = {j: rules.PY_VALUES[j]() for j in ids()}
            assert inside[i] == (not before[i]), f"{i}: apply did not switch it"
            assert {j: v for j, v in inside.items() if j != i} == {j: v for j, v in before.items() if j != i}, f"{i}: switching it changed other rules"
        assert {j: rules.PY_VALUES[j]() for j in ids()} == before, f"{i}: apply did not restore"
    with rules.apply({}):  # no overrides: nothing moves
        assert {j: rules.PY_VALUES[j]() for j in ids()} == before
    # the shipped defaults are what the Python reference runs with today (its switches as they stand on import)
    assert before == {r["id"]: r["default"] for r in rule_list()}, "a rule's default in rules.json differs from the Python switch's shipped state"


def js_ids():
    if not JS_ENGINE.exists():
        raise AssertionError(f"{JS_ENGINE} does not exist")
    node = shutil.which("node")
    code = f"require({json.dumps(str(JS_ENGINE))}); console.log(JSON.stringify(globalThis.NitpickyRules.RULE_IDS))"
    out = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-300:]
    return json.loads(out.stdout)


def rust_ids():
    if not RUST_CLI.exists():
        raise AssertionError(f"{RUST_CLI} is not built")
    out = subprocess.run([str(RUST_CLI), "rules"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, "nitpicky-engine-cli has no `rules` command"
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def test_js_rule_ids_equal_the_file():
    assert js_ids() == ids(), "JS RULE_IDS differ from rules.json"


def test_rust_rule_ids_equal_the_file():
    assert rust_ids() == ids(), "Rust RULE_IDS differ from rules.json"


XFAIL = {}


def main():
    failed = 0
    for name, f in sorted(globals().items(), key=lambda kv: getattr(kv[1], "__code__", None) and kv[1].__code__.co_firstlineno or 0):
        if not name.startswith("test_"):
            continue
        try:
            f()
        except AssertionError as error:
            if name in XFAIL:
                print(f"XFAIL {name}: expected until {XFAIL[name]} ({str(error)[:90]})")
                continue
            print(f"FAIL {name}: {error}")
            failed += 1
            continue
        if name in XFAIL:
            print(f"FAIL {name}: unexpectedly passes, take it out of XFAIL ({XFAIL[name]})")
            failed += 1
        else:
            print("ok", name)
    print("FAILED" if failed else "ALL CHECKS PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
