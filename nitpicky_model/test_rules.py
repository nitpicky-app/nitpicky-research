"""Per-rule tests of the Python reference.

For EVERY rule in extension/public/rules.json, its example is run through the reference path (nitpicky_eval.rules_examples: the desk tier for
desktop rules, the browser tier for browser rules, both for a rule in both apps), with the rule on and with it off, honouring the example's
`isolate`, `tier` and `fed` keys. The outputs must equal the file's example.on / example.off. A rule whose example does not hold on the
browser tier has an `example.browser` part ({text, on, off, optional isolate / fed}) that the browser tier uses instead; there is no skip.

  - test_every_example_holds:  desk and browser outputs equal the file, per rule (prints the per-tier pass counts)
  - test_one_switch_one_change: with rule R off, every OTHER rule's example text (its own on-state, so default) comes out as it does by default,
    except where R legitimately acts on that text (the documented CROSS list: another rule's example that contains R's own slip). Any other
    difference is a switch that leaks.

uv run --extra models python -m nitpicky_model.test_rules            (examples, then the one-switch check)
uv run --extra models python -m nitpicky_model.test_rules examples
uv run --extra models python -m nitpicky_model.test_rules ids        (every example's on-run suggestions carry the rule's id; rule-ids.json is current)
uv run --extra models python -m nitpicky_model.test_rules leaks
uv run --extra models python -m nitpicky_model.test_rules defaults      (about 200 rows each of dev and casual-real-dev, desk path, no overrides, against runs/ship.desk.*)
Models load once (about a minute); no cache file of the shipped references is touched.
"""
import json
import sys

from nitpicky_model import rules

_session = None
_saved = None


def setup_module():
    """pytest only: the session runs under the scoring switches (the spelling-dialect fix off); later test files need the shipped ones back."""
    global _saved
    from nitpicky_eval import ship
    _saved = ship.saved_globals()
    _saved.__enter__()


def teardown_module():
    _saved.__exit__(None, None, None)


def session():
    global _session
    if _session is None:
        from nitpicky_eval import rules_examples as re_
        _session = re_.Session([t for r in rules.load() for t in re_.texts_of(r)])
    return _session


def example_results():
    """{id: {tier: (ok, got, want)}} for every rule, from the reference path."""
    from nitpicky_eval import rules_examples as re_
    out = {}
    for r in rules.load():
        res = re_.both(session(), r["example"]["text"], r)
        out[r["id"]] = {}
        for tier, (on, off) in res.items():
            ex = re_.example_for(r, tier)
            out[r["id"]][tier] = (on == ex["on"] and off == ex["off"], (on, off), (ex["on"], ex["off"]))
    return out


def test_every_example_holds():
    got = example_results()
    bad = []
    count = {"desk": [0, 0], "browser": [0, 0]}
    for r in rules.load():
        want_tiers = {"desk"} | ({"browser"} if "browser" in r["apps"] else set())
        assert set(got[r["id"]]) == want_tiers, (r["id"], "tiers run", sorted(got[r["id"]]), "expected", sorted(want_tiers))
        for tier, (ok, have, want) in got[r["id"]].items():
            count[tier][1] += 1
            count[tier][0] += ok
            if not ok:
                bad.append(f"{r['id']} [{tier}]: got on={have[0]!r} off={have[1]!r}; file has on={want[0]!r} off={want[1]!r}")
        ex = r["example"]
        for tier in want_tiers:  # every tier's own example must show the toggle (on differs from off): no silent example
            e = ex.get("browser", ex) if tier == "browser" else ex
            if "on" in e:
                assert e["on"] != e["off"], (r["id"], tier, "on and off are the same")
    print(f"examples: desk {count['desk'][0]} of {count['desk'][1]} pass, browser {count['browser'][0]} of {count['browser'][1]} pass")
    assert not bad, "\n".join(bad)


# Every suggestion carries "rule", the id of the layer that made it (nitpicky_model/provenance.py).
# The "voice" rules are guards: their example's on-state is the text left as written, so no suggestion of the on-run can carry their id (the edit they
# hold back is the off-run's, made by another layer). context and channel are not layers: they choose which candidate the spelling layer (and, on
# desktop, the masked-LM check) puts, so the edit is that layer's. Every other rule's on-run has a suggestion with its own id.
NO_OWN_SUGGESTION = {"context": "ranks the candidates of the spelling layer, whose edit it is", "channel": "picks the candidate for the spelling layer, whose edit it is"}


def test_every_example_has_its_rule_id():
    """The on-run of every producing rule's example has a suggestion with the rule's id; and rule-ids.json (what the JS and Rust tests compare their
    own suggestions with) is what the Python reference gives now."""
    from nitpicky_eval import rules_examples as re_
    fixture = json.loads(re_.IDS_JSON.read_text(encoding="utf-8"))
    bad, checked = [], 0
    for r in rules.load():
        got = re_.ids_of(session(), r)
        if got != fixture.get(r["id"]):
            bad.append(f"{r['id']}: rule-ids.json is stale: {got} vs {fixture.get(r['id'])}")
        if r["group"] == "voice" or r["id"] in NO_OWN_SUGGESTION:
            continue
        for tier, made in got.items():
            found = made["suggestions"]
            checked += 1
            if r["id"] not in {x[3] for x in found}:
                bad.append(f"{r['id']} [{tier}]: suggestions {found} carry no suggestion with its id")
    print(f"rule ids: {checked} (rule, tier) examples carry their own id; {sum(r['group'] == 'voice' for r in rules.load())} guards and {len(NO_OWN_SUGGESTION)} candidate rules have none by design")
    assert not bad, "\n".join(bad)


# A rule R switched off may change another rule's example when that example's text contains R's own slip as well (the examples are real
# sentences; several hold a second slip). Each entry: (rule switched off, text owner) -> why. Anything else that moves is a leak.
CROSS = {
    # the same slip is also fixed by the grammar model (overlap): off, the example's other slip is left to the other layer or missed
    ("grammar-model", "capitals"): "the model also lowercases-to-capital 'i'",
    ("grammar-model", "title"): "the model also fixes 'mr smith'",
    ("grammar-model", "stray-quote"): "the model also drops the stray closing quote",
    ("easy-model", "split-stops"): "the easy model also splits the run-on of two sentences",
    ("real-words", "context"): "the real-word pass is what fixes 'cach' on desktop when the context-ranked spelling is not the one chosen",
    ("missing-words", "change-limit"): "the example's text lacks 'to' as well; the insert pass adds it",
    ("word-swaps", "missing-words"): "the example's text needs 'to' inserted; with word-swaps off a swap to 'going' gets through",
    # one layer's feature lives inside another layer: switching the layer switches the feature
    ("spelling", "channel"): "channel is the spelling layer's candidate picker",
    ("spelling", "spell-first"): "spell-first is a spelling-layer order rule",
    ("contractions", "contractions-missing-apostrophe"): "the older toggle is the parent of the apostrophe rule: off there, off here",
    ("channel", "spell-first"): "spell-first's example needs channel's candidate for 'dotn'",
    ("context", "risky"): "context ranks the spelling layer's candidates, 'aprodites' gets another candidate",
    ("context", "overreg"): "the same for 'runned'",
    # two rules whose examples are the same text (a run-on without a final stop)
    ("run-ons", "long-sentences"): "same text",
    ("long-sentences", "run-ons"): "same text",
    ("final-stop", "run-ons"): "the example has no final stop either",
    ("final-stop", "long-sentences"): "the example has no final stop either",
    ("final-stop", "lower-guard"): "the example has no final stop either",
}


def leaks(only=None):
    """[(off, owner, default, changed)] for R off against the default output of every other rule's example (desk tier, rule's own on-state, no isolate)."""
    from nitpicky_eval import rules_examples as re_
    s, found = session(), []
    allr = rules.load()
    default = {r["id"]: s.run(r["example"]["text"], "desk", {}, r["example"].get("fed")) for r in allr if r["example"].get("tier") != "thorough"}
    for r in allr:
        if only and r["id"] not in only:
            continue
        for o in allr:
            if o["id"] == r["id"] or o["id"] not in default:
                continue
            got = s.run(o["example"]["text"], "desk", {r["id"]: False}, o["example"].get("fed"))
            if got != default[o["id"]]:
                found.append((r["id"], o["id"], default[o["id"]], got))
    return found


def test_one_switch_one_change():
    found = leaks()
    print(f"one switch, one change: {len(found)} (rule off, other example) pairs differ from the default output")
    for off, owner, d, g in found:
        print(f"   {off} off, {owner}'s text: {d!r} -> {g!r}" + ("" if (off, owner) in CROSS else "   <- not in CROSS"))
    new = [(o, w) for o, w, _, _ in found if (o, w) not in CROSS]
    assert not new, f"switches that change another rule's example: {new}"


def defaults(n=200, sets=("dev", "casual-real-dev")):
    """Defaults unchanged: a sample of about n rows per set (every k-th row) through the desk path with NO overrides, against runs/ship.desk.<set>.json
    (what `ship check desk <set> <file>` compares; its length check needs the whole set, so ship.differ is called on the same sample of the reference)."""
    import json
    from pathlib import Path

    from nitpicky_eval import rules_examples as re_
    from nitpicky_eval import ship
    from nitpicky_eval.pf import rows_of
    total = [0, 0]
    for name in sets:
        rows = [r["text"] for r in rows_of(name)]
        ref = json.loads(Path(f"runs/ship.desk.{name}.json").read_text(encoding="utf-8"))
        assert len(ref) == len(rows), (name, len(ref), len(rows))
        step = max(1, len(rows) // n)
        pick = list(range(0, len(rows), step))
        s = re_.Session([rows[i] for i in pick])
        got = [s.run(rows[i], "desk", {}) for i in pick]
        k, m = ship.differ([ref[i] for i in pick], got)
        print(f"{name}: differ {k} of {m} (every {step}th row of {len(rows)})", flush=True)
        for i, g in zip(pick, got):
            if g != ref[i]:
                print(f"   row {i}: {g!r} vs {ref[i]!r}")
        total[0] += k
        total[1] += m
    assert total[0] == 0, f"defaults changed: {total[0]} of {total[1]} sampled texts differ from runs/ship.desk.*"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    failed = 0
    tests = {"examples": [test_every_example_holds], "ids": [test_every_example_has_its_rule_id], "leaks": [test_one_switch_one_change], "defaults": [defaults], "all": [test_every_example_holds, test_every_example_has_its_rule_id, test_one_switch_one_change]}[cmd]
    for f in tests:
        try:
            f()
            print("ok", f.__name__)
        except AssertionError as error:
            print(f"FAIL {f.__name__}:\n{error}")
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
