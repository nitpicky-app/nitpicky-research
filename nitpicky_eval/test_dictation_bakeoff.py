"""Checks for the dictation bake-off. Run: uv run --no-sync python -m nitpicky_eval.test_dictation_bakeoff"""
from .dictation_bakeoff import pick, wer


def m(id, wer_, sec, desktop=True, extension=False):
    return {"id": id, "werClean": wer_, "werOther": wer_, "seconds": sec, "desktop": desktop, "extension": extension}


def ids(entries, app):
    return [e["id"] for e in entries if app in e["apps"]]


def test_wer():
    assert wer("the cat sat", "the cat sat") == 0
    assert abs(wer("the cat sat", "a cat sat") - 1 / 3) < 1e-9
    assert wer("Hello, world.", "hello world") == 0
    assert wer("it's fine", "it's fine!") == 0  # apostrophes stay, other punctuation goes
    assert wer("a b", "") == 1.0


def test_pick_limits():
    # five models, each better than the one before and slower: none dominated
    rs = [m(f"m{i}", 10 - i, 0.5 + 0.2 * i, extension=True) for i in range(5)]
    got = pick(rs)
    assert len(ids(got, "desktop")) <= 3 and len(ids(got, "extension")) <= 2, got
    assert {e["role"] for e in got if "desktop" in e["apps"]} <= {"balanced", "accurate", "fast"}
    assert {e["role"] for e in got if "extension" in e["apps"]} <= {"small", "balanced"}


def test_pick_drops_dominated():
    got = pick([m("good", 5, 1.0), m("worse-and-slower", 6, 1.5), m("worse-same-speed", 7, 1.0), m("fast", 8, 0.4)])
    assert "worse-and-slower" not in ids(got, "desktop") and "worse-same-speed" not in ids(got, "desktop")
    assert ids(got, "desktop") == ["good", "fast"] or set(ids(got, "desktop")) == {"good", "fast"}


def test_pick_default_speed():
    # the default is the most accurate model within 2.0 s
    got = pick([m("slow-best", 3, 5.0), m("ok", 5, 1.9), m("fast", 8, 0.4)])
    assert [e["id"] for e in got if e["role"] == "balanced"] == ["ok"]
    assert [e["id"] for e in got if e["role"] == "accurate"] == ["slow-best"]
    assert [e["id"] for e in got if e["role"] == "fast"] == ["fast"]
    try:
        pick([m("a", 3, 2.1), m("b", 4, 5.0)])
    except ValueError:
        pass
    else:
        raise AssertionError("a default slower than 2.0 s per 10 s must be refused")


def test_pick_extension_only_models():
    got = pick([m("desk", 4, 1.0), m("web-small", 7, 0.8, desktop=False, extension=True), m("web-big", 5, 1.5, desktop=False, extension=True)])
    assert ids(got, "desktop") == ["desk"]
    assert [e["id"] for e in got if e["role"] == "small"] == ["web-small"]
    assert [e["id"] for e in got if "extension" in e["apps"] and e["role"] == "balanced"] == ["web-big"]


if __name__ == "__main__":
    test_wer()
    test_pick_limits()
    test_pick_drops_dominated()
    test_pick_default_speed()
    test_pick_extension_only_models()
    print("ALL CHECKS PASSED")
