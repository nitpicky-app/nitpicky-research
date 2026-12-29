"""The blind three-way page's bookkeeping. uv run --no-sync python -m nitpicky_eval.test_rw4_page"""
from collections import Counter

from nitpicky_eval import rw4_page as rw


def test_items_are_blind_and_balanced():
    outs = {"student": {k: f"s{k}" for k in range(40)}, "smaug": {k: f"m{k}" for k in range(40)}, "qwen": {k: f"q{k}" for k in range(40)}}
    srcs = {k: f"original {k}" for k in range(40)}
    items, key = rw.make(srcs, outs, list(range(40)), n=30, seed=1)
    assert len(items) == 30 and set(items[0]) == {"id", "original", "1", "2", "3"}
    assert all(sorted(key[i["id"]].values()) == ["qwen", "smaug", "student"] for i in items)
    # every model shows up in every slot, so no position wins by habit
    for slot in "123":
        assert len(Counter(key[i["id"]][slot] for i in items)) == 3
    for i in items:  # each slot holds that model's own text for that passage
        for slot in "123":
            assert i[slot][0] == {"student": "s", "smaug": "m", "qwen": "q"}[key[i["id"]][slot]]


def test_tally():
    key = {"a": {"1": "student", "2": "smaug", "3": "qwen"}, "b": {"1": "qwen", "2": "student", "3": "smaug"}}
    assert rw.tally({"a": "1", "b": "none"}, key) == Counter({"student": 1, "none": 1})
    assert rw.tally({"a": "3", "b": "3"}, key) == Counter({"qwen": 1, "smaug": 1})


def test_unrotate():
    item = {"1": "a", "2": "b", "3": "c"}
    shown = [item[str((s + 1) % 3 + 1)] for s in range(3)]  # what for_ai's rotated file prints as 1, 2, 3
    assert all(item[rw.unrotate(str(s + 1))] == shown[s] for s in range(3)) and rw.unrotate("none") == "none"


def test_reply():
    assert rw.read_reply("7: 2\n 8 - none\nnoise\n9: 3") == {"7": "2", "8": "none", "9": "3"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_rw4_page: ALL CHECKS PASSED")
