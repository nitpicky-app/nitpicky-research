"""Checks for the TTS bake-off scorer. Run: uv run --no-sync python -m nitpicky_eval.test_tts_bakeoff_score"""
from .tts_bakeoff_score import bootstrap_ci, score

KEY = {"files": {"f1": {"system": "a", "passage": "p1"}, "f2": {"system": "b", "passage": "p1"},
                 "f3": {"system": "a", "passage": "p2"}, "f4": {"system": "b", "passage": "p2"}}}


def r(file, rating, wrong=False):
    return {"passage": "p", "label": "A", "file": file, "rating": rating, "mispronounced": wrong}


def test_means_and_counts():
    got = score([r("f1", 4), r("f3", 2, True), r("f2", 5), r("f4", 5)], KEY)
    assert got["a"]["mean"] == 3 and got["a"]["n"] == 2 and got["a"]["mispronounced"] == 1
    assert got["b"]["mean"] == 5 and got["b"]["lo"] == got["b"]["hi"] == 5 and got["b"]["mispronounced"] == 0
    assert got["a"]["lo"] <= 3 <= got["a"]["hi"]


def test_unrated_clip_still_counts_a_mispronunciation():
    got = score({"ratings": [r("f1", None, True), r("f3", 4)]}, KEY)  # the pasted object form, one clip unrated
    assert got["a"]["n"] == 1 and got["a"]["mean"] == 4 and got["a"]["mispronounced"] == 1


def test_bootstrap_interval_is_inside_the_range():
    lo, hi = bootstrap_ci([1, 2, 3, 4, 5, 5, 4, 3])
    assert 1 <= lo < hi <= 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
