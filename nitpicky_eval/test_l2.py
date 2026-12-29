"""uv run --no-sync python -m nitpicky_eval.test_l2  (the vote grid and its rule)"""
from pathlib import Path

from .baselines import MODELS
from .ensemble import vote
from .l2_score import GRID, pick

BENCHES = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev", "conll14", "voice", "casual", "bea19-test")


def row(bea, cweb, gmeg, members):
    return {"bea19-dev": bea, "cweb-tune": cweb, "gmeg-wiki-dev": gmeg, "members": members}


def main():
    assert len(GRID) == 9, GRID
    for name in GRID:
        cfg = MODELS[name]
        assert cfg["kind"] == "ensemble", name
        for member in cfg["members"]:
            for bench in BENCHES:
                assert Path(f"runs/{member}.{bench}.progress.jsonl").exists(), (name, member, bench)
    assert MODELS["l2-w6-n4"]["members"].count("llm-probe-gemma4-12b") == 2
    # A member listed twice counts twice.
    assert vote("She go home.", ["She goes home.", "She goes home.", "She go home."], 2) == "She goes home."
    assert vote("She go home.", ["She goes home.", "She goes home.", "She go home."], 3) == "She go home."
    assert pick({"a": row(61.5, 61.0, 65.0, 6)}, 61.73, 60.01) == "a"
    assert pick({"a": row(60.9, 70.0, 70.0, 3)}, 61.73, 60.01) is None  # fails the BEA dev bar
    assert pick({"a": row(61.2, 60.0, 64.0, 3)}, 61.73, 60.01) is None  # mean 61.73 < 62.23
    # Within 0.3 of the best mean and fewer models: the smaller vote wins; 0.4 behind: the best mean wins.
    assert pick({"a": row(62.0, 62.0, 65.0, 6), "b": row(61.5, 62.0, 64.9, 3)}, 61.73, 60.01) == "b"
    assert pick({"a": row(62.0, 62.0, 65.0, 6), "b": row(61.5, 61.4, 64.9, 3)}, 61.73, 60.01) == "a"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
