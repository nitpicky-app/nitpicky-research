from nitpicky_eval.rvt import alternatives

SRC = "The meeting, which had been planned for a long time by the committee, was finally held on Monday in the town hall."


def test_alternatives():
    good1 = "The committee had planned the meeting for a long time, and it was finally held on Monday in the town hall."
    good2 = "Long planned by the committee, the meeting was finally held on Monday in the town hall."
    bad = SRC  # unchanged: fails rewrite.passes
    assert alternatives(SRC, [bad, bad]) == []
    assert alternatives(SRC, [bad, good1]) == [good1]
    two = alternatives(SRC, [good1, good2, good1, bad])
    assert sorted(two) == sorted([good1, good2]) and len(two) == 2




def test_rv22_sign_and_tally(tmp=None):
    import json
    import tempfile
    from pathlib import Path
    from nitpicky_eval import rv22
    assert rv22.sign_p(0, 0) == 1.0 and rv22.sign_p(5, 5) == 1.0 and rv22.sign_p(20, 4) < 0.01
    d = Path(tempfile.mkdtemp())
    rv22.KEY = d / "key.json"
    items = {"rv22-p1-x": {"passage": "x", "A": "new", "B": "old"}, "rv22-shared-y": {"passage": "y", "A": "old", "B": "new"},
             "rv22-check10-z": {"attention": "A"}}
    rv22.KEY.write_text(json.dumps({"items": items}))
    for n, voice in enumerate(("A", "B")):
        (d / f"r{n}.json").write_text(json.dumps({"rv22-p1-x": {"voice": "A"}, "rv22-shared-y": {"voice": "B"}, "rv22-check10-z": {"voice": "A"}}))
    rep = rv22.tally([d / "r0.json", d / "r1.json"])
    assert rep["kept_raters"] == 2 and rep["new"] == 4 and rep["old"] == 0 and rep["kappa_pairs"]


def test_llama_server_env_and_build_alias():
    import os
    import shutil
    from nitpicky_eval import rv
    from nitpicky_eval.rewrite import MODELS
    from nitpicky_eval.rvt import build_alias
    old = os.environ.pop("LLAMA_SERVER", None)
    try:
        assert rv.server_bin() == shutil.which("llama-server")  # unset: today's behaviour
        os.environ["LLAMA_SERVER"] = "data/llama-b12855/llama-server.exe"
        assert rv.server_bin() == os.path.abspath("data/llama-b12855/llama-server.exe")
    finally:
        os.environ.pop("LLAMA_SERVER", None)
        if old is not None:
            os.environ["LLAMA_SERVER"] = old
    build_alias("nitpicky-rewriter-1.7b-b12855", 12855)
    assert MODELS["nitpicky-rewriter-1.7b-b12855"] is MODELS["nitpicky-rewriter-1.7b"]
    try:
        build_alias("nitpicky-rewriter-1.7b-b99999", 12144)
        raise AssertionError("a run tagged with another build must refuse")
    except SystemExit:
        pass
    assert "nitpicky-rewriter-1.7b-b99999" not in MODELS


if __name__ == "__main__":
    test_alternatives(), test_rv22_sign_and_tally(), test_llama_server_env_and_build_alias()
    print("ok")
