import os
import random

from nitpicky_data.rv_train import mix, pref_mix


def rows(n, origin, ctx=True, **extra):
    return [{"input": f"{origin} {k}", "target": f"{origin} t{k}", "origin": origin, "change_bucket": "mid",
             **({"context": "a [*] b"} if ctx else {}), **extra} for k in range(n)]


def test_mix_shares_drops_and_context():
    pools = {"smaug": rows(500, "smaug"), "recon": rows(100, "recon") + rows(50, "recon", below_floor=True) + rows(30, "recon", kind="nominal"),
             "revisions": rows(200, "rev", ctx=False) + rows(20, "rev", ctx=False, default_mix=False)}
    out = mix(pools, random.Random(1))
    origins = [r["origin"] for r in out]
    assert origins.count("recon") == 100 and origins.count("smaug") == 100 and origins.count("rev") == 50
    assert not any(r.get("below_floor") or r.get("kind") == "nominal" or r.get("default_mix") is False for r in out)
    assert all(r["amount"] == "mid" for r in out)
    assert sum(bool(r.get("context")) for r in out) == 125  # half of 250


def test_prompt_amount_line():
    import sys
    sys.path.insert(0, "training")
    from run_state import prompt
    os.environ["TASK"] = "rewrite"
    try:
        assert prompt("Hi.") == "Rewrite this text so it reads more clearly, in the writer's own voice: Hi.\nRewritten:"
        assert prompt("Hi.", "x [*]", "low").startswith("Context: x [*]\nChange: low\nRewrite this text")
    finally:
        os.environ.pop("TASK")


def test_pref_mix():
    on = [{"input": "a", "chosen": "b", "rejected": "c", "reason": "meaning", "change_bucket": "low"}] * 5
    lamp = [{"input": "a", "chosen": "b", "rejected": "a", "reason": "lamp_span", "change_bucket": b} for b in ("low", "mid", "high")] * 4
    lamp += [{"input": "a", "chosen": "b..", "rejected": "a", "reason": "lamp_span", "change_bucket": "low"},
             {"input": "a", "chosen": "b", "rejected": "a", "reason": "lamp_paragraph", "change_bucket": "low"}]
    out = pref_mix(on + lamp, random.Random(0), lamp_n=100)
    assert len(out) == 5 + 8 and all(r["change_bucket"] != "high" and ".." not in r["chosen"] and r["reason"] != "lamp_paragraph" for r in out)
    assert all(r["amount"] == r["change_bucket"] for r in out)


if __name__ == "__main__":  # no pytest in the test machine env: python -m nitpicky_data.test_rv_train
    test_mix_shares_drops_and_context(), test_prompt_amount_line(), test_pref_mix()
    print("ok")
