"""Held to the repo's own checks: force_dpo_checks.passes == nitpicky_eval.rewrite.passes on saved RS2b rewrites, and the meaning / style
scores are the same as rw1's (the meaning with its own sentence split, so close, not equal, on odd punctuation).
uv run --no-sync python training/test_force_dpo.py
"""
import json
import sys
from pathlib import Path
from unittest import SkipTest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parent.parent)]
import force_dpo_checks as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/rv/rs2b/job2"


def saved(n=400):
    dev = {r["id"]: r["text"] for r in map(json.loads, (OUT / "dev.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = [json.loads(l) for l in (OUT / "out/RS2b.first.dev.jsonl").read_text(encoding="utf-8").splitlines()]
    rows += [json.loads(l) for l in (OUT / "out/RS2b.s14.dev.jsonl").read_text(encoding="utf-8").splitlines()]
    return [(dev[r["id"]], r["out"]) for r in rows][:n] + [(dev[r["id"]], r["out"]) for r in rows][-n:]


def test_passes_equals_the_repos_passes():
    from nitpicky_eval.rewrite import added_style_tells, passes
    pairs = saved()
    assert len({F.passes(s, o) for s, o in pairs}) == 2, "the sample should hold both passes and fails"
    assert [F.passes(s, o) for s, o in pairs] == [passes(s, o) for s, o in pairs]
    assert [F.added_style_tells(s, o) for s, o in pairs] == [added_style_tells(s, o) for s, o in pairs]


def test_meaning_and_style_match_rw1():
    from nitpicky_eval import rw1
    if not ((ROOT / rw1.NLI).exists() and (ROOT / rw1.STYLE).exists()):
        raise SkipTest("the meaning and style models (data/models/rw1) are not on this machine")
    m = F.Meaning(str(ROOT / rw1.NLI), str(ROOT / rw1.STYLE))
    pairs = [("The meeting starts in the evening, so we can drive there after work.", "The meeting starts in the morning, so we can drive there after work."),
             ("The meeting starts in the evening, so we can drive there after work.", "The meeting is in the evening, so we can drive over after work."),
             ("He did not go. She stayed home.", "He stayed. She went home.")]
    got = m.checks(pairs)
    assert got[1]["meaning"] > 0.5 > got[0]["meaning"], got
    assert max(abs(a - b) for a, b in zip(rw1.style([p[0] for p in pairs], [p[1] for p in pairs]), [c["style"] for c in got])) < 1e-3
    assert max(abs(a - b) for a, b in zip([p for p in rw1.meaning([p[0] for p in pairs], [p[1] for p in pairs])], [c["meaning"] for c in got])) < 0.02


def _cand(out, changed, meaning=0.95, style=0.95, passes=True, hard=False):
    return {"out": out, "changed": changed, "meaning": meaning, "style": style, "passes": passes, "hard": hard}


def test_pairs_prefer_a_clearly_changed_faithful_candidate_over_a_barely_changed_one():
    import job_force_dpo as K
    row = {"id": "x", "text": "src text here", "group": "clunky"}
    cands = [_cand("same", 0.05), _cand("change a", 0.3, meaning=0.9), _cand("change b", 0.4, meaning=0.99), _cand("garbled", 0.5, meaning=0.1, passes=False), _cand("tiny", 0.15)]
    pairs = K.build_pairs(row, cands)
    assert [(p["type"], p["chosen"], p["rejected"]) for p in pairs] == [("B", "change b", "same"), ("F", "change b", "garbled")], pairs
    # nothing clearly changed that passes: no pair at all (never teach from a candidate the checks refuse)
    assert K.build_pairs(row, [_cand("same", 0.05), _cand("lost fact", 0.4, passes=False), _cand("drift", 0.4, style=0.5)]) == []
    # no barely-changed candidate: the source itself is the rejected side (type C)
    assert K.build_pairs(row, [_cand("change a", 0.3)])[0]["rejected"] == "src text here"


def test_clear_text_pairs_teach_restraint():
    import job_force_dpo as K
    row = {"id": "y", "text": "already fine", "group": "clear"}
    pairs = K.build_pairs(row, [_cand("light fix", 0.15), _cand("rewrote it all", 0.7)])
    assert [(p["type"], p["chosen"], p["rejected"]) for p in pairs] == [("O", "light fix", "rewrote it all")]
    assert K.build_pairs(row, [_cand("light fix", 0.15)]) == []


def test_caps_keep_c_and_o_in_proportion():
    import job_force_dpo as K
    pairs = [{"id": f"b{i}", "type": "B"} for i in range(80)] + [{"id": f"c{i}", "type": "C"} for i in range(60)] + [{"id": f"o{i}", "type": "O"} for i in range(60)]
    kept = K.cap_pairs(pairs, rules=((('C',), K.C_MAX), (('O',), K.O_MAX)))  # round 1's rules
    n = len(kept)
    share = lambda t: sum(p["type"] == t for p in kept) / n
    assert share("C") <= K.C_MAX + 0.02 and share("O") <= K.O_MAX + 0.02 and sum(p["type"] == "B" for p in kept) == 80, (n, share("C"), share("O"))


def test_verdict_needs_both_bars_for_greedy_and_seed_14():
    import job_force_dpo as K
    mk = lambda barely, usable: {f"{s}.{k}": {"barely_changed": barely, "usable": usable} for s in ("clunky", "dev") for k in ("first", "s14")}
    base = mk(0.30, 0.70)
    assert K.verdict({"RS2b": base, "A": mk(0.14, 0.69), "B": mk(0.10, 0.60)}, rnd=1)["winner"] == "A"
    v = K.verdict({"RS2b": base, "A": mk(0.16, 0.70), "B": mk(0.10, 0.66)}, rnd=1)  # A: barely not halved; B: usable 4 points down
    assert (v["status"], v["bars_met"]) == ("FAILED", False)
    s14_miss = {**mk(0.10, 0.70), "clunky.s14": {"barely_changed": 0.20, "usable": 0.70}}
    assert K.verdict({"RS2b": base, "A": s14_miss}, rnd=1)["status"] == "FAILED"


def test_slip_guard_equals_rs1_flags():
    import slip_guard as S
    from nitpicky_eval import rs1
    pairs = saved(300)
    fired = set()
    for s, o in pairs:
        got = S.flags(s, o)
        want = [f for f in rs1.flags(s, o, extended=True) if f not in ("qualifiers", "location")]
        assert sorted(got) == sorted(want), (s, o, got, want)
        fired.update(got)
    assert {"numbers", "certainty", "names"} <= fired, fired  # the sample exercises the guards, not just clean text


def _c2(out, changed, meaning=0.95, style=0.95, passes=True, hard=False, flags=()):
    return {**_cand(out, changed, meaning, style, passes, hard), "flags": list(flags)}


def test_slipped_count_takes_guard_flags_as_lists():
    # round 2 died here on the GPU machine: flags is a list, and sum() of a bare list crashed make_pairs
    import job_force_dpo as K
    cands = [_c2("flagged", 0.4, flags=["numbers"]), _c2("nli", 0.4, meaning=0.3), _c2("small", 0.1, flags=["numbers"]), _c2("ok", 0.4)]
    assert K.slipped_count(cands) == 2


def test_round2_pairs_reject_same_size_meaning_changes_and_need_a_stricter_chosen():
    import job_force_dpo as K
    row = {"id": "x", "text": "src text here", "group": "clunky"}
    ok = _c2("faithful", 0.35, meaning=0.8)
    # chosen needs NLI >= 0.7: a 0.6 candidate is refused even though round 1 would take it; a guard flag refuses too
    assert K.build_pairs2(row, [_c2("shaky", 0.4, meaning=0.6), _c2("flagged", 0.4, flags=["numbers"]), _c2("same", 0.0)]) == []
    # a similar-size candidate that changes the meaning is the rejected side (S), not the barely changed one
    pairs = K.build_pairs2(row, [ok, _c2("same", 0.05), _c2("slip nli", 0.4, meaning=0.3, passes=False), _c2("slip guard", 0.3, flags=["certainty"], passes=True),
                                 _c2("far slip", 0.9, meaning=0.1, passes=False)])
    assert [(p["type"], p["chosen"], p["rejected"]) for p in pairs] == [("S", "faithful", "slip guard"), ("S", "faithful", "slip nli")], pairs
    assert all(abs(p["change_chosen"] - p["change_rejected"]) <= K.MATCH_CHANGE for p in pairs)
    # no meaning-changing candidate of a similar size: a barely changed one (B), or the source (C)
    assert [(p["type"], p["rejected"]) for p in K.build_pairs2(row, [ok, _c2("same", 0.05), _c2("far slip", 0.9, meaning=0.1, passes=False)])] == [("B", "same")]
    assert [(p["type"], p["rejected"]) for p in K.build_pairs2(row, [ok])] == [("C", "src text here")]
    # a hard check alone makes a meaning-changing rejected side
    assert K.build_pairs2(row, [ok, _c2("tells", 0.3, hard=True)])[0]["rejected"] == "tells"
    # clear text: restraint pairs as in round 1, with the stricter chosen
    clear = {"id": "y", "text": "already fine", "group": "clear"}
    assert [p["type"] for p in K.build_pairs2(clear, [_c2("light fix", 0.15), _c2("rewrote it all", 0.7)])] == ["O"]
    assert K.build_pairs2(clear, [_c2("light fix", 0.15, meaning=0.6), _c2("rewrote it all", 0.7)]) == []
    # the barely changed pairs stay under 30% of all pairs
    pairs = [{"id": f"s{i}", "type": "S"} for i in range(60)] + [{"id": f"b{i}", "type": "B"} for i in range(40)] + [{"id": f"c{i}", "type": "C"} for i in range(40)] + [{"id": f"o{i}", "type": "O"} for i in range(20)]
    kept = K.cap_pairs(pairs, rules=((("B", "C"), K.BARELY_MAX), (("O",), K.O_MAX)))
    assert sum(p["type"] in ("B", "C") for p in kept) / len(kept) <= K.BARELY_MAX + 0.01 and sum(p["type"] == "S" for p in kept) == 60, len(kept)


def test_round2_verdict_adds_the_meaning_and_hard_fail_bars():
    import job_force_dpo as K
    mk = lambda barely, usable, mf, hf: {f"{s}.{k}": {"barely_changed": barely, "usable": usable, "meaning_fail": mf, "hard_fail": hf} for s in ("clunky", "dev") for k in ("first", "s14")}
    base = mk(0.30, 0.70, 0.05, 0.05)
    # A3 has A's round-1 failure (hard_fail up); A5 keeps boldness and faithfulness
    v = K.verdict({"RS2b": base, "A": mk(0.12, 0.77, 0.055, 0.09), "A3": mk(0.14, 0.76, 0.05, 0.09), "A5": mk(0.14, 0.75, 0.05, 0.05)}, rnd=2)
    assert (v["status"], v["winner"]) == ("PASSED", "A5") and not v["variants"]["A3"]["passed"], v
    # A itself (round 1) is never eligible; with nothing passing, the one with the fewest meaning / hard failures is kept for the record
    v = K.verdict({"RS2b": base, "A": mk(0.1, 0.8, 0.0, 0.0), "A3": mk(0.14, 0.76, 0.06, 0.09), "A5": mk(0.14, 0.75, 0.05, 0.07)}, rnd=2)
    assert (v["status"], v["winner"], v["bars_met"]) == ("FAILED", "A5", False), v
    # the seed-14 side counts too
    s14_hard = {**mk(0.14, 0.76, 0.05, 0.05), "dev.s14": {"barely_changed": 0.1, "usable": 0.76, "meaning_fail": 0.05, "hard_fail": 0.08}}
    assert K.verdict({"RS2b": base, "A3": s14_hard}, rnd=2)["status"] == "FAILED"


def test_quotes_come_back_word_for_word_only_when_it_is_clear_which_is_which():
    from gates import problems, restore_quotes
    src = 'The mayor said "we will not raise taxes this year" and left.'
    out = 'The mayor left after saying "we won\'t raise taxes this year".'
    fixed = restore_quotes(src, out)
    assert fixed == 'The mayor left after saying "we will not raise taxes this year".' and "quote_changed" not in problems(src, fixed)
    two = 'He wrote "the first plan is fine" and then "nobody asked me about it" that day.'
    assert restore_quotes(two, 'He wrote "the first plan is good" and "no one asked me about it" that day.') == 'He wrote "the first plan is fine" and "nobody asked me about it" that day.'
    # the source's curly marks or the rewrite's straight ones: the rewrite's own marks stay
    assert restore_quotes("She said \u201cgo home now\u201d to him.", 'She told him "go home right now".') == 'She told him "go home now".'
    # an inch mark, and text that starts halfway through a quote
    assert restore_quotes('A 6" pipe and a "very good one" here.', 'A 6" pipe with a "pretty good one" here.') == 'A 6" pipe with a "very good one" here.'
    mid = 'Enjoy it," said the message. "And now we go on to something new," it added.'
    assert restore_quotes(mid, 'Enjoy it," the message said. "And now we move on to something new," it added.') == 'Enjoy it," the message said. "And now we go on to something new," it added.'
    for s, o in ((two, 'He wrote "nobody asked me about it" and "the first plan is good" that day.'),  # swapped
                 (src, "The mayor said they won't raise taxes and left."),  # the quote is gone
                 (src, 'The mayor said "no" and "we won\'t raise taxes" and left.'),  # another number of quotes
                 (src, 'The mayor said "bananas are cheap" and left.'),  # not the same quote at all
                 ('"I am going home," she said.', 'She said, "I\'m going home."'),  # the mark inside the quote belongs to the new place
                 ("No quotes here.", "None here.")):
        assert restore_quotes(s, o) == o, (s, o, restore_quotes(s, o))


def test_round3_pairs_pit_a_changed_quote_against_the_same_rewrite_with_the_quote_back():
    import job_force_dpo as K
    row = {"id": "x", "text": "src text here", "group": "clunky"}
    ok = _c2("faithful", 0.35, meaning=0.9)
    raw = {**_c2("quote broken", 0.36, passes=False, hard=True), "restored": "faithful"}
    far = {**_c2("other quote broken", 0.34, passes=False, hard=True), "restored": "something else"}
    slip = _c2("slip", 0.45, meaning=0.3, passes=False)
    got = [(p["type"], p["chosen"], p["rejected"]) for p in K.build_pairs3(row, [ok, raw, far, slip])]
    assert got == [("Q", "faithful", "quote broken"), ("S", "faithful", "slip")], got  # one for the quote, one for the meaning
    # without a broken quote: round 2's pairs
    assert K.build_pairs3(row, [ok, slip]) == K.build_pairs2(row, [ok, slip])


def test_round3_verdict_allows_sampling_noise_but_not_a_real_rise():
    import job_force_dpo as K
    ids = lambda n, start=0: list(range(start, start + n))
    mk = lambda barely, usable, mf, hf: {f"{s}.{k}": {"n": 1000, "barely_changed": barely, "usable": usable, "meaning_fail": len(mf) / 1000, "hard_fail": len(hf) / 1000,
                                                      "meaning_fail_ids": mf, "hard_fail_ids": hf} for s in ("clunky", "dev") for k in ("first", "s14")}
    base = mk(0.30, 0.70, ids(50), ids(50))
    near = mk(0.14, 0.75, ids(50, 8), ids(55, 5))  # 5 in 1,000 more, mostly other passages: noise
    assert K.verdict({"RS2b": base, "A3": near}, rnd=3)["winner"] == "A3"
    assert K.verdict({"RS2b": base, "B5": mk(0.14, 0.75, ids(61), ids(50))}, rnd=3)["status"] == "FAILED"  # 1.1 points more
    assert K.verdict({"RS2b": base, "B5": mk(0.14, 0.75, ids(59), ids(50))}, rnd=3)["status"] == "FAILED"  # 0.9 points, but 9 to 0 is no noise
    assert K.verdict({"RS2b": base, "B5": mk(0.16, 0.75, ids(50), ids(50))}, rnd=3)["status"] == "FAILED"  # boldness still has to halve
    # several pass: the one with the fewest meaning and hard failures
    v = K.verdict({"RS2b": base, "A3": near, "B5": mk(0.14, 0.75, ids(40), ids(45)), "B10": mk(0.10, 0.8, ids(48), ids(50))}, rnd=3)
    assert (v["status"], v["winner"]) == ("PASSED", "B5"), v


def test_the_dpo_loop_runs_under_a_grad_scaler():
    import torch
    import dpo_core
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from run_state import prompt
    folder = ROOT / "data/models/b2/onnx-community/Qwen3-1.7B-ONNX"
    if not folder.exists():
        raise SkipTest(f"{folder} is not on this machine")
    tok = AutoTokenizer.from_pretrained(str(folder))
    tok.pad_token = tok.pad_token or tok.eos_token
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256))

    def encode(tok, row):
        asked = tok(prompt(row["input"])).input_ids
        answer = tok(" " + row["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        return asked + answer, [-100] * len(asked) + answer
    pairs = [{"input": f"She go home {k}.", "chosen": f"She goes home {k}.", "rejected": f"She elegantly proceeds homeward {k}."} for k in range(24)] * 4
    stats = dpo_core.train(model, list(model.parameters()), tok, encode, pairs, lr=3e-3, warmup=1, device="cpu", log=lambda s: None, scaler=torch.amp.GradScaler("cpu"))
    assert stats["last"] < stats["first"] and stats["acc"] > 0.5, stats


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
