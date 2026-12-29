"""Self-check for nitpicky_eval/everyday_commas.py (no models): spots and the decisions on a fake pass.
python -m nitpicky_eval.test_everyday_commas"""
from nitpicky_eval.everyday_commas import DEFAULT, apply_decisions, parallel, spots


def spot(k, kind="comma", stop=0.9, left="main", right="main", q=False, quote=False, nl=4, nr=6, nxt="it"):
    return {"k": k, "kind": kind, "stop": stop, "cap": stop, "q": q, "left": left, "right": right, "cleft": left, "cright": right,
            "nl": nl, "nr": nr, "quote": quote, "lower": False, "thanks": False, "next": nxt}


def main():
    text = "Thanks for your letter, it was great to hear from you."
    words = text.split()
    assert (3, "comma") in spots(words) and (2, "fused") in spots(words), spots(words)
    assert max(k for k, _ in spots(words)) == len(words) - 2  # nothing after the last word
    assert apply_decisions(text, [spot(3)], DEFAULT) == "Thanks for your letter. It was great to hear from you."
    assert apply_decisions(text, [spot(3, stop=0.4)], DEFAULT) == text  # under t_comma
    assert apply_decisions(text, [spot(3, left=None)], DEFAULT) == text  # "If you come, I'll go": no main clause on the left
    assert apply_decisions(text, [spot(3, right="imperative")], DEFAULT) == text
    assert apply_decisions(text, [spot(3, right="imperative")], {**DEFAULT, "imperative": True}) != text
    assert apply_decisions(text, [spot(3, quote=True)], DEFAULT) == text  # dialogue left alone
    assert apply_decisions(text, [spot(2, kind="fused")], DEFAULT) == text  # fused spots off by default
    assert apply_decisions(text, [{**spot(3), "judge": 0.2}], {**DEFAULT, "t_judge": 0.5}) == text  # the judge says keep
    assert apply_decisions(text, [{**spot(3), "judge": 0.9}], {**DEFAULT, "t_judge": 0.5}) != text
    assert parallel("No, no, nothing is proved", "nothing is known.") and not parallel("Thanks for your letter", "it was great.")
    assert apply_decisions(text, [{**spot(3), "par": True}], {**DEFAULT, "no_parallel": True}) == text
    assert apply_decisions(text, [{**spot(3), "cut_min": 2}], {**DEFAULT, "min_cut": 3}) == text  # "No, no, nothing..."
    assert apply_decisions(text, [spot(3, nxt="that")], {**DEFAULT, "that_sub": True}) == text
    q = "But can you believe it, it was closed."
    assert apply_decisions(q, [spot(4, q=True)], DEFAULT) == "But can you believe it? It was closed."
    print("everyday_commas self-check passed")


if __name__ == "__main__":
    main()
