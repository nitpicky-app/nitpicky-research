"""Self-check for nitpicky_data.rv_filters. uv run --no-sync python -m nitpicky_data.test_rv_filters"""
from nitpicky_data.rv_filters import aligned_pairs, aligned_score, bucket, change_share, clean_output, context_of, register_drift, tidy_context


def test_bucket_edges():
    assert bucket(0.0) == "low" and bucket(0.249) == "low"
    assert bucket(0.25) == "mid" and bucket(0.499) == "mid"
    assert bucket(0.5) == "high" and bucket(1.2) == "high"
    assert abs(change_share("a b c d", "a b x d") - 0.25) < 1e-9


def test_register_drift_person_shift():
    src = "He defined a friend as someone that the individual cared about."
    assert "person" in register_drift(src, "He said that a friend is someone that you care about.")
    assert register_drift(src, "He defined a friend as someone the individual cared about.") == []
    # a person class the writer used, dropped by the rewrite, is a shift too
    assert "person" in register_drift("We left at noon and got home late.", "The group left at noon and got home late.")


def test_register_drift_contractions_and_slang():
    assert "contractions" in register_drift("It is not clear what he will do.", "It's not clear what he'll do.")
    # one more contraction in text that already has some is allowed
    assert "contractions" not in register_drift("I don't know what it is.", "I don't know what it's about.")
    assert "contractions" in register_drift("I don't know what it is.", "I don't know what it's or what they're.")
    assert "informal" in register_drift("The results were very good.", "The results were pretty awesome.")
    assert "stiffer" in register_drift("I don't think it's here, it can't be.", "I do not think it is here; it cannot be.")
    assert "informal" not in register_drift("It was really cold.", "It was really very cold.")  # soft markers need two


def test_aligned_score_max_over_premises_min_over_hypotheses():
    split = lambda t: [s.strip() + "." for s in t.split(".") if s.strip()]
    src, out = "A rose. B fell.", "A rose and B fell."
    pairs = aligned_pairs(src, out, split)
    # out -> src: 1 hypothesis (merged) x premises (whole src + 2 sentences); src -> out: 2 hypotheses x premise (whole out only)
    assert len(pairs) == 3 + 2
    probs = []
    for premise, hyp, direction, h in pairs:
        if direction == "fwd":  # src premises, out's merged sentence: only the whole passage entails it
            probs.append(0.9 if premise == src else 0.2)
        else:
            probs.append(0.8 if hyp == "A rose." else 0.6)
    assert abs(aligned_score(pairs, probs) - 0.6) < 1e-9  # the weakest dropped-fact check decides
    assert aligned_score(pairs, [0.9] * len(pairs)) == 0.9


def test_context_of():
    units = ["First one. Second one here.", "The passage.", "Next bit. And more."]
    assert context_of(units, 1) == "Second one here. [*] Next bit."
    assert context_of(units, 0) == "[*] The passage."
    assert context_of(["Only."], 0) == ""


def test_clean_output():
    assert clean_output("Here is the rewritten text:\n\nIt rained   all day.") == "It rained all day."
    assert clean_output('"It rained all day."') == "It rained all day."
    assert clean_output('He said "no" and "yes".') == 'He said "no" and "yes".'


def test_tidy_context():
    assert tidy_context("III [*] He proposed to his family, at last.") == "[*] He proposed to his family, at last."
    assert tidy_context("CHAPTER V [*] The end.") == ""
    assert tidy_context("It rained all day long. [*] Then it stopped.") == "It rained all day long. [*]"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
