from nitpicky_eval.mustfix import fixed


def test_fixed():
    t = "He go to school by the bus ."
    assert fixed(t, "He goes to school by the bus .", (1, 2, "goes"))
    assert not fixed(t, t, (1, 2, "goes"))
    assert not fixed(t, "He went to school by the bus .", (1, 2, "goes"))
    assert fixed(t, "He goes to school by bus .", (5, 6, ""))            # a deletion
    assert not fixed(t, "He goes to school by the bus .", (5, 6, ""))
    assert fixed("I like bus .", "I like the bus .", (2, 2, "the"))        # an insertion
    assert not fixed("I like bus .", "I like a bus .", (2, 2, "the"))
