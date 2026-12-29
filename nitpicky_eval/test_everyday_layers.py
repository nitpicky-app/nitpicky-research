"""Self-check for nitpicky_eval/everyday_layers.py (python -m nitpicky_eval.test_everyday_layers, or pytest)."""
from nitpicky_eval import everyday_layers as el
from nitpicky_eval import everyday_mlm as mx


def test_lowercase_guard_undoes_12b_capitals():
    el.setup()
    # flag 1 on the 12B's own edits: all-lowercase chat keeps no capital the 12B added; text with capitals keeps them
    assert el.spelled("i think its fine", "I think it's fine", ("i think its fine", 0), spelling=False) == "i think it's fine"
    assert el.spelled("Then i went home", "Then I went home", ("Then i went home", 0), spelling=False) == "Then I went home"


def test_set_names_route():
    assert el.ours("12b-dev") and el.ours("thorough-bea19-dev") and not el.ours("dev") and not el.ours("kinds-dev")
    assert mx.pairs is el.pairs and el.rule({"dev": 40, "bea19-dev": 60, "conll14": 60, "voice": 1.4, "casual": 4.5},
                                            {"dev": 43, "bea19-dev": 59, "conll14": 59, "voice": 2.4, "casual": 5.0})[0]
    assert not el.rule({"dev": 40, "bea19-dev": 60, "conll14": 60, "voice": 1.4, "casual": 4.5},
                       {"dev": 43, "bea19-dev": 59, "conll14": 59, "voice": 2.4, "casual": 5.1})[0]


if __name__ == "__main__":
    test_set_names_route()
    test_lowercase_guard_undoes_12b_capitals()
    print("ok")
