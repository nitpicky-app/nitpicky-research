"""Self-check for training/gates.py ("cannot" is a negation; a dropped year may become "the following year").
python -m nitpicky_eval.test_gates"""
from training.gates import negation_changed, problems


def test_cannot_is_a_negation():
    assert not negation_changed("I can't go.", "I cannot go.")
    assert not negation_changed("I can't go.", "I can not go.")
    assert not negation_changed("I won't go.", "I will not go.")
    assert negation_changed("I can't go.", "I can go.")
    assert negation_changed("I cannot go.", "I can go.")
    assert negation_changed("It is fine.", "It is cannot fine.")


def test_a_dropped_year_may_become_the_following_year():
    base = "He lost in 2006 and won in 2007."
    assert problems(base, "He lost in 2006 and won the following year.") == []
    assert problems(base, "He lost in 2006 and won the next year.") == []
    assert problems(base, "He lost in 2006 and won a year later.") == []
    assert problems(base, "He lost in 2006 and won The Following Year.") == []
    assert "numbers_lost" in problems(base, "He lost in 2006 and won later.")  # no phrase
    assert "numbers_lost" in problems("He won in 2007.", "He won the following year.")  # 2006 is not there
    assert "numbers_lost" in problems(base, "He lost and won the following year.")  # 2006 not kept (and 2006 itself lost)
    three = "In 2006, 2007 and 2008 he won."
    assert "numbers_lost" in problems(three, "In 2006 he won, the next year too, and a year later again.")  # 2008's 2007 is gone
    assert problems("In 2006 and 2007 he won the cup for the club.", "In 2006 he won the cup for the club and the next year too.") == []
    assert problems("In 2006 and 2007 and 1999 he won the cup for us.", "In 2006 he won the cup for us the next year, and in 1999.") == []
    assert "numbers_lost" in problems("In 2005, 2006, 2007 he won.", "In 2005 he won, the next year, and the following year too.")  # 2006 lost, its 2005 kept but 2007 needs 2006
    assert problems("It cost 2007 dollars in 2006.", "It cost 2007 dollars in 2006.") == []
    assert "numbers_added" in problems(base, "He lost in 2006 and won in 2007 and 2008.")  # nothing lost
    assert "numbers_added" in problems(base, "He lost in 2006 and won the following year, in 1999.")


if __name__ == "__main__":
    test_cannot_is_a_negation()
    test_a_dropped_year_may_become_the_following_year()
    print("ALL CHECKS PASSED")
