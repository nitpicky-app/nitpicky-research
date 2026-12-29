"""Self-check for the FORCE option's pick rule: python -m nitpicky_eval.test_force"""
from nitpicky_eval.force import shown

SRC = "The committee met on Monday to discuss the budget for the coming year and the new hires."


def test_first_in_seed_order_that_is_usable_and_changes_enough():
    near = SRC.replace("met", "gathered")  # 1 of 15 words: under 15%
    big = "On Monday the committee sat down to go over next year's budget and the new hires."  # well over 15%
    other = "Monday saw the committee meet to talk about the budget and hires for next year."
    assert shown(SRC, [near, big, other], [True, True, True]) == (1, big)  # near is usable but changes too little
    assert shown(SRC, [big, other], [False, True]) == (1, other)  # the first is not usable
    assert shown(SRC, [near, SRC], [True, True]) is None  # nothing shown: "couldn't find a different version"
    assert shown(SRC, [big], [False]) is None


if __name__ == "__main__":
    test_first_in_seed_order_that_is_usable_and_changes_enough()
    print("ok")
