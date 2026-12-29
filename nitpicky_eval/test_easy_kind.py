"""Self-check for easy_merge.easy_kind's run-on splits: python -m nitpicky_eval.test_easy_kind"""
from . import easy_merge as em


def main():
    assert em.SPLIT_STOPS["on"], "SPLIT_STOPS is on by default"
    default = em.SPLIT_STOPS["on"]
    em.SPLIT_STOPS["on"] = False  # the old behaviour: only a replacement that holds ". [A-Z]" is a split
    assert not em.easy_kind("problem", "problem.", "same", " I think it works.")
    assert em.easy_kind(", we", ". We", "idea", " are searching")
    em.SPLIT_STOPS["on"] = True
    try:
        # the shapes the easy tagger's splits really arrive in: a stop added to the word before a capital, or a comma turned into a stop
        assert em.easy_kind("problem", "problem.", "same", " I think it works.")
        assert em.easy_kind(",", ".", "before", " Think of all this.")
        assert em.easy_kind("problem,", "problem.", "same", " I think it works.")
        assert em.easy_kind("odd", "odd?", "so", " Why would it.")
        assert em.easy_kind(", we", ". We", "idea", " are searching")  # the old shape still counts
        # not splits: the end of the text, a lowercase or non-word follower, abbreviations, initials, small numbers, another change
        assert not em.easy_kind("problem", "problem.", "same", "")
        assert not em.easy_kind("problem", "problem.", "same", " and so on")
        assert not em.easy_kind("problem", "problem.", "same", " (see below)")
        assert not em.easy_kind("Mr", "Mr.", "met", " Smith came.")
        assert not em.easy_kind("J", "J.", "Homer", " Smith came.")
        assert not em.easy_kind("10", "10.", "item", " Apples")
        assert not em.easy_kind("problem", "issue.", "same", " I think it works.")
        assert not em.easy_kind("problem", "problem,", "same", " I think it works.")
        assert not em.easy_kind(",", ".", "", " I")  # no word in front to end a sentence
        # through merge: the tagger's lone stop is kept when a capital follows
        src = "I had the same problem I think it works."
        assert em.merge(src, src, "I had the same problem. I think it works.") == "I had the same problem. I think it works."
        em.SPLIT_STOPS["on"] = False
        assert em.merge(src, src, "I had the same problem. I think it works.") == src
    finally:
        em.SPLIT_STOPS["on"] = default
    print("test_easy_kind ok")


if __name__ == "__main__":
    main()
