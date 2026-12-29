"""Self-check for nitpicky_eval/everyday_kinds.py (no models, no data): python -m nitpicky_eval.test_everyday_kinds"""
from .everyday_kinds import items_of, rule


def main():
    # a missing small word, the writer's other slip kept fixed
    assert items_of("We dont our model.", "We don't want our model.") == []  # "want" is not a small word
    assert items_of("I went school, it was fun.", "I went to school. It was fun.") == [
        ("missing", "I went school. It was fun."), ("runon", "I went to school, it was fun.")]
    # a sentence-start article ("Library is" -> "The library is") is a missing small word
    assert items_of("Library is important.", "The library is important.") == [("missing", "Library is important.")]
    # run-ons: a comma spliced, a fused one, a comma before a word that is already a capital
    assert items_of("Thanks for your letter, it was great.", "Thanks for your letter. It was great.") == [
        ("runon", "Thanks for your letter, it was great.")]
    assert items_of("I'm home please call me.", "I'm home. Please call me.") == [("runon", "I'm home please call me.")]
    assert items_of("I came, I saw it.", "I came. I saw it.") == [("runon", "I came, I saw it.")]
    # not run-ons: a semicolon, a dropped "and", a stop at the very end, a new comma
    assert items_of("It rained, we stayed in.", "It rained; we stayed in.") == []
    assert items_of("It rained, and we stayed in.", "It rained. We stayed in.") == []
    assert items_of("It rained", "It rained.") == []
    assert items_of("It rained so we stayed in.", "It rained, so we stayed in.") == []
    # nor an abbreviation's stop: "e.g Web", "Mr Smith", "Homer D Smith"
    assert items_of("Frameworks, e.g Web Forms.", "Frameworks, e.g. Web Forms.") == []
    assert items_of("I met Mr Smith today.", "I met Mr. Smith today.") == []
    assert items_of("Homer D Smith came.", "Homer D. Smith came.") == []
    # the bar: net discordant items over 2 sigma, and at least 1.0 point
    ok, gain, bar = rule(gain=5.0, n=300, m=330, b=20, c=2, b2=1, c2=3)
    assert ok and abs(bar - 2 * 100 * (22 / 300 ** 2 + 4 / 330 ** 2) ** 0.5) < 1e-9, bar  # 3.35
    ok, gain, bar = rule(gain=1.5, n=300, m=330, b=6, c=1, b2=0, c2=0)
    assert not ok and abs(bar - 2 * 100 * 7 ** 0.5 / 300) < 1e-9, bar  # 1.76 > 1.5
    ok, gain, bar = rule(gain=0.9, n=300, m=330, b=0, c=0, b2=0, c2=0)
    assert not ok and bar == 1.0  # the practical floor
    print("test_everyday_kinds ok")


if __name__ == "__main__":
    main()
