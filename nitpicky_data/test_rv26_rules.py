"""Self-check for RV26's rule-built degradations (no pytest in the test machine env): python -m nitpicky_data.test_rv26_rules"""
from nitpicky_data.rv26_rules import choppy, openings, years


def test_years_arithmetic_and_prepositions():
    cases = {
        # the following / next year = Y+1; sentence-initial bare phrase -> "In Y"
        "In 2006 the club won the league. The following year, it finished third.":
            "In 2006 the club won the league. In 2007, it finished third.",
        "She joined the firm in 1998 and left the next year.": "She joined the firm in 1998 and left in 1999.",
        # that same year = Y
        "He was elected in 1992. That same year he married.": "He was elected in 1992. In 1992 he married.",
        # the previous year = Y-1, preposition kept
        "The bridge opened in 2010, although work had stopped in the previous year.":
            "The bridge opened in 2010, although work had stopped in 2009.",
        # a year later = Y+1
        "The company was founded in 2001. A year later, it moved to Boston.":
            "The company was founded in 2001. In 2002, it moved to Boston.",
        # "of" kept; early/later take "in"
        "The deal was agreed in 2003 and signed in March of the following year.":
            "The deal was agreed in 2003 and signed in March of 2004.",
        "The plant closed in 2008 and reopened early the next year.": "The plant closed in 2008 and reopened early in 2009.",
        "The museum closed in May 1999 until the following year.": "The museum closed in May 1999 until 2000.",
        # any ordinary word before "a year later" stays; sentence-initial phrase + pronoun subject is a time adverbial
        "Hamas won elections in Gaza in 2006, and seized control of the territory a year later.":
            "Hamas won elections in Gaza in 2006, and seized control of the territory in 2007.",
        "He won the award in 1988. The following year he was selected as an All-Star.":
            "He won the award in 1988. In 1989 he was selected as an All-Star.",
    }
    for text, want in cases.items():
        got = years(text)
        assert got and got[0] == want, (text, got)
    assert years("In 2006 the club won the league. The following year, it finished third.")[1] == {"base": 2006, "year": 2007}


def test_years_rejects():
    for text in [
        "He was born in 1950 and moved in 1960. The following year, he married.",  # two base years: ambiguous
        "The following year, he married.",  # no base year
        "The club was founded in 1900. The following year saw its first title.",  # subject, not a time adverbial
        "He was jailed in 2004 and spent the following year in prison.",  # object of "spent"
        "The firm opened in 2001. Just a year later, it closed.",  # "just" would be lost
        "In the 1990s the band toured. The following year, it split.",  # a decade, not a year
        "He played in the 2006-07 season and retired the following year.",  # a season range
        "The vote was held in 2004. The following year's budget was cut.",  # possessive
        "The rules changed in 2010. The following year, 2011, was calm.",  # the year is already written
        "Over 1500 people came. The following year, more came.",  # a count, not a year
        "He was charged in 2004 and arrested in December the following year.",  # "December in 2005" is not a fix anyone writes
        "The house was bought in 2003 and sold three quarters of a year later.",  # "of a year later"
    ]:
        assert years(text) is None, (text, years(text))


def test_choppy_splits():
    cases = {
        "The storm hit the coast on Monday, and it destroyed dozens of homes.":
            "The storm hit the coast on Monday. It destroyed dozens of homes.",
        "The council approved the new library, which will open next spring.":
            "The council approved the new library. It will open next spring.",
        "Police found two cars, which were later towed away.": "Police found two cars. They were later towed away.",
        "The match was cancelled because the pitch was flooded.": "The match was cancelled. This was because the pitch was flooded.",
        "Many users prefer the old version because it loads faster.": "Many users prefer the old version. This is because it loads faster.",
    }
    for text, want in cases.items():
        got = choppy(text)
        assert got and got[0] == want, (text, got)


def test_choppy_rejects():
    for text in [
        "He finished the report, and then he went home.",  # "then" is not a subject
        "We bought apples, pears, and oranges at the market.",  # a list
        "She opened the door, and walked out into the rain.",  # no second subject
        "He sold the house, which he had built in 1990.",  # object "which"
        "They moved to the town, in which he had lived as a boy.",  # "in which"
        "Because it rained all night, the match was cancelled.",  # fronted "because"
        'He said the plan, which "nobody liked", was dropped.',  # quotes
        "In 2006, he left the band, and she stayed on as singer.",  # a fronted phrase would scope both clauses
        "The library, which opened in 1900, closed last year.",  # the clause is not at the end
    ]:
        assert choppy(text) is None, (text, choppy(text))


def test_openings():
    text = "He arrived in Paris in May. After a week, he found a small flat. In the evenings, he wrote letters home."
    got = openings(text)
    assert got and got[0] == "He arrived in Paris in May. He found a small flat after a week. He wrote letters home in the evenings.", got
    for text in [
        "He arrived in May. After a week, he found a flat, which was small. In June, he left.",  # comma in the rest
        "He arrived in May. After a week, she left the city. Later, he wrote to her.",  # different subjects
        "He arrived in May. But he left soon after. He wrote to her.",  # "But" cannot move
        "He arrived in May. He found a flat. He wrote letters home.",  # already the same opening: nothing to degrade
    ]:
        assert openings(text) is None, (text, openings(text))


def test_check_year_exemption():
    from nitpicky_data.rv26_rules import check
    tgt = "In 2006 the small club from the north won the league for the first time. The following year, it finished third."
    inp, info = years(tgt)
    assert check("years", inp, tgt, info) == ""  # the written-out year is the expected difference
    wrong = inp.replace("2007", "2008")
    assert check("years", wrong, tgt, info).startswith("gate:facts:numbers")  # any other number change still fails
    # Only the years kind gets the exemption. The gate lets a dropped year become "the following year", so the reverse check catches it.
    assert check("choppy", inp, tgt, None) == "facts_reverse:numbers_added"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
