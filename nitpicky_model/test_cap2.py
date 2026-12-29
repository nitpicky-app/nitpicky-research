"""Proper-noun capitals: easy_merge.cap_starts parts "proper" (V1) and "seasons" (V2), the last step that capitalizes
a closed list of always-capitalized words (and, V2, lowercases a few common words) only when the writer's text shows normal
capitalization.

uv run --no-sync python -m nitpicky_model.test_cap2
"""
from nitpicky_eval.easy_merge import cap_starts

V1, V2 = {"i_start", "proper"}, {"i_start", "proper", "seasons"}


def main():
    for parts in (V1, V2):
        f = lambda s: cap_starts(s, s, parts)
        assert f("I will be in italy in August.") == "I will be in Italy in August."
        assert f("They sat in an old chinese garden.") == "They sat in an old Chinese garden."
        assert f("We speak english, french and german at home.") == "We speak English, French and German at home."
        assert f("See you on monday, I hope.") == "See you on Monday, I hope."
        assert f("Italy's food? I loved italy's food.") == "Italy's food? I loved Italy's food."
        # Evidence: all-lowercase chat (or a lowercase "i") stays; a list's ambiguous words never change.
        for s in ("lol i love italy", "we met in may", "We met in may and march.", "I love china and turkey.", "i went to italy. I loved it",
                  "check github.com/italy", "My handle is @italy and I post.", "Run `italy --help` first.", "I wrote \"italy\" there.",
                  "The italy_map file is here.", "I live in south africa."):
            assert f(s) == s, (parts, s, f(s))
        assert cap_starts("I love italy.", "I love italy.", {"i_start"}) == "I love italy."  # CAP1 alone: as recorded
    # V2 only: a capitalized season or sport mid-sentence in normally capitalized text becomes lowercase.
    assert cap_starts("I like to play Golf.", "I like to play Golf.", V1) == "I like to play Golf."
    assert cap_starts("I like to play Golf.", "I like to play Golf.", V2) == "I like to play golf."
    assert cap_starts("We go there in Summer, I think.", "We go there in Summer, I think.", V2) == "We go there in summer, I think."
    for s in ("Summer is here.", "It was the Arab Spring.", "The Winter Olympics start.", "I start in Fall 2025.", "Tips for Summer",
              "Ten Ways To Play Golf In Spring", "lol play Golf", "We use Spring Boot.", "We met on Spring Street."):
        assert cap_starts(s, s, V2) == s, s
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
