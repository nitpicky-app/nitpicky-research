"""Sentence-start capitals: easy_merge.cap_starts, the final step that capitalizes a lowercase sentence start only when
the writer's text shows normal capitalization.

uv run --no-sync python -m nitpicky_model.test_cap1
"""
from nitpicky_eval.easy_merge import cap_starts

A, B = {"i_start"}, {"i_start", "stops"}


def main():
    for parts in (A, B):
        # A capital standalone "I" shows normal capitalization: the text's first word gets its capital.
        s = "but also I wanted to tell you about the old garden."
        assert cap_starts(s, s, parts) == "But also I wanted to tell you about the old garden."
        # All-lowercase chat, a lowercase "i", chat words, links, handles, code and words like iPhone stay.
        for s in ("lol i think so", "hey how are you", "check out www.site.com", "iPhone is what I use.", "lol I think so",
                  "and i think I know", "www.site.com is where I post.", "@dave I can do it", "`npm` is what I run.",
                  "readme.md says I should wait.", "http://x.co I said"):
            assert cap_starts(s, s, parts) == s, (parts, s, cap_starts(s, s, parts))
        assert cap_starts("but I think so", "but I think so", set()) == "but I think so"  # off: as recorded
    # "stops": a lowercase word after the writer's . ! ? in a text that starts with a capital (or has the "I").
    s = "The model doesn't catch it. nor does it catch the next one."
    assert cap_starts(s, s, A) == s
    assert cap_starts(s, s, B) == "The model doesn't catch it. Nor does it catch the next one."
    for s in ("See e.g. this one.", "We met Dr. smith there.", "Pay $20 here. http://t.co/abc", "the end. then more"):
        assert cap_starts(s, s, B) == s, s
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
