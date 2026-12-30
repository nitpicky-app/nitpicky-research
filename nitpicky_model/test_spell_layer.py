"""The everyday spelling layer and capital rules, as adopted, and with every flag off; SP1's
default first.

uv run --extra models python -m nitpicky_model.test_spell_layer
"""
from nitpicky_eval import easy_merge as em
from nitpicky_model import spell
from nitpicky_model.edits import apply_edits


def fixed(text, doc=None):
    return apply_edits(text, em.spelling_edits(text, [], doc=doc, guard=True))


def merged(text, base=None, doc=None, after_stop=False):
    return em.merge(text, base or text, None, True, doc=doc or em.document([text]), spell_guard=True, after_stop=after_stop)


def adopted():
    # Typos from real use, in context.
    assert fixed("The grammar model doesn't cach mistakes above.") == "The grammar model doesn't catch mistakes above."
    assert fixed("Honestly it was literaly the best day.") == "Honestly it was literally the best day."
    assert fixed("I dotn know if he's fine.") == "I don't know if he's fine."
    # The main tagger's "n't" on "dotn" no longer blocks the dictionary's "don't" (flag 10, "nonword")...
    assert merged("I dotn know if he's fine.", base="I n't know if he's fine.") == "I don't know if he's fine."
    # ...and a word close to the typed one wins over the model's different word.
    assert merged("I like his maner of speaking.", base="I like his way of speaking.") == "I like his manner of speaking."
    # Rare real words and names stay (doth: not in SCOWL, but common on the web).
    for s in ("She let out a wail when she heard the news.", "Work on the new bridge is moving apace.",
              "The lady doth protest too much, methinks.", "We met Sachin and Alessandro at the station.",
              "Alessandro sent the file yesterday."):
        assert fixed(s) == s, (s, fixed(s))
    # Links, handles, inline code, chat abbreviations and drawn-out words stay.
    for s in ("Ping @dave_k when ur done with the draft.", "The guide is at https://exmaple.com/teh_guide now.",
              "idk what happened there.", "smh at this whole thread.", "hmu when you get home.", "yasss that was the best.",
              "Run `fetchh` again and it fails.", "Check the `webpack` config first.",
              'Nor does it catch "cach" in the prior sentence.'):  # a word quoted alone is a mention (flag 15)
        assert fixed(s) == s, (s, fixed(s))
    # All-lowercase chat: no capital from any source (flag 1).
    for s in ("omg that was so good, i need the recipe", "lol ok see you there"):
        assert merged(s) == s, (s, merged(s))
    assert merged("lol ok see you there", base="Lol ok see you there") == "lol ok see you there"
    assert merged("i went home then i slept", base="I went home. Then I slept") == "i went home. then i slept"


def capitals():
    """Flag 9 (not adopted: it gained nothing on dev), kept working: lowercase i and starts after a stop, only in text with capitals."""
    old = spell.FLAGS["capitals"]
    spell.FLAGS["capitals"] = True
    try:
        assert merged("Literally, is he fine? i don't know.") == "Literally, is he fine? I don't know."
        assert merged("i'm sure i've seen it, Tom.") == "I'm sure I've seen it, Tom."
        doc = em.document(["The model works. nor does it catch it."])
        assert merged("nor does it catch it.", doc=doc, after_stop=True) == "Nor does it catch it."
        assert merged("It works. see i.e. the docs.") == "It works. See i.e. the docs."
        # A text's first word, and words after an abbreviation, stay: pasted text starts mid-sentence.
        for s in ("the branches just as you would, Tom.", "Why is the U.S. dollar so strong?", "It renders a i tag."):
            assert merged(s) == s, (s, merged(s))
        for s in ("omg that was so good, i need the recipe", "lol ok see you there"):
            assert merged(s) == s, (s, merged(s))
    finally:
        spell.FLAGS["capitals"] = old


def skip():
    """Inline code and chat abbreviations."""
    old = spell.FLAGS["skip"]
    spell.FLAGS["skip"] = True
    try:
        for s in ("Run `npm instal` again and it fails.", "thx, idk why it broke tbh."):
            assert fixed(s) == s, (s, fixed(s))
    finally:
        spell.FLAGS["skip"] = old


# names the dictionary has only capitalized, and chat slang, are never spelling fixes.
PROBES = ("imma go home now", "my son jaxon is five", "srsly tho, that was wild", "love you fam", "can you send me smth",
          "omw, ppl are waiting", "bruh that was lowkey funny")
# Foreign words one or two edits from an English word: still changed ("pero" -> "pro", "schoen" -> "chosen"). A margin or the
# tagger's keep gate would stop them, but each cost more dev fixes than it saved; a name is never the fix.
FOREIGN = {"pero no se que hacer": "Pedro"}  # was "Pedro" before the lowercase lexicon


def probes():
    for s in PROBES:
        assert fixed(s) == s, (s, fixed(s))
    for s, name in FOREIGN.items():
        assert name.lower() not in fixed(s).lower().split(), (s, fixed(s))


def sp1():
    # SP1 (the default): chat abbreviations and common web words stay. Known cost of the "common" part: "cach" (14 web counts) is left too; the others are still fixed.
    assert spell.SP == set(spell.SP1)
    assert fixed("The grammar model doesn't cach mistakes above.") == "The grammar model doesn't cach mistakes above."
    assert fixed("Honestly it was literaly the best day.") == "Honestly it was literally the best day."
    assert fixed("I dotn know if he's fine.") == "I don't know if he's fine."
    assert fixed("i rlly like the new gow trailer") == "i rlly like the new gow trailer"


def listed_caps():
    """A Capitalized word whose lowercase is a listed misspelling is checked like a lowercase one, and
    a Capitalized copy of it elsewhere in the text doesn't make it a name (SP part "listed_caps")."""
    had = "listed_caps" in spell.SP  # on by default since SP1 took it in
    spell.SP.discard("listed_caps")
    assert fixed("Nowdays I trust no one.") == "Nowdays I trust no one." and fixed("Excercise is good.") == "Excercise is good."  # part off
    spell.SP.add("listed_caps")
    try:
        assert fixed("Nowdays I trust no one.") == "Nowadays I trust no one."
        assert fixed("Excercise is good.") == "Exercise is good."
        assert fixed("nowdays I trust no one.") == "nowadays I trust no one."  # a lowercase word is as before
        doc = em.document(['I wrote a note: "Nowdays" is a typo.', "Nowdays I trust no one."])  # the same word, Capitalized, elsewhere
        assert fixed("Nowdays I trust no one.", doc=doc) == "Nowadays I trust no one."
        # every other Capitalized word is still a name, also when it repeats
        for s in ("We met Alessandro at the station.", "Puerquitour is great.", "Sachin and Alessandro came."):
            assert fixed(s) == s, (s, fixed(s))
        names = em.document(["Puerquitour is great.", "We ate at Puerquitour today."])
        assert fixed("Puerquitour is great.", doc=names) == "Puerquitour is great."
    finally:
        if not had:
            spell.SP.discard("listed_caps")


def after_title():
    """The word after a title, an initial or an abbreviation is a name, not a sentence start or a listed misspelling ("Dr. Failey")."""
    for s in ("Dr. Failey is professional and patient.", "I saw Dr. Failey today.", "It was J. Failey who called.", "We asked Prof. Failey (Rev. Failey's son).", "Mr. Holliday called W. J. Northen."):
        assert fixed(s) == s, (s, fixed(s))
    for s, want in (("It broke. Accordng to him it works.", "It broke. According to him it works."), ("No. Accordng to him it works.", "No. According to him it works."),
                    ("Well... Accordng to him it works.", "Well... According to him it works.")):
        assert fixed(s) == want, (s, fixed(s))


def g7():
    """The closer fix, the editors' typo list and the irregular verbs, each off and then on."""
    parts = {"closer", "mined", "irregular"}  # "inflect" needs the main tagger's reading: spell.py's own check has it
    had = spell.SP & parts
    spell.SP.difference_update(parts)
    cases = [("She was hired by the personel office.", None, "She was hired by the personnel office."),
             ("I lost belife in him.", "I lost believed in him.", "I lost belief in him."),
             ("She teached me how to swim.", None, "She teached me how to swim.")]  # left to the table of rule "overreg", which runs last
    said = lambda s, base: merged(s, base=base) if base else fixed(s)
    try:
        before = [said(s, base) == want for s, base, want in cases]
        assert not any(before), before
        spell.SP.update(parts)
        for s, base, want in cases:
            assert said(s, base) == want, (s, said(s, base))
    finally:
        spell.SP.difference_update(parts)
        spell.SP.update(had)


def main():
    old, possessive = dict(spell.FLAGS), em.POSSESSIVE_ADOPTED
    sp1()
    listed_caps()
    after_title()
    g7()
    spell.SP.clear()  # the checks below are for the layer without SP1 (SP0)
    probes()
    adopted()
    capitals()
    skip()
    # Every flag off: the layer as first shipped (typos from real use are missed, the tagger's capitals stay).
    spell.FLAGS.update(dict.fromkeys(spell.FLAGS, False))
    try:
        assert fixed("I dotn know if he's fine.") == "I don know if he's fine."  # one edit only: "don"
        assert fixed("The grammar model doesn't cach mistakes above.") == "The grammar model doesn't cach mistakes above."  # a list
        assert merged("lol ok see you there", base="Lol ok see you there") == "Lol ok see you there"
    finally:
        spell.FLAGS.update(old)
        spell.SP.update(spell.SP1)
        em.POSSESSIVE_ADOPTED = possessive
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
