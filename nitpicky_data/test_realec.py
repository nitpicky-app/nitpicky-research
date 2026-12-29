"""REALEC parsing and the essay split. The fixture is the start of a real essay,
data/realec/raw/x/Exam2014/2014_AAl_10_1, with its own annotation lines plus three made-up lines for the delete, the clash and
the POS-tag cases."""
from collections import Counter

from nitpicky_data import realec

TXT = ("Given diagram visualize the proportion of population aged 65 and over in Japan, Sweden and the United States from 1940 "
       "to 2040. \nWe see a huge huge incline in Japan. \nThe part rose fast.")
ANN = "\n".join([
    "T1\tNN1 6 13\tdiagram",                       # a POS tag: never an edit
    "#1\tAnnotatorNotes T1\tlemma = 'diagram'",    # POS tags carry a lemma note
    "T2\tAgreement_errors 14 23\tvisualize",
    "#2\tAnnotatorNotes T2\tdemonstrates",
    "T5\tArticles 0 13\tGiven diagram",
    "#4\tAnnotatorNotes T5\tThe given diagram",
    "T6\tlex_item_choice 14 23\tvisualize",        # the same span and fix again: counted once
    "#5\tAnnotatorNotes T6\tdemonstrates",
    "T7\tRedundant_comp 143 148\thuge ",
    "A1\tDelete T7",
    "T8\tlex_item_choice 171 175\tpart",
    "#6\tAnnotatorNotes T8\tshare",
    "T9\tArticles 167 175\tThe part",               # overlaps T8 with another fix: the sentence is dropped
    "#7\tAnnotatorNotes T9\tA share",
    "T10\tAbsence_explanation 159 164\tJapan",      # an error tag with no fix: text unchanged
    "T11\tInappropriate_register 129 135\tWe see",  # style and suggestion types are not grammar fixes
    "#8\tAnnotatorNotes T11\tOne can see",
])


def test_parse_essay():
    pairs = realec.parse_essay(TXT, ANN)
    assert pairs[0] == (
        "Given diagram visualize the proportion of population aged 65 and over in Japan, Sweden and the United States from 1940 to 2040.",
        "The given diagram demonstrates the proportion of population aged 65 and over in Japan, Sweden and the United States from 1940 to 2040.")
    assert pairs[1] == ("We see a huge huge incline in Japan.", "We see a huge incline in Japan.")


def test_overlapping_edits_skipped():
    pairs = realec.parse_essay(TXT, ANN)
    assert len(pairs) == 2
    assert all("part" not in src for src, _ in pairs)


def test_split_by_essay():
    ids = [f"Exam{2014 + i % 5}/essay_{i}" for i in range(5000)]
    assert all(realec.essay_split(i) == realec.essay_split(i) for i in ids[:50])
    shares = Counter(realec.essay_split(i) for i in ids)
    assert abs(shares["train"] / 5000 - 0.8) < 0.02
    assert abs(shares["dev"] / 5000 - 0.1) < 0.02
    assert abs(shares["test"] / 5000 - 0.1) < 0.02


def test_fix_spacing():
    txt = "I support the idea, that it works. Than it grew ."
    ann = "\n".join([
        "T2\tPunctuation 18 20\t, ", "A2\tDelete T2",                       # a deleted comma must not glue words
        "T3\tSpelling 35 39\tThan", "#3\tAnnotatorNotes T3\tthen",          # a sentence start keeps its capital
        "T4\tTense_choice 40 49\tit grew .", "#4\tAnnotatorNotes T4\tit had grown .",  # no space before a note's full stop
    ])
    assert realec.parse_essay(txt, ann) == [("I support the idea, that it works.", "I support the idea that it works."),
                                            ("Than it grew .", "Then it had grown.")]


def test_essays_the_machine_corrector_touched_are_not_human_marked():
    from nitpicky_data.realec import by_people
    assert by_people("T1\tSpelling 0 3\tteh\nT2\tNN1 4 7\tcat\n")
    assert not by_people("T1\tSpelling 0 3\tteh\nT2\tgram 4 7\tcat\n")
    assert not by_people("T2\tNN1 4 7\tcat\n")  # part-of-speech marks only: nobody looked for errors


def test_a_lemma_note_under_any_tag_is_not_a_fix():
    from nitpicky_data.realec import parse_essay
    assert parse_essay("He didn't go.", "T1\tVDD_XX 3 9\tdidn't\n#1\tAnnotatorNotes T1\tlemma = '_'\n") == [("He didn't go.", "He didn't go.")]


def test_a_teacher_s_comment_is_not_a_correction():
    from nitpicky_data.realec import is_comment
    for src, tgt in [("However, it is so.", 'Why "however"?, it is so.'), ("He saw words.", "He saw rhetoric OR speaking ability."),
                     ("She is kind.", "She is appealing/attractive."), ("It wasn't good.", "It colloquialism. Better: was not good."),
                     ("Firstly, it is.", "As the picture shows,, it is."), ("for the education", 'for delete "the" education')]:
        assert is_comment(src, tgt), tgt
    for src, tgt in [("He go home.", "He goes home."), ("Is he here and/or there", "Is he here and/or there?"), ("why he left", "Why did he leave?"),
                     ("It is good then that.", "It is better than that.")]:
        assert not is_comment(src, tgt), tgt

