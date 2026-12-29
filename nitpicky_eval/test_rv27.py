"""Self-check for RV27's long-text harness (no pytest in the test machine env): python -m nitpicky_eval.test_rv27"""
from nitpicky_eval.rv27 import (chunk_para, inconsistencies, lost_paragraphs, names_kept, reference_breaks, split_paras, stitch,
                                term_groups, units)


def sent(k, n=20):
    return f"Sentence {k} " + " ".join(["word"] * (n - 3)) + " end."


def test_split_paras():
    assert split_paras("A b c.\n\n  B c\nd.\n\n\n\nC d e.") == ["A b c.", "B c d.", "C d e."]
    assert split_paras("One.\n \nTwo.") == ["One.", "Two."]


def test_sentences_brackets():
    from nitpicky_eval.rv27 import sentences
    assert sentences("It kept well. (My bundle is sealed too.) Makes sense to me.") ==         ["It kept well.", "(My bundle is sealed too.)", "Makes sense to me."]
    src = ["We ate ham at Lake Tahoe.", "It kept well for it. (My bundle is sealed.) Makes sense."]
    assert reference_breaks(src, [src[0], "It kept fine. (My bundle is sealed as well.) Makes sense."])["pronoun_to_name"] == 0


def test_chunks():
    short = " ".join(sent(k) for k in range(6))  # 120 words: one chunk
    assert chunk_para(short) == [short]
    long = " ".join(sent(k) for k in range(10))  # 200 words of 20-word sentences
    got = chunk_para(long)
    assert " ".join(got) == long and all(len(c.split()) <= 90 for c in got) and len(got) == 3, [len(c.split()) for c in got]
    huge = "One " + " ".join(["word"] * 120) + " end."  # one sentence over 90 words is its own chunk
    got = chunk_para(huge + " " + long)
    assert got[0] == huge and " ".join(got) == huge + " " + long
    abbr = " ".join(sent(k) for k in range(4)) + " He met Mr. Smith there and then left the old town for good with his small dog. " + \
        " ".join(sent(k) for k in range(4, 8))
    assert all(not c.endswith("Mr.") for c in chunk_para(abbr)) and " ".join(chunk_para(abbr)) == abbr


def test_units_and_context():
    p1 = " ".join(sent(k) for k in range(10))
    doc = p1 + "\n\nShort last paragraph is here. It has two sentences."
    us = units(doc, "chunks")
    assert [u["para"] for u in us] == [0, 0, 0, 1] and all(u["context"] == "" for u in us)
    us = units(doc, "para-ctx", context=True)
    assert us[0]["context"].startswith("[*] Sentence 4") and us[3]["context"] == "Sentence 9 " + " ".join(["word"] * 17) + " end. [*]"
    assert units(doc, "para-ctx", context=False) == units(doc, "chunks")
    whole = units(doc, "whole")
    assert [u["text"] for u in whole] == split_paras(doc) and not any(u["did_not_fit"] for u in whole)
    big = " ".join(sent(k) for k in range(16))  # 320 words: over 300, chunked and flagged
    whole = units(big, "whole")
    assert len(whole) > 1 and all(u["did_not_fit"] for u in whole)


def test_stitch_roundtrip():
    doc = " ".join(sent(k) for k in range(10)) + "\n\nShort last paragraph is here."
    us = units(doc, "chunks")
    assert stitch(us, [u["text"] for u in us]) == doc
    assert stitch(us, ["A.", "B.", "C.", "D."]) == "A. B. C.\n\nD."
    assert stitch(us, ["A.", "B.", "C.", ""]) == "A. B. C."  # an empty output paragraph disappears: the detector sees the drop


def test_lost_paragraphs():
    src = ("The council approved the budget for the new harbour bridge on Monday evening.\n\n"
           "Residents complained about traffic noise during the construction period last summer.\n\n"
           "The mayor promised quieter machines and shorter working hours next year.")
    paras = src.split("\n\n")
    assert lost_paragraphs(src, src) == {"in": 3, "out": 3, "dropped": [], "merged": [], "shrunk": []}
    reworded = ("On Monday evening the council approved the budget for the new harbour bridge.\n\n"
                "Last summer residents complained about traffic noise while it was being built.\n\n"
                "Quieter machines and shorter working hours next year, the mayor promised.")
    assert lost_paragraphs(src, reworded)["dropped"] == [] and lost_paragraphs(src, reworded)["merged"] == []
    dropped = lost_paragraphs(src, paras[0] + "\n\n" + paras[2])
    assert dropped["dropped"] == [1] and dropped["out"] == 2
    merged = lost_paragraphs(src, paras[0] + " " + paras[1] + "\n\n" + paras[2])
    assert merged["merged"] == [0, 1] and merged["dropped"] == []
    shrunk = lost_paragraphs(src, paras[0] + "\n\nResidents complained about traffic noise.\n\n" + paras[2])
    assert shrunk["shrunk"] == [1] and shrunk["dropped"] == []
    summary = lost_paragraphs(src, "The council approved a bridge budget; residents had complained and the mayor promised changes.")
    assert summary["out"] == 1 and len(summary["dropped"]) + len(summary["merged"]) >= 2


def test_terms():
    assert inconsistencies("We sent an e-mail to the board. Then the email was lost.") == 1
    assert inconsistencies("We sent an email to the board. Then the email was lost.") == 0
    assert inconsistencies("She met the Prime Minister today. Later the prime minister left.") == 2  # counted per word: Prime, Minister
    assert inconsistencies("The colour was red. Its color faded.") == 1
    assert inconsistencies("They organised the event. It was organized well.") == 1
    assert inconsistencies("Koštunica said no. Later Kostunica said yes.".replace("š", "s")) == 0
    assert inconsistencies("Then Kostunica said no. Later Kotunica said yes.") == 1
    assert inconsistencies("Then Smith said no. Later the Smiths said yes.") == 0  # plural, not a respelling
    assert inconsistencies("The dog ran. Then the dog sat. The end came.") == 0  # sentence-initial capitals are not variants
    assert inconsistencies("He uses a data set daily. The dataset is large.") == 1
    assert inconsistencies("The hour was late. Our tour began.") == 0  # -our words without an -or twin are left alone
    assert term_groups("We sent an e-mail. Then the email was lost.") == [["e-mail", "email"]]
    # smoke-test false hits: short -our words, and a phrasal verb next to its noun
    assert inconsistencies("We sold our car or the van. Then four of us ate for free.") == 0
    assert inconsistencies("The plane will take off soon. The takeoff was late. We set up camp. The setup took hours.") == 0
    assert inconsistencies("They built an amphitheatre. The amphitheater was full.") == 1


def test_names_and_references():
    assert names_kept("Then Anna met Bob in Paris.", "Then Anna met Bob in Paris.") == 1.0
    assert names_kept("Then Anna met Bob in Paris.", "Then Anna met him in Paris.") == 2 / 3
    src = ["In 1990 Anna founded the firm.", "Anna sold it in 2001. It closed later."]
    assert reference_breaks(src, ["In 1990 Anna founded the firm.", "She sold it in 2001. It closed later."]) == \
        {"name_to_pronoun": 1, "pronoun_to_name": 0, "chunk_starts": 1}
    src = ["In 1990 Anna founded the firm.", "She sold it in 2001."]
    assert reference_breaks(src, ["In 1990 Anna founded the firm.", "Anna sold it in 2001."])["pronoun_to_name"] == 1
    assert reference_breaks(src, src)["name_to_pronoun"] == 0
    # smoke-test false hit (d010): a sentence-initial connective is not a name
    src = ["The apes met at Kerchak's band.", "Hence the males took mates from their tribe and lived with Kerchak."]
    assert reference_breaks(src, [src[0], "And so the males took mates from their tribe and lived with him."])["name_to_pronoun"] == 1
    assert reference_breaks(src, [src[0], "And so the males took mates from their tribe, and they lived with Kerchak."])["name_to_pronoun"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
