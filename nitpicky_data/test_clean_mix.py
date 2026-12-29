"""The clean data: row filters."""
from nitpicky_data import clean_mix as cm


def test_labels_drop_meaning_flips():
    assert cm.flips_meaning("He doesn't like it.", "He does like it.")
    assert cm.flips_meaning("I walked home.", "I walk home.")
    assert cm.flips_meaning("It was fine.", "It is fine.")
    assert not cm.flips_meaning("He dont like it.", "He doesn't like it.")
    assert not cm.flips_meaning("She have a cat.", "She has a cat.")
    assert not cm.flips_meaning("I has went home.", "I have gone home.")


def test_c4_rows_filtered():
    good = "The results were announced on Monday by the board."
    assert cm.c4_ok(good.replace("were", "was"), good)
    assert not cm.c4_ok("Yes it", "Yes it.")                                   # under 3 words
    assert not cm.c4_ok("click here to see more", "click here to see more")   # no capital
    assert not cm.c4_ok("The results were announced", "The results were announced")  # no end mark
    assert cm.c4_ok('He said "it works."', 'He said "it works."')             # a closing quote ends it
    assert not cm.c4_ok("A b c d e f g h.", "Z y x w v u t h.")               # over 25% of the words changed
    assert not cm.c4_ok(" ".join(["word"] * 85) + ".", " ".join(["word"] * 85) + ".")  # over 80 words


def test_resample_matches_mix():
    pool = [{"text": f"s{i}", "target": f"t{i}", "etype": "SPELL" if i % 4 else "DET"} for i in range(4000)]  # 75% SPELL, 25% DET
    got = cm.resample(pool, {"DET": 0.5, "SPELL": 0.5}, 1000, seed=0)
    assert len(got) == 1000 and len({r["text"] for r in got}) == 1000
    assert abs(sum(r["etype"] == "DET" for r in got) / 1000 - 0.5) < 0.02
    short = cm.resample(pool, {"DET": 0.9, "SPELL": 0.1}, 2000, seed=0)  # only 1,000 DET rows exist: take them all, fill from the rest
    assert sum(r["etype"] == "DET" for r in short) == 1000 and len(short) == 2000


def test_synthetic_target_is_human_text():
    rows = [
        {"input": "I has a cat.", "target": "I have a cat.", "kind": "ev_small", "source": "tatoeba"},
        {"input": "Ths is it.", "target": "This is it.", "kind": "ev_wordlist", "source": "tatoeba"},            # Birkbeck/FCE word lists
        {"input": "He go.", "target": "He goes.", "kind": "ev_fce_missing", "source": "fce"},
        {"input": "She go.", "target": "She goes.", "kind": "g25_human_clang8", "source": "clang8"},
        {"input": "They goes.", "target": "They go.", "kind": "g25_human_wi", "source": "wi"},
        {"input": "It were red.", "target": "It was red.", "kind": "g25_human_wiked", "source": "wiked"},
        {"input": "We was there.", "target": "We were there.", "kind": "g25_human_se", "source": "stackexchange-english"},
    ]
    got = cm.script_rows(rows)
    assert [(r["src"], r["text"], r["target"]) for r in got] == [
        ("script_errors", "I has a cat.", "I have a cat."), ("wiked", "It were red.", "It was red."), ("stackexchange", "We was there.", "We were there.")]
    assert got[2]["dump"] == "2024-03-31"


def test_final_stage_error_share():
    changed = [{"src": "realec", "text": f"bad {i}", "target": f"good {i}"} for i in range(300)]
    same = [{"src": "realec", "text": f"fine {i}", "target": f"fine {i}"} for i in range(2000)]
    final = cm.with_unchanged_share(changed, same, 0.60, seed=0)
    recall = cm.with_unchanged_share(changed, same, 0.40, seed=0)
    share = lambda rows: sum(r["text"] == r["target"] for r in rows) / len(rows)
    assert 0.55 <= share(final) <= 0.65 and 0.35 <= share(recall) <= 0.45
    assert all(r in final for r in changed) and all(r in recall for r in changed)


def test_every_file_passes_check_rows(tmp_path):
    import json
    import pytest
    held = json.loads(open("data/realec/dev.jsonl", encoding="utf-8").readline())["text"]
    with pytest.raises(ValueError):
        cm.write(tmp_path / "bad.jsonl", [{"src": "realec", "text": held, "target": held}])
    assert not (tmp_path / "bad.jsonl").exists()
    cm.write(tmp_path / "good.jsonl", [{"src": "wiked", "text": "It were red.", "target": "It was red."}])
    assert json.loads((tmp_path / "good.jsonl").read_text(encoding="utf-8"))["target"] == "It was red."


def test_held_out_sentences_dropped():
    held = {"How was your day?"}
    rows = [{"text": "How wax your day?", "target": "How was your day?"},
            {"text": "How was your day?", "target": "How was your day?"},
            {"text": "It rains.", "target": "It rains."}]
    assert cm.drop_held(rows, held) == [rows[2]]


def test_easy_rows():
    """The clean easy tagger learns rows whose every edit is an easy kind, plus unchanged twins."""
    rows = [{"src": "realec", "text": "I dont like it.", "target": "I don't like it."},
            {"src": "realec", "text": "I have seen him yesterday.", "target": "I saw him yesterday."},
            {"src": "realec", "text": "It is fine.", "target": "It is fine."}]
    got = cm.easy_rows(rows, twin_share=0.5, seed=0)
    assert {"src": "realec", "text": "I dont like it.", "target": "I don't like it."} in got
    assert not any(r["text"].startswith("I have seen") for r in got)
    assert sum(r["text"] == r["target"] for r in got) == 1


def test_complete_vote():
    from nitpicky_data.clean_mix import complete_vote
    text, one, two = "He go to the shops yesterday .", "He went to the shops yesterday .", "He went to the shop yesterday ."
    assert complete_vote([one] * 5, text) == one
    assert complete_vote([one] * 4 + [two], text) == one        # a lone extra idea doesn't matter
    assert complete_vote([two] * 3 + [one] * 2, text) is None   # most answers fix something the target would leave
    assert complete_vote([text] * 5, text) == text


def test_spaced_and_family():
    from nitpicky_data.clean_mix import SPACED, family
    assert SPACED.search("melee attacks , so as") and SPACED.search("I do n't") and not SPACED.search("He said, \"no.\" Then 3.5 left.")
    assert [family(k) for k in ("ev_fused", "weak_runon_short_splice", "lr_cap_name", "comma_intro", "sound_its", "ev_key")] == ["runon", "runon", "capital", "comma", "sound", "typo"]


def test_leaked_example():
    from nitpicky_data.clean_mix import grams, leaked
    ex = grams("There are groups in social media with illegal content having a big audience, and they rise sharply.")
    assert leaked("Students are late, and they rise sharply.", "Students is late.", grams("late, and they rise sharply.") | ex)
    assert not leaked("There are clubs on social media.", "There is clubs on social media.", ex)
    assert not leaked("and they rise sharply. Yes", "and they rise sharply. yes", ex)


def test_own_rows_keeps_only_safe_single_answers():
    items = [{"id": "ellipse:0", "text": "He go to school every day ."}, {"id": "persuade:0", "text": "It is fine as it is ."},
             {"id": "ellipse:1", "text": "He does not like the school food ."}, {"id": "ellipse:2", "text": "She like it a lot ."}]
    answers = [{"id": 0, "greedy": "He goes to school every day ."}, {"id": 1, "greedy": "It is fine as it is ."},
               {"id": 2, "greedy": "He does like the school food ."}, {"id": 3, "greedy": ""}]
    changed, same = cm.own_rows(items, answers)
    assert [(r["src"], r["target"]) for r in changed] == [("ellipse", "He goes to school every day .")]  # the flipped meaning and the empty one are out
    assert [r["src"] for r in same] == ["persuade"]


def test_own_rows_keeps_the_dump_of_stack_exchange_items():
    items = [{"id": 0, "src": "stackexchange", "dump": "2024-03-31", "text": "He go to school every day ."}]
    changed, _ = cm.own_rows(items, [{"id": 0, "greedy": "He goes to school every day ."}])
    assert (changed[0]["src"], changed[0]["dump"]) == ("stackexchange", "2024-03-31")  # check_rows refuses the row without it


def test_build_good_leaves_out_answers_that_are_held_out_sentences(tmp_path, monkeypatch):
    import json
    from nitpicky_data import clean_sources
    monkeypatch.setattr(cm, "CLEAN", tmp_path)
    monkeypatch.setattr(clean_sources, "held_out_texts", lambda: frozenset({"I agree with this statement."}))
    (tmp_path / "good").mkdir()
    items = [{"id": 0, "src": "persuade", "text": "I agree with these statement."}, {"id": 1, "src": "persuade", "text": "She like it a lot."}]
    (tmp_path / "good/items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    (tmp_path / "ans").mkdir()
    answers = [{"id": 0, "greedy": "I agree with this statement."}, {"id": 1, "greedy": "She likes it a lot."}]
    (tmp_path / "ans/own-12b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")
    cm.build_good(tmp_path / "ans")  # a stock answer that is also a REALEC dev/test sentence is dropped, not a crash in check_rows
    rows = [json.loads(line) for line in open(tmp_path / "good.jsonl", encoding="utf-8")]
    assert [r["target"] for r in rows] == ["She likes it a lot."]


def test_easy2_adds_only_new_rows():
    from nitpicky_data.clean_mix import lre_rows
    easy = [{"text": "a b", "target": "a c", "src": "script_errors"}]
    pairs = [{"input": "a b", "target": "a c", "kind": "lr_realword", "source": "tatoeba"},
             {"input": "i met anna", "target": "i met Anna", "kind": "lr_cap_name", "source": "stackexchange"},
             {"input": "i met anna", "target": "i met Anna", "kind": "lr_cap_name", "source": "stackexchange"}]
    assert lre_rows(easy, pairs) == [{"text": "i met anna", "target": "i met Anna", "kind": "lr_cap_name", "host": "stackexchange", "src": "script_errors"}]


def test_partial_answers_teach_only_their_own_fixes():
    line = "$STARTSEPL|||SEPR$KEEP NowadaysSEPL|||SEPR$KEEP peopleSEPL|||SEPR$KEEP spendsSEPL|||SEPR$TRANSFORM_VERB_VBZ_VB"
    assert cm.partial(line) == "$STARTSEPL|||SEPR<PAD> NowadaysSEPL|||SEPR<PAD> peopleSEPL|||SEPR<PAD> spendsSEPL|||SEPR$TRANSFORM_VERB_VBZ_VB"
    assert cm.partial("aSEPL|||SEPR$KEEPSEPL__SEPR$APPEND_b") == "aSEPL|||SEPR<PAD>SEPL__SEPR$APPEND_b"  # the trainer reads the first tag only


def test_complete_adds_the_missed_fixes_without_fixing_a_spot_twice():
    from nitpicky_eval.ensemble import changes
    add = lambda text, answer, teacher: cm.complete(text, answer, changes(text, teacher))
    # a fix away from the human's is added
    assert add("Nowadays people spends money.", "Nowadays people spend money.", "Nowadays, people spends money.") == "Nowadays, people spend money."
    # one that touches the human's own fix is the same spot fixed twice, so it is left out
    assert add("the advent of internet a lot", "the advent of the Internet a lot", "the advent of the internet a lot") == "the advent of the Internet a lot"
    assert add("Why we shouldn't pay?", "Why shouldn't we pay?", "Why shouldn't we pay?") == "Why shouldn't we pay?"
    # unless it only changes punctuation
    assert add("In Yemen It will fall.", "In Yemen it will fall.", "In Yemen, It will fall.") == "In Yemen, it will fall."
    assert add("with 14,5 millions of boys", "with 14,5 million of boys", "with 14.5 millions of boys") == "with 14.5 million of boys"
    assert add("He go.", "He goes.", "He go.") == "He goes."
