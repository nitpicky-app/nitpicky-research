"""Which of a tagger's edits count as right, wrong, or neither."""
from nitpicky_data.verifier_rows import edit_rows


def labels(row, hyp):
    return [(r["after"], r["label"]) for r in edit_rows(row, hyp)]


def test_rows_have_both_classes():
    row = {"text": "She go home and eat the cake .", "target": "She goes home and eat the cake .", "neg": True}
    got = labels(row, "She goes home and eats a cake .".replace("eats", "eat"))
    assert got == [("She goes home and eat the cake .", 1), ("She go home and eat a cake .", 0)]  # each edit is applied alone


def test_a_different_fix_of_the_same_place_is_left_out():
    row = {"text": "She go home .", "target": "She goes home .", "neg": True}
    assert labels(row, "She went home .") == []


def test_partly_marked_essays_give_no_wrong_edits():
    row = {"text": "She go home and eat the cake .", "target": "She goes home and eat the cake .", "neg": False}
    assert labels(row, "She goes home and eat a cake .") == [("She goes home and eat the cake .", 1)]


def test_every_edit_of_correct_text_is_wrong():
    row = {"text": "And then nothing .", "target": "And then nothing .", "neg": True}
    assert [l for _, l in labels(row, "And then , nothing .")] == [0]
    assert edit_rows(row, row["text"]) == []


def test_auc_and_split():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
    from job_verifier import auc, split
    assert auc([0.1, 0.9], [0, 1]) == 1.0 and auc([0.9, 0.1], [0, 1]) == 0.0 and auc([0.5, 0.5], [0, 1]) == 0.5
    train, dev = split([{"before": str(k // 3), "label": 1} for k in range(300)])
    assert dev and not {r["before"] for r in train} & {r["before"] for r in dev}
