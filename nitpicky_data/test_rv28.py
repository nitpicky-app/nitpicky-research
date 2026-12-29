"""Self-check for RV28's instruction prompt and task checks (no pytest in the test machine env): python -m nitpicky_data.test_rv28"""
import os
import sys

from nitpicky_data.rv28 import (casual_ok, flow_ok, formal_ok, grade, instruction_line, long_words, openings_repeated, sentences,
                                short_sentences, shorter_ok, simpler_ok, split_ok, syllables, task_ok)


def test_counts():
    assert [syllables(w) for w in ("cat", "table", "make", "readability", "the", "simple", "banana", "jumped", "wanted")] == [1, 2, 1, 5, 1, 2, 3, 1, 2]
    assert sentences("He left. She stayed! Did they? \"Yes,\" said Ann.") == ["He left.", "She stayed!", "Did they?", "\"Yes,\" said Ann."]
    assert short_sentences("He left. She stayed at home all day long. It rained.") == 2
    assert openings_repeated("He ran. He fell. She laughed. He cried.") == 1  # only neighbours count
    assert openings_repeated("The dog ran. The cat sat. The bird flew.") == 0  # an article opening counts with its next word
    assert openings_repeated("The dog barked. The dog was old. The dog slept.") == 2
    assert long_words("An unbelievable, extraordinary day.") == 2
    assert grade("The cat sat on the mat.") < grade("Notwithstanding considerable organisational difficulties, administrators implemented comprehensive reforms.")


def test_shorter():
    src = "In the end, the committee made the decision to go ahead and approve the new plan for the park after a long debate."  # 23 words
    assert shorter_ok(src, "After a long debate, the committee approved the new plan for the park.")  # 13 <= 0.85 x 23
    assert not shorter_ok(src, "In the end, the committee made the decision to approve the new plan for the park after a long debate.")  # 21/23
    assert not shorter_ok(src, src)


def test_simpler():
    src = ("The municipality subsequently commenced an extensive investigation regarding the unauthorised utilisation of "
           "community facilities.")
    assert simpler_ok(src, "The town then began a long inquiry into the misuse of shared buildings.")
    assert not simpler_ok(src, src)
    # cutting words alone (same hard vocabulary) is not simpler
    assert not simpler_ok(src, "The municipality subsequently commenced an extensive investigation regarding unauthorised utilisation.")


def test_split():
    src = "The storm hit the coast on Monday and it knocked out power to thousands of homes, so schools across the region closed."
    assert split_ok(src, "The storm hit the coast on Monday. It knocked out power to thousands of homes, so schools across the region closed.")
    assert not split_ok(src, src)
    assert not split_ok("He left. She stayed.", "He left. She stayed. They were both very tired that day.")  # more sentences, longer mean


def test_flow():
    choppy = "He opened the door. He looked outside. It was dark. He went back to bed."
    assert flow_ok(choppy, "He opened the door and looked outside, but it was dark, so he went back to bed.")
    assert not flow_ok(choppy, choppy)
    assert flow_ok("The dog barked at the mailman every single day. The dog was old. The dog never learned.",
                   "The dog barked at the mailman every single day. It was old and never learned.")
    # joining two long sentences is flow too (fewer sentences, nothing else needed)
    assert flow_ok("The council met on Tuesday evening to discuss the budget. The members argued about the new library for hours.",
                   "The council met on Tuesday evening to discuss the budget, and the members argued about the new library for hours.")
    assert not flow_ok("The council met on Tuesday evening to discuss the budget for next year.",
                       "On Tuesday evening, the council met to discuss next year's budget.")


def test_formality():
    assert formal_ok(-1.0, 0.0) and not formal_ok(-1.0, -0.5) and not formal_ok(0.0, -1.0)
    assert casual_ok(1.0, 0.0) and not casual_ok(1.0, 0.5) and not casual_ok(0.0, 1.0)
    assert task_ok("formal", "a", "b", formality=(-1.0, 0.0)) and not task_ok("casual", "a", "b", formality=(-1.0, 0.0))


def test_task_ok_dispatch_and_prompt():
    assert task_ok("clearer", "a b c", "a b c")  # the default has no task check (the gate judges it, as today)
    assert task_ok("shorter", "one two three four five six seven eight nine ten", "one two three four five")
    try:
        task_ok("louder", "a", "b")
        raise AssertionError("unknown instruction accepted")
    except KeyError:
        pass
    assert instruction_line("clearer") == "" and instruction_line("") == ""
    assert instruction_line("shorter") == "Instruction: Make it shorter\n"
    sys.path.insert(0, "training")
    from run_state import prompt
    os.environ["TASK"] = "rewrite"
    try:
        base = prompt("Hi.", "x [*]", "mid")
        assert prompt("Hi.", "x [*]", "mid", instruction="clearer") == base  # the default prompt is byte-identical to today's
        assert prompt("Hi.", "x [*]", "mid", instruction="split") == (
            "Context: x [*]\nChange: mid\nInstruction: Split long sentences\nRewrite this text so it reads more clearly, in the "
            "writer's own voice: Hi.\nRewritten:")
    finally:
        os.environ.pop("TASK")


def test_eligible():
    from nitpicky_data.rv28 import ELIGIBLE
    long_one = ("The storm hit the coast on Monday and it knocked out power to thousands of homes, so schools across the region "
                "closed and the roads were shut for two days.")
    assert ELIGIBLE["split"](long_one) and not ELIGIBLE["split"]("He left. She stayed at home.")
    assert ELIGIBLE["shorter"](long_one) and not ELIGIBLE["shorter"]("He left the house at noon.")
    assert ELIGIBLE["flow"]("He opened the door. He looked outside. It was dark.") and not ELIGIBLE["flow"](long_one)
    assert ELIGIBLE["simpler"]("Notwithstanding considerable organisational difficulties, administrators implemented comprehensive "
                               "reforms across the municipality.")
    assert not ELIGIBLE["simpler"]("The dog ran to the park and sat down by the old tree.")


def test_pair_ok_relaxations():
    from nitpicky_data.rv28 import pair_ok
    wordy = ("At this point in time, it is basically the case that the members of the board have come to the decision that they "
             "will not be going ahead with the plan.")
    short = "At this point the members of the board have decided that they will not go ahead with the plan."
    assert pair_ok("shorter", wordy, short) == ""  # under the 0.7 length floor, allowed for shorter only
    assert pair_ok("simpler", wordy, short).startswith(("task", "gate:facts"))
    casual_src = "I don't think it's going to work, and we'd really better wait anyway."
    formal_tgt = "I do not think it will work, and we had better wait in any case."
    assert pair_ok("formal", casual_src, formal_tgt) == ""  # contractions removed: drift toward formal is the point
    assert pair_ok("clearer", casual_src, formal_tgt).startswith("register")  # but not under the default
    assert pair_ok("casual", formal_tgt, casual_src) == ""
    assert pair_ok("formal", casual_src, "One does not think it will work, and one had better wait in any case.").startswith("register")


def test_dev_size():
    from nitpicky_data.rv28 import dev_size
    assert (dev_size(21), dev_size(117), dev_size(2000)) == (4, 23, 100)  # a small pool never lands wholly in dev


def test_discofuse_pair():
    from nitpicky_data.rv28 import discofuse_pair
    tsv = lambda *cols: chr(9).join(cols) + chr(10)  # DiscoFuse's TSV columns
    line = tsv("Melvyn Douglas originally was signed to play Sam Bailey , but the role ultimately went to Walter Pidgeon .", "",
               "Melvyn Douglas originally was signed to play Sam Bailey .", "The role ultimately went to Walter Pidgeon .",
               "SINGLE_S_COORD", ", but", "0.0", "0.0")
    assert discofuse_pair(line) == (
        "Melvyn Douglas originally was signed to play Sam Bailey. The role ultimately went to Walter Pidgeon.",
        "Melvyn Douglas originally was signed to play Sam Bailey, but the role ultimately went to Walter Pidgeon.", "SINGLE_S_COORD")
    pair = tsv("Plaza Hotel : A historic hotel in Manhattan .", "Trump purchased it in 1988 .",
               "Plaza Hotel : A historic hotel in Manhattan .", "Trump purchased the Plaza Hotel in 1988 .", "PAIR_ANAPHORA", "", "0.0", "1.0")
    assert discofuse_pair(pair)[1] == "Plaza Hotel: A historic hotel in Manhattan. Trump purchased it in 1988."
    assert flow_ok(*discofuse_pair(line)[:2])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
