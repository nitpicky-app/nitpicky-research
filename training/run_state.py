"""Checks for resuming a training run . Plain Python, so it is tested on the test machine and copied to the
GPU machine next to remote_llm.py."""


def check_resume(state, steps, rows, wanted):
    """state: the loaded checkpoint (None if there was none); steps, rows: this run's; wanted: a resume or an anneal was asked for.
    Raises rather than silently start from step 0 (and pay for the whole run again) or continue at the wrong data position."""
    if state is None:
        if wanted:
            raise RuntimeError("a resume or an anneal was asked for, but there is no checkpoint to load")
        return
    for key, here in (("steps", steps), ("rows", rows)):
        saved = state.get(key)
        if saved is None:
            print(f"checkpoint has no {key!r} (saved before 2026-11-19): not checked", flush=True)
        elif saved != here:
            raise RuntimeError(f"checkpoint {key} {saved} != this run's {here}: a different data set or tokenizer; refusing to resume")


PROMPT = "Fix grammatical errors in this sentence: {}\nCorrected:"
REWRITE_PROMPT = "Rewrite this text so it reads more clearly, in the writer's own voice: {}\nRewritten:"  # RW2, with TASK=rewrite


# The fixed instruction set. "clearer" is the default and adds no line, so its prompt is today's byte for byte.
INSTRUCTIONS = {"clearer": "Make it clearer", "shorter": "Make it shorter", "simpler": "Make it simpler",
                "flow": "Make it flow better", "split": "Split long sentences", "formal": "Make it more formal",
                "casual": "Make it more casual"}


def prompt(text, context="", amount="", instruction=""):
    """The corrector's prompt; L7 puts one 'Context:' line before it when there is context, else it is L1's exactly.
    TASK=rewrite (the rewriter student, RW2) asks for a rewrite instead. amount (RV12/RV13's change-ratio token: low, mid or high)
    adds one 'Change:' line after the context; none = the prompt as before. instruction (RV28, a key of INSTRUCTIONS) adds one
    'Instruction:' line after it; none or "clearer" = no line."""
    import os
    template = REWRITE_PROMPT if os.environ.get("TASK") == "rewrite" else PROMPT
    ask = INSTRUCTIONS[instruction] if instruction and instruction != "clearer" else ""
    return ((f"Context: {context}\n" if context else "") + (f"Change: {amount}\n" if amount else "")
            + (f"Instruction: {ask}\n" if ask else "") + template.format(text))


def context_window(doc, k, before=4, after=2, cap=120):
    """The sentences around doc[k] (up to `before` ahead, `after` behind), the sentence itself shown as [*]. Over `cap` words,
    the farthest sentence is dropped first, a following one before a preceding one at the same distance. '' when nothing is left."""
    # (distance, side, index): side 0 = preceding, 1 = following, so at a tie the following one sorts last and is dropped first
    near = sorted([(k - j, 0, j) for j in range(max(0, k - before), k)] + [(j - k, 1, j) for j in range(k + 1, min(len(doc), k + after + 1))])
    while near and sum(len(doc[j].split()) for *_, j in near) > cap:
        near.pop()
    keep = {j for *_, j in near}
    if not keep:
        return ""
    head = " ".join(doc[j] for j in sorted(keep) if j < k)
    tail = " ".join(doc[j] for j in sorted(keep) if j > k)
    return " ".join(x for x in (head, "[*]", tail) if x)


def seeded_order(rows, seed):
    """The training rows for a seed. Seed 0 is the file's order (as every run so far); another seed is a reordered copy."""
    import random
    if not seed:
        return rows
    out = list(rows)
    random.Random(seed).shuffle(out)
    return out


def edit_weights(src_ids, ans_ids, weight):
    """Per-token loss weights for an answer (L5 arm 2b, edit-weighted training after Junczys-Dowmunt et al. 2018): answer tokens
    in a stretch that differs from the input weigh `weight`, copied tokens and anything after the input's last token (the end token)
    weigh 1. Token ids in, floats out, one per answer token."""
    from difflib import SequenceMatcher
    out = [1.0] * len(ans_ids)
    if weight == 1.0:
        return out
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, src_ids, ans_ids, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            for j in range(j1, min(j2, len(ans_ids) - 1)):  # the answer's last token is the end token (encode appends it): weight 1
                out[j] = weight
    return out
