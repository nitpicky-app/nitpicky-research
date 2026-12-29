"""Training data for the sound-alike head: every use of a confusion-set word in clean text is a labelled example.

The head sits on the frozen browser model and reads the model's view of the word's first token; it picks the set member that
belongs there. Half the examples show the word swapped for another member of its set (the label stays the original), so the head
learns to spot the slip from the context. Words are the browser model's own tokens (spaCy's tokenizer, so "it's" is "it" + "'s").

Sources, as for the run-on model: clean C4_200M web sentences (benchmark sentences held back), Wikinews training-split sentences and
the fixed side of the Stack Exchange edits (casual register).

uv run --no-sync --extra models python -m nitpicky_data.soundalike   -> data/soundalike/{train,dev}.jsonl
"""
import json
import random
from collections import Counter
from pathlib import Path

OUT = Path("data/soundalike")
# Each member is a token sequence as spaCy splits it. Sets stay small and unambiguous by spelling; "it 's" also covers "it has".
SETS = [
    [("its",), ("it", "'s")],
    [("your",), ("you", "'re")],
    [("their",), ("there",), ("they", "'re")],
    [("then",), ("than",)],
    [("to",), ("too",)],
    [("lose",), ("loose",)],
    [("whose",), ("who", "'s")],
    [("were",), ("where",), ("we", "'re")],
    [("affect",), ("effect",)],
    [("accept",), ("except",)],
    [("advice",), ("advise",)],
    [("quiet",), ("quite",)],
    [("weather",), ("whether",)],
    [("passed",), ("past",)],
    # Common confusions beyond the first 14, a broad list ; thresholds from real
    # fiction and casual text switch off any set that fires on correct writing.
    [("desert",), ("dessert",)], [("pair",), ("pear",)], [("complement",), ("compliment",)], [("stationary",), ("stationery",)],
    [("breath",), ("breathe",)], [("brake",), ("break",)], [("peek",), ("peak",), ("pique",)], [("lightning",), ("lightening",)],
    [("principal",), ("principle",)], [("everyday",), ("every", "day")], [("piece",), ("peace",)], [("plain",), ("plane",)],
    [("role",), ("roll",)], [("weak",), ("week",)], [("hear",), ("here",)], [("knew",), ("new",)], [("write",), ("right",)],
    [("wait",), ("weight",)], [("waist",), ("waste",)], [("allowed",), ("aloud",)], [("bare",), ("bear",)], [("course",), ("coarse",)],
    [("council",), ("counsel",)], [("whole",), ("hole",)], [("meat",), ("meet",)], [("threw",), ("through",)],
    [("board",), ("bored",)], [("fair",), ("fare",)], [("heel",), ("heal",)], [("choose",), ("chose",)], [("cite",), ("site",), ("sight",)],
    [("discreet",), ("discrete",)], [("elicit",), ("illicit",)], [("further",), ("farther",)], [("hanger",), ("hangar",)],
    [("insure",), ("ensure",)], [("moral",), ("morale",)], [("personal",), ("personnel",)], [("precede",), ("proceed",)],
    [("sole",), ("soul",)], [("tail",), ("tale",)], [("vain",), ("vein",)], [("wander",), ("wonder",)], [("whine",), ("wine",)],
]
MEMBERS = [m for s in SETS for m in s]  # the head's outputs; each set masks to its own members
SET_OF = {m: k for k, s in enumerate(SETS) for m in s}
PER_MEMBER = 12_000  # cap, so "to" and "there" don't drown the rest


def cased(member, like):
    """The member in the case of the word it replaces ("Their" -> "There")."""
    return tuple(member[0][:1].upper() + member[0][1:] if i == 0 and like[:1].isupper() else t for i, t in enumerate(member))


def find(tokens):
    """(position, member) for each confusion-set word in a token list, longest member first."""
    low = [t.lower() for t in tokens]
    out, k = [], 0
    while k < len(tokens):
        for m in sorted(MEMBERS, key=len, reverse=True):
            if tuple(low[k:k + len(m)]) == m:
                out.append((k, m))
                k += len(m) - 1
                break
        k += 1
    return out


def write_meta():
    """The head's outputs and each set's members, for training/job_soundalike.py and the extension."""
    (OUT / "meta.json").write_text(json.dumps({"members": [list(m) for m in MEMBERS], "sets": [[MEMBERS.index(m) for m in s] for s in SETS]}),
                                   encoding="utf-8")


def main(dev_share=0.03):
    import spacy

    from .gector_stage import test_sentences, web_sentences
    from .rewrite_set import SENTENCE_BREAK, split_of
    from .sources import wikinews
    rng = random.Random(51)
    nlp = spacy.blank("en")
    texts = web_sentences(test_sentences(), 3_000_000)
    texts += [json.loads(line)["target"] for line in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    for doc, paras in wikinews():
        if split_of(doc) == "train":
            texts += [s for p in paras for s in SENTENCE_BREAK.split(p)]
    texts = [t for t in dict.fromkeys(texts) if 5 <= len(t.split()) <= 50 and t.isascii()]
    rng.shuffle(texts)
    seen, rows = Counter(), {"train": [], "dev": []}
    for doc in nlp.pipe(texts, batch_size=2000):
        tokens = [t.text for t in doc if not t.is_space]
        for pos, member in find(tokens):
            if seen[member] >= PER_MEMBER:
                continue
            seen[member] += 1
            shown = list(tokens)
            options = [m for m in SETS[SET_OF[member]] if m != member]
            swapped, shown_member = rng.random() < 0.5, member
            if swapped:  # the slip: another member of the set in its place
                shown_member = rng.choice(options)
                shown[pos:pos + len(member)] = cased(shown_member, tokens[pos])
            rows["dev" if rng.random() < dev_share else "train"].append(
                {"tokens": shown, "pos": pos, "label": MEMBERS.index(member), "shown": MEMBERS.index(shown_member), "set": SET_OF[member]})
        if all(seen[m] >= PER_MEMBER for m in MEMBERS):
            break
    OUT.mkdir(parents=True, exist_ok=True)
    write_meta()
    for split, items in rows.items():
        (OUT / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
        print(split, len(items))
    print({" ".join(m): seen[m] for m in MEMBERS})


if __name__ == "__main__":
    main()
