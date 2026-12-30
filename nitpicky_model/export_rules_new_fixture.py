"""Writes shared/fixtures/rules-new.json: what nitpicky_model/rules_new.py gives on public-domain book sentences with a few mistakes put in, and on the
cases of test_rules_new.py, for the JS (test-rules-new.js) and Rust tests: the text rules (apply_text), the edits of the switches semi and split (pre_edits), too_fix,
dup_fix, than_fix, edit_gated (gates b, c, d, on the edits from the writer's text to the final text), respelled, reads_as_sentence (gate a) and a_an.
Every row where a rule fires is kept (up to a cap), and as many that it leaves alone. Seeded.

uv run --no-sync python -m nitpicky_model.export_rules_new_fixture
"""
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nitpicky_model import rules_new as r

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "shared" / "fixtures" / "rules-new.json"
CAP = 220  # rows that fire, per function; the same number of quiet ones


def switches(rules):
    r.RULES.update(rules)  # a worker starts with the rules as shipped


def read_sets():
    """Public-domain book sentences (nitpicky_data/voice_set.py), several times over: main() mutates each copy differently. Never an evaluation set: this file is public."""
    lines = (ROOT / "eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n")
    return [(s, s) for s in lines if s] * 6


def mutate(text, rng):
    """A few mistakes the rules are for, put into a clean text (deterministic given rng)."""
    words = text.split(" ")
    out = []
    for w in words:
        k = rng.random()
        if w.endswith("n't") and k < 0.3:
            w = w.replace("n't", "n;t")
        elif re.fullmatch(r"[a-z]{7,}", w) and k < 0.04:
            i = rng.randrange(2, len(w) - 2)
            w = w[:i] + " " + w[i:]
        elif w == "to" and k < 0.2:
            w = "too"
        elif w in ("dr", "Dr", "Mr", "Mrs", "Ms") and k < 0.9:
            w = w.lower().rstrip(".")
        elif w in ("went", "ran", "took", "made", "said") and k < 0.3:
            w = {"went": "goed", "ran": "runned", "took": "taked", "made": "maked", "said": "sayed"}[w]
        out.append(w)
    t = " ".join(out)
    if rng.random() < 0.1 and len(words) > 6:  # a bracket without its spaces
        i = rng.randrange(1, len(words) - 4)
        t = " ".join(words[:i]) + "(" + " ".join(words[i:i + 3]) + ")" + " ".join(words[i + 3:])
    return t


def bmp(text):
    return all(ord(c) < 0x10000 for c in text)


def pick(rows, fires, rng):
    """Up to CAP rows where fires(row) is true and as many where it is not."""
    yes, no = [x for x in rows if fires(x)], [x for x in rows if not fires(x)]
    rng.shuffle(yes), rng.shuffle(no)
    return yes[:CAP] + no[:CAP]


def case_strings():
    """Every string in test_rules_new.py's case tables."""
    import ast
    tree = ast.parse((ROOT / "nitpicky_model" / "test_rules_new.py").read_text(encoding="utf-8"))
    return sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and 0 < len(n.value) < 120})


def main():
    from nitpicky_eval.easy_merge import span_edits
    r.RULES["name_capitals"] = True  # opt-in in the apps; the fixture holds its rows too
    r.RULES["spelling_dialect"] = False  # the fixture is the rules without the dialect fix; the dialect fix is on by default now
    rng = random.Random(11)
    pairs = read_sets()
    # writer's text, text after the other layers: the finals as they are, then mutated ones (src = the writer's, out = mutated)
    base = [(s, o) for s, o in pairs if len(o) < 1500]
    mutated = [(s, mutate(s, rng)) for s, _ in base[:3000]]
    texts = [(s, o) for s, o in base + mutated if bmp(s + o)]  # offsets are Python's (code points): JS's are UTF-16, so no astral characters
    cases = case_strings()
    texts += [(c, c) for c in cases] + [(c.lower(), c) for c in cases]
    lowered = [(o.lower(), o) for _, o in base[:400]]
    texts += lowered

    text = [{"src": s, "out": o, "expected": r.apply_text(s, o)} for s, o in pick(texts, lambda x: r.apply_text(*x) != x[1], rng)]
    text += [{"src": c, "out": c, "expected": r.apply_text(c, c)} for c in cases]
    sentences = [o for _, o in texts]
    pre = [{"src": s, "expected": [{k: v for k, v in e.items() if k != "rule"} for e in r.pre_edits(s)]} for s in pick(sentences + cases, lambda s: bool(r.pre_edits(s)), rng)]  # without the rule id
    # the edge cases of the apostrophe rule (names, paths, another language: no edit) are always in, whatever the sample picked
    seen = {x["src"] for x in pre}
    pre += [{"src": s, "expected": [{k: v for k, v in e.items() if k != "rule"} for e in r.pre_edits(s)]} for s in case_strings() if s not in seen and (
        s in ("yeah Im fine", "Yeah Im fine.", "yeah Im fine.") or any(k in s for k in ("Im said", "Jony Ive", "im\\docs", "/im/", "Ich bin im", "Wir sehen uns")))]
    too = [{"src": s, "expected": r.too_fix(s)} for s in pick(sentences + cases, lambda s: r.too_fix(s) != s, rng)]
    # dup_fix and than_fix (each under its own switch), on the texts, texts with a closed-class word doubled, and "than" turned into "that"
    doubled = [" ".join(w + " " + w if w.lower() in r.CLOSED_CLASS and rng.random() < 0.25 else w for w in t.split(" ")) for t in sentences[:3000]]
    thatted = [t.replace(" than ", " that ") for t in sentences if " than " in t]
    with r.only("dup"):
        dup = [{"src": s, "expected": r.dup_fix(s)} for s in pick(sentences + cases + doubled, lambda s: r.dup_fix(s) != s, rng)]
    with r.only("than"):
        than = [{"src": s, "expected": r.than_fix(s)} for s in pick(sentences + cases + thatted, lambda s: r.than_fix(s) != s, rng)]
    # edit_gated: the edits that turn a writer's text into the mutated or final text, plus the cases' own pairs
    gate = []
    for s, o in texts:
        if len(s) < 600 and s != o:
            for e in span_edits(s, o):
                e = {k: e[k] for k in ("start", "end", "replacement")}
                gate.append({"src": s, "edit": e, "expected": r.edit_gated(s, e)})
    handmade = [("He saw a historic event.", "He saw an historic event."), ("He saw a apple fall.", "He saw an apple fall."),
                ("It was the the best day.", "It was the best day."), ("She had had enough.", "She had enough."),
                ("However hard he tried it failed.", "However, hard he tried it failed."), ("However the plan failed.", "However, the plan failed."),
                ("Besides the cost it was slow.", "Besides, the cost it was slow."), ("We went to to the shop.", "We went to the shop."),
                ("He is a honest man.", "He is an honest man."), ("It is very very good.", "It is very good."),
                ("But it failed, however the plan held.", "But it failed, however, the plan held.")]
    for s, o in handmade:
        for e in span_edits(s, o):
            e = {k: e[k] for k in ("start", "end", "replacement")}
            gate.append({"src": s, "edit": e, "expected": r.edit_gated(s, e)})
    gate = pick(gate, lambda x: x["expected"], rng)
    pairs_r = [("That;s", "That's"), ("shoul dn't", "shouldn't"), ("everyday", "every day"), ("I'm", "Im"), ("don;t", "don't"), ("a b", "ab"),
               ("mis spelled", "misspelled"), ("teh", "the"), ("you;re ok", "you're ok"), ("x;y", "xy"), ("cant", "can't"), ("", "")]
    respelled = [{"old": o, "neu": n, "expected": r.respelled(o, n)} for o, n in pairs_r]
    for sw in ("semi", "split"):
        with r.only(sw):
            respelled += [{"old": o, "neu": n, "expected": r.respelled(o, n), "only": sw} for o, n in pairs_r]
    lines = [l for t in sentences[:3000] for l in t.split("\n") if l.strip()] + cases + ["- apples and pears", "1. one two", "• a very long list item that goes on and on and on"]
    sentence = [{"line": l, "expected": r.reads_as_sentence(l)} for l in pick(lines, lambda l: r.reads_as_sentence(l), rng)]
    words = sorted({w for t in sentences[:3000] for w in re.findall(r"[A-Za-z0-9][\w'-]*", t)} | {"hour", "one-time", "FBI", "11th", "historic"})
    rng.shuffle(words)
    an = [{"word": w, "expected": r.a_an(w)} for w in words[:400] + ["hour", "one-time", "FBI", "11th", "historic", "umbrella", "x", "8"]]
    # every slip of the negatives (as typed, and with each place the apostrophe can stand), and every row of phrases.json between neighbours it allows and forbids
    from nitpicky_model.edits import APOSTROPHE_SLIPS, NEGATIVE_SLIPS, apply_edits, misspelled_negative
    slips = sorted({w for k in (*NEGATIVE_SLIPS, *APOSTROPHE_SLIPS) for w in [k, *(k[:i] + "'" + k[i:] for i in range(len(k) + 1))]} | {"don't", "means't", "Don's", "didn’t'", "DID'NT", "did’nt"})
    negative = {w: misspelled_negative(w) for w in slips}
    made = []
    lists = r.phrases_json()
    for rows_ in (lists["phrases"], lists["name-capitals"]):
        for wrong, _, cond in rows_:
            c = {k: v.split() for k, v in cond.items()}
            befores = ["", "Then it was ", "We say, "] + [f"So {w} " for k in ("prev", "not_prev") for w in c.get(k, [])[:2] if w[0].isalpha()]
            afters = [".", " zebra.", ", ok"] + [f" {w} it." for k in ("next", "not_next", "never") for w in c.get(k, [])[:2]]
            made += [b + (wrong if b else wrong[0].upper() + wrong[1:]) + a for b in befores for a in afters]
    named = [f"Then it was {n.lower()}." for n in lists["names"].split(", ")] + [f"Then it was {n[0].upper()}{n[1:].lower()}." for n in lists["recase"].split(", ")] + ["New zealand is far.", "i saw new zealand."]
    made += [f"{wrong} i saw" for wrong in ("gmail", "alot", "ALOT", "with  out", "with\tout", "with\nout")] + ["see alot.txt, /alot and `alot`", "x = foo();\ny = alot;\nz = bar();"]
    # every pattern's own example, as written, in capitals and with a word before it
    shown = [x for *_, example, fixed in lists["patterns"]["rows"] for x in (example, fixed, example.lower(), example.upper(), "Well, " + example)]
    for _, _, example, fixed in lists["patterns"]["rows"]:
        assert apply_edits(example, r.phrase_edits(example)) == fixed, example
    picked = pick(sentences + cases, lambda s: bool(r.phrase_edits(s)), rng)[:60] + shown + made + named
    both = set(made[:40] + named[:9])
    asked = [(s, caps) for s in picked for caps in ((True, False) if s in both else (True,))]
    with ProcessPoolExecutor(initializer=switches, initargs=(dict(r.RULES),)) as pool:
        phrases = [{"src": s, "caps": caps, "expected": edits} for (s, caps), edits in zip(asked, pool.map(r.phrase_edits, *zip(*asked), chunksize=500))]
    fired = {x["src"][e["start"]:e["end"]].lower() for x in phrases for e in x["expected"]}
    assert all(" ".join(row[0]) in fired for rows_ in r.phrase_table().values() for row in rows_), "a row of the table never fires"
    from nitpicky_model.test_rules_new import ARTICLES, ARTICLES_KEEP, HELD, MEND
    mend = [{"src": s, "edit": e, "expected": r.mend(s, [e])[0]["replacement"]} for s, old, new, _ in MEND
            for e in [{"start": s.index(old), "end": s.index(old) + len(old), "replacement": new}]]
    held = [{"src": s, "edit": e, "expected": r.held(s, e)} for s, old, new, _ in HELD
            for e in [{"start": s.index(old), "end": s.index(old) + len(old), "replacement": new}]]
    articles = [{"src": s, "expected": r.apply_text(s, s)} for s in [*ARTICLES, *ARTICLES_KEEP]]
    out = {"articles": articles, "mend": mend, "held": held, "negative": negative, "phrases": phrases, "text": text, "pre": pre, "too": too, "gate": gate, "respelled": respelled, "sentence": sentence, "an": an, "dup": dup, "than": than}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in out.items()}, f"-> {OUT} ({OUT.stat().st_size // 1024} KiB)")
    print("firing:", {"text": sum(x["src"] != x["expected"] or x["out"] != x["expected"] for x in text), "pre": sum(bool(x["expected"]) for x in pre),
          "too": sum(x["src"] != x["expected"] for x in too), "dup": sum(x["src"] != x["expected"] for x in dup),
          "than": sum(x["src"] != x["expected"] for x in than), "gate": sum(x["expected"] for x in gate)})


if __name__ == "__main__":
    main()
