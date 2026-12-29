"""Training data for fine-tuning gotutiyan's GECToR-DeBERTa-large: a stage-3-like pass with W&I replay, and the same plus restraint rows.

replay:    W&I train (annotator 0, its correct sentences kept unchanged) + 10,000 corrected cLang-8 pairs, so it doesn't drift to W&I alone.
restraint: replay + 12,000 clean human sentences (Gutenberg fiction, Tatoeba, Wikinews) left unchanged, tagged all-$KEEP.
web1, web3, web6: restraint + CWEB's training part once, three or six times + 4,000 clean C4 web sentences (round two).
web3h: web3 + 5,000 pairs whose input lost a compound's hyphen ("long term" for "long-term"), for recall.
web3hw: web3h + 30,000 filtered WikEd corrections (round four), for recall on error-dense formal writing.
web3hp: web3h + 3,500 capital and comma pairs (G8): clean web sentences from an unused C4_200M shard with a proper noun, the first
word or "I" lowercased, or the comma after an opening word ("However,") removed; the model learns to restore them.
web3hs: web3h + 2,500 one-letter typos and 1,500 run-together words, relabelled for the new $SPELL and $SPLIT labels (G8).
web3he: web3h + 3,000 run-on sentences (consecutive Wikinews sentences fused, comma-spliced, or with no punctuation at all) and about
3,900 sound-alike slips (its/it's, your/you're, their/there/they're, then/than, would of...) in clean web text (G8b).
web3heb: the same kinds about four times larger (12,000 run-ons, about 18,000 slips), to test whether more pairs teach more.
web3hg: web3heb + G24's weak kinds (weak_pairs): hard agreement, short run-ons, sound-alikes in all 58 sets, apostrophes.
web3hg25: web3hg + G25's pairs (g25_pairs): possessives, unchanged look-alikes, and real human fixes of the weak kinds.
Sentences are split by the same spaCy tokenizer the tagger uses at inference, so training and use see the same words.
Grammarly's preprocess_data.py (Apache 2.0, copied to data/gector/grammarly) turns each pair into tags; it keeps unchanged pairs.
Every benchmark and held-out sentence is left out (open_set.test_sentences).

uv run --extra models python -m nitpicky_data.gector_stage [names...]   # no names: every file
"""
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from nitpicky_eval.grammar import annotator

from .open_set import key, test_sentences

OUT = Path("data/job-gector")
WI = "data/job-wi/rewrite-wi.{}.jsonl"
RESTRAINT = "data/job-restraint/rewrite-learnerclean.train.jsonl"  # its cLang-8 pairs and its clean unchanged sentences
PREPROCESS = Path("data/gector/grammarly/utils/preprocess_data.py")
CWEB_TRAIN = "data/cweb-train.jsonl"
SCALE_A = "data/job-scale/rewrite-scale-a.train.jsonl"  # its clean C4 web sentences
HYPHENATED = re.compile(r"(?<![\w-])([a-z]{2,})-([a-z]{2,})(?![\w-])")
HYPHEN_PAIRS = 5_000
WIKED_TRAIN = "data/wiked-train.jsonl"  # 30,000 filtered WikEd fixes, from nitpicky_data.wiked
C4_ZIP, PAIR_SHARD = "data/c4_200m/data.zip", "C4_200M.tsv-00003-of-00010"  # shards 0-2 feed other data; 3 is unused
VOCAB = "eval_sets/rewrite_vocab.txt"  # lowercase words seen in our fiction, news and Tatoeba text
# Opening words whose comma is near-obligatory (the comma after "So" or "Also" is often left out on purpose, so those aren't here).
OPENER = re.compile(r"^(However|Therefore|For example|For instance|In fact|Moreover|Meanwhile|Of course|Unfortunately|Fortunately|"
                    r"Additionally|Furthermore|In addition|As a result|In other words|Nevertheless|Nonetheless|Consequently|"
                    r"Otherwise|In conclusion|In short|On the other hand|Similarly|Likewise|Ideally|Surprisingly|Interestingly),\s")
PAIR_COUNTS = {"proper_noun": 1_400, "first_word": 300, "pronoun_i": 300, "opener_comma": 1_500}


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def tokens(nlp, text):
    return " ".join(t.text for t in nlp.tokenizer(text) if not t.is_space)


def tag(rows, name, nlp):
    """Rows to GECToR's tagged format, through Grammarly's own converter."""
    src, tgt, out = OUT / f"{name}.src", OUT / f"{name}.tgt", OUT / f"{name}.tagged"
    src.write_text("".join(tokens(nlp, r["input"]) + "\n" for r in rows), encoding="utf-8")
    tgt.write_text("".join(tokens(nlp, r["target"]) + "\n" for r in rows), encoding="utf-8")
    out.unlink(missing_ok=True)
    subprocess.run([sys.executable, "-X", "utf8", str(PREPROCESS), "-s", str(src), "-t", str(tgt), "-o", str(out)], check=True)
    lines = out.read_text(encoding="utf-8").splitlines()
    keep_only = sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in line.split()) for line in lines)
    print(f"{name}: {len(rows)} pairs, {len(lines)} tagged, {keep_only} all-$KEEP", flush=True)


def web_sentences(held_back, limit=400_000):
    """Clean-looking sentences from the corrected side of an unused C4_200M shard: 8-40 words, a capital first, a full stop last."""
    import io
    import zipfile
    out = []
    with zipfile.ZipFile(C4_ZIP) as z, z.open(PAIR_SHARD) as raw:
        for n, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
            if n >= limit:
                break
            parts = line.rstrip("\r\n").split("\t")
            text = parts[-1].strip() if len(parts) == 2 else ""
            if (8 <= len(text.split()) <= 40 and text[:1].isupper() and text[-1:] in ".!?" and text.isascii()
                    and "http" not in text and "  " not in text and key(text) not in held_back):
                out.append(text)
    return out


def punct_pairs(held_back, nlp):
    """Capital and comma pairs for G8: (broken input, original target). One change per sentence, its own seed."""
    rng = random.Random(16)
    texts = web_sentences(held_back)
    rng.shuffle(texts)
    vocab = set(Path(VOCAB).read_text(encoding="utf-8").split())
    want, pairs, used = dict(PAIR_COUNTS), [], set()

    def add(kind, broken, text):
        pairs.append({"input": broken, "target": text, "kind": kind, "source": "c4_200m"})
        want[kind] -= 1
        used.add(text)

    for text in texts:  # the cheap regex kinds first
        if want["opener_comma"] > 0 and OPENER.match(text):
            add("opener_comma", text.replace(",", "", 1), text)
        elif want["pronoun_i"] > 0 and re.search(r"(?<=[a-z,] )I(?= [a-z])", text):
            found = list(re.finditer(r"(?<=[a-z,] )I(?= [a-z])", text))
            spot = rng.choice(found)
            add("pronoun_i", text[:spot.start()] + "i" + text[spot.end():], text)
    rest = [t for t in texts if t not in used][:20_000]
    for doc in nlp.pipe(rest, batch_size=256):
        if want["proper_noun"] <= 0 and want["first_word"] <= 0:
            break
        text = doc.text
        first = doc[0]
        # A name mid-sentence whose lowercase form isn't an ordinary word ("Monday", "Paris"; not "Will", "May", "Bill").
        names = [t for t in doc[1:] if t.pos_ == "PROPN" and t.is_alpha and len(t) >= 3 and t.text[0].isupper() and t.text[1:].islower()
                 and not doc[t.i - 1].is_punct and t.text.lower() not in vocab]
        if want["proper_noun"] > 0 and names:
            t = rng.choice(names)
            add("proper_noun", text[:t.idx] + t.text.lower() + text[t.idx + len(t):], text)
        elif (want["first_word"] > 0 and first.is_alpha and first.pos_ not in ("PROPN", "PRON") and first.text[1:].islower()
              and first.text.lower() in vocab):
            add("first_word", first.text.lower() + text[len(first):], text)
    print("capital and comma pairs:", {k: PAIR_COUNTS[k] - v for k, v in want.items()}, f"from {len(texts)} web sentences", flush=True)
    assert all(p["input"] != p["target"] and p["input"].lower() == p["target"].lower() or p["kind"] == "opener_comma" for p in pairs)
    return pairs


def spell_pairs(held_back, avoid, typos=2_500, joins=1_500):
    """Typo and run-together pairs for the $SPELL and $SPLIT labels (G8), from the same unused shard, its own seed. A pair is kept only
    when the dictionary gives back exactly the original, so the label always matches what inference will do."""
    from nitpicky_model.spell import LETTERS, correct, known, split
    rng = random.Random(18)
    texts = [t for t in web_sentences(held_back) if t not in avoid]
    rng.shuffle(texts)
    pairs, want = [], {"typo": typos, "join": joins}
    for text in texts:
        if want["typo"] <= 0 and want["join"] <= 0:
            break
        words = list(re.finditer(r"(?<![\w'-])[a-z]+(?![\w'-])", text))
        kind = "typo" if want["typo"] > 0 and (want["join"] <= 0 or rng.random() < 0.6) else "join"
        if kind == "typo":
            options = [m for m in words if m.start() > 0 and 4 <= len(m[0]) <= 12 and known(m[0])]
            if not options:
                continue
            m = rng.choice(options)
            w, i = m[0], rng.randrange(len(m[0]))
            op = rng.choice(("drop", "add", "change", "swap"))
            bad = {"drop": w[:i] + w[i + 1:], "add": w[:i] + rng.choice(LETTERS) + w[i:], "change": w[:i] + rng.choice(LETTERS) + w[i + 1:],
                   "swap": w[:i] + w[i + 1:i + 2] + w[i] + w[i + 2:]}[op]
            if bad == w or known(bad) or correct(bad) != w:
                continue
            broken = text[:m.start()] + bad + text[m.end():]
        else:
            options = [(a, b) for a, b in zip(words, words[1:]) if text[a.end():b.start()] == " " and len(a[0]) >= 2 and len(b[0]) >= 2
                       and known(a[0]) and known(b[0]) and not known(a[0] + b[0]) and split(a[0] + b[0]) == f"{a[0]} {b[0]}"]
            if not options:
                continue
            a, b = rng.choice(options)
            broken = text[:a.end()] + text[b.start():]
        pairs.append({"input": broken, "target": text, "kind": kind, "source": "c4_200m"})
        want[kind] -= 1
    print("spelling and split pairs:", {k: (typos if k == "typo" else joins) - v for k, v in want.items()}, flush=True)
    return pairs


# Sound-alike slips native writers make (the browser model missed all of these). Each: (pattern in clean text, wrong form).
SOUND_ALIKES = [(r"\bit's\b", "its"), (r"\bits\b", "it's"), (r"\byou're\b", "your"), (r"\byour\b", "you're"), (r"\bthey're\b", "their"),
                (r"\btheir\b", "there"), (r"\bthere(?= (?:is|are|was|were)\b)", "their"), (r"\bthan\b", "then"), (r"\bthen\b", "than"),
                (r"\b(would|could|should|must) have\b", r"\1 of"), (r"\blet's\b", "lets"), (r"\ba lot\b", "alot"),
                (r"\btoo(?= (?:much|many|late|early|long|big|small|hard|good|bad|far)\b)", "to"), (r"\bwhose\b", "who's"), (r"\blose\b", "loose")]
EASY_SOUND_PER_KIND, EASY_RUNONS = 280, 3_000


def wikinews_runs(rng, wanted, lo=25, hi=70, sizes=(2, 3, 4)):
    """Runs of 2-4 consecutive clean sentences from Wikinews training-split articles (the rewrite test's articles are left out)."""
    from .rewrite_set import ABBREVIATION, SENTENCE_BREAK, split_of
    from .sources import wikinews
    runs = []
    for doc, paras in wikinews():
        if split_of(doc) != "train":
            continue
        for para in paras:
            sents = [s for s in SENTENCE_BREAK.split(para)]
            for start in range(0, len(sents) - 1, 3 if sizes == (2, 3, 4) else min(sizes)):  # the default steps as G8b did
                group = sents[start:start + rng.choice(sizes)]
                ok = all(s.isascii() and s[:1].isupper() and s.endswith(".") and not ABBREVIATION.search(s) and '"' not in s for s in group)
                if len(group) >= 2 and ok and lo <= sum(len(s.split()) for s in group) <= hi:
                    runs.append(group)
        if len(runs) >= 3 * wanted:
            break
    return runs


def easy_pairs(held_back, avoid, runons=EASY_RUNONS, per_kind=EASY_SOUND_PER_KIND, web_lines=400_000):
    """G8b: run-on sentences and sound-alike slips the browser model let through.
    Run-ons: consecutive Wikinews sentences joined with no full stop (the next word lowercased), with a comma splice, or with every
    comma dropped as well, so a long unpunctuated run gets its stops and commas back. Sound-alikes: clean web sentences with one word
    swapped for its sound-alike ("its" for "it's", "would of", "your" for "you're"). Own seed; nothing here touches other files."""
    rng = random.Random(20)
    vocab = set(Path(VOCAB).read_text(encoding="utf-8").split())
    pairs = []
    runs = wikinews_runs(rng, runons)
    rng.shuffle(runs)
    kinds = {"fused": 0, "splice": 0, "no_punct": 0}
    for group in runs:
        if len(pairs) >= runons:
            break
        target = " ".join(group)
        if key(target) in held_back:
            continue
        kind = rng.choices(list(kinds), weights=(5, 3, 2))[0]
        parts = [group[0][:-1]]
        for s in group[1:]:
            first, rest = s.split(" ", 1) if " " in s else (s, "")
            low = first.lower() if first.lower() in vocab and first not in ("I",) else first  # names keep their capital
            parts.append(f"{low} {rest}".strip()[:-1] if s is not group[-1] else f"{low} {rest}".strip())
        joiner = ", " if kind == "splice" else " "
        broken = joiner.join(parts)
        if kind == "no_punct":
            broken = broken.replace(",", "")
        if broken == target:
            continue
        pairs.append({"input": broken, "target": target, "kind": f"runon_{kind}", "source": "wikinews"})
        kinds[kind] += 1
    texts = [t for t in web_sentences(held_back, web_lines) if t not in avoid]
    rng.shuffle(texts)
    sound = {k: 0 for k in range(len(SOUND_ALIKES))}
    for text in texts:
        if all(v >= per_kind for v in sound.values()):
            break
        options = [k for k, (pattern, _) in enumerate(SOUND_ALIKES) if sound[k] < per_kind and re.search(pattern, text, re.I)]
        if not options:
            continue
        k = rng.choice(options)
        pattern, wrong = SOUND_ALIKES[k]
        m = rng.choice(list(re.finditer(pattern, text, re.I)))
        new = m.expand(wrong) if "\\" in wrong else wrong
        new = new[:1].upper() + new[1:] if m.group(0)[:1].isupper() else new
        pairs.append({"input": text[:m.start()] + new + text[m.end():], "target": text, "kind": f"sound_{wrong.split()[-1]}", "source": "c4_200m"})
        sound[k] += 1
    print(f"easy pairs: run-ons {kinds}, sound-alikes {sum(sound.values())} "
          f"({', '.join(f'{SOUND_ALIKES[k][1]}:{v}' for k, v in sound.items())})", flush=True)
    return pairs


# Standard commas: after an opening word or phrase, before a conjunction that
# joins two full clauses, and after an opening subordinate clause.
OPENERS = ("However|Therefore|Moreover|Furthermore|Meanwhile|Nevertheless|Nonetheless|Consequently|Otherwise|Instead|Again|Plus|Besides|"
           "Anyway|Honestly|Basically|Personally|Overall|Finally|Unfortunately|Fortunately|Luckily|Sadly|Ideally|Surprisingly|Interestingly|"
           "Obviously|Clearly|Apparently|Hopefully|Similarly|Likewise|Additionally|Ultimately|In fact|For example|For instance|Of course|"
           "As a result|In addition|In other words|On the other hand|In conclusion|In short|In general|At the same time|After all|By the way")
OPENER_COMMA = re.compile(rf"^({OPENERS}), ")
# A subject pronoun after the conjunction marks a second full clause ("..., so I left"); "..., and the store" may join two nouns.
JOINED = re.compile(r"(?<=\w), (but|so|and|yet) (I|you|he|she|it|we|they) (?=[a-z])")
INTRO = re.compile(r"^(If|When|Although|Though|Because|Since|While|After|Before|Once|Unless|Whenever|As soon as) ([^,.;:!?]{3,80}), (?=[a-zA-Z])")
COMMA_PAIRS = {"opener": 3_000, "joined": 3_000, "intro": 3_000}


def comma_pairs(held_back, avoid):
    """G8d: clean web sentences with one standard comma removed; the model learns to put it back. Own seed and shard."""
    rng = random.Random(25)
    texts = [t for t in web_sentences(held_back, 2_000_000) if t not in avoid]
    rng.shuffle(texts)
    want, pairs = dict(COMMA_PAIRS), []
    for text in texts:
        if all(v <= 0 for v in want.values()):
            break
        options = []
        if want["opener"] > 0 and (m := OPENER_COMMA.match(text)):
            options.append(("opener", m.end(1)))
        if want["joined"] > 0:
            options += [("joined", m.start()) for m in JOINED.finditer(text) if len(text[:m.start()].split()) >= 4]
        if want["intro"] > 0 and (m := INTRO.match(text)):
            options.append(("intro", m.end(2)))
        if not options:
            continue
        kind, at = rng.choice(options)
        assert text[at] == ","
        pairs.append({"input": text[:at] + text[at + 1:], "target": text, "kind": f"comma_{kind}", "source": "c4_200m"})
        want[kind] -= 1
    print("comma pairs:", {k: COMMA_PAIRS[k] - v for k, v in want.items()}, flush=True)
    return pairs


# The
# blind tests' weakest kinds, which the training data rarely has (apostrophes 1 per 859 human sentences, sound-alikes 1 per 492) or
# has only in easy forms (agreement next to its subject; run-ons of 25+ words). For the easy model, whose edits the tier filters by kind.
WEAK_COUNTS = {"agreement": 8_000, "runon_short": 8_000, "apostrophe": 6_000}
WEAK_SOUND_PER_SET, WEAK_DEV_PER_KIND, WEAK_TWIN_SHARE = 300, 250, 0.3
CONTRACTION = re.compile(r"\b([A-Za-z]+)'(t|s|re|ve|ll|d|m)\b")
POSSESSIVE = re.compile(r"\b([a-z]{3,})(s?)'(s?)(?= [a-z])")
QUANTIFIER = {"each", "every", "one", "none", "neither", "either", "everyone", "everybody", "nobody", "somebody", "someone"}


def number_flips():
    """Present- and past-tense verb forms and their other-number form: goes <-> go, is <-> are, was <-> were, has <-> have."""
    flips = {"is": "are", "are": "is", "was": "were", "were": "was", "has": "have", "have": "has", "does": "do", "do": "does"}
    for line in Path("data/gector/verb-form-vocab.txt").read_text(encoding="utf-8").split():
        pair, tags = line.split(":")
        a, b = pair.split("_")
        if tags in ("VB_VBZ", "VBZ_VB"):
            flips.setdefault(a, b)
    return flips


def agreement_error(doc, flips, rng):
    """One subject-verb agreement error, preferring hard ones: a verb far from its subject, "there is/are", "each of ..." subjects.
    Returns (character start, end, wrong form, hard) or None."""
    options = []
    for tok in doc:
        if tok.dep_ not in ("nsubj", "expl"):
            continue
        head = tok.head
        finite = head if head.tag_ in ("VBZ", "VBP", "VBD") else next((c for c in head.children if c.dep_ == "aux" and c.tag_ in ("VBZ", "VBP")), None)
        if finite is None or finite.i < tok.i or finite.text.lower() not in flips or (finite.tag_ == "VBD" and finite.lower_ not in ("was", "were")):
            continue
        if finite.lower_ in ("are", "were") and any(w.lower_ in ("i", "you") for w in [tok]):
            continue
        gap = finite.i - tok.i
        hard = gap >= 3 or tok.dep_ == "expl" or tok.lower_ in QUANTIFIER
        wrong = flips[finite.text.lower()]
        wrong = wrong[:1].upper() + wrong[1:] if finite.text[:1].isupper() else wrong
        options.append((finite.idx, finite.idx + len(finite.text), wrong, hard))
    hard = [o for o in options if o[3]]
    pool = hard if hard and rng.random() < 0.75 else options
    return rng.choice(pool) if pool else None


def weak_pairs(held_back, avoid):
    """(train pairs, held-back development pairs) for G24. Own seed and sentences; each kind's last WEAK_DEV_PER_KIND go to dev only."""
    import spacy
    rng = random.Random(31)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    vocab = set(Path(VOCAB).read_text(encoding="utf-8").split())
    head = json.loads(Path("data/soundalike/head/head.json").read_text(encoding="utf-8"))
    sets = [[" ".join(head["members"][i]) for i in s] for s in head["sets"]]
    sets = [[m for m in s if " " not in m and "'" not in m] for s in sets]
    sets = [s for s in sets if len(s) >= 2]
    flips = number_flips()
    set_of = {m: k for k, s in enumerate(sets) for m in s}  # a word in two sets keeps its last one
    any_member = re.compile(r"\b(" + "|".join(sorted(map(re.escape, set_of), key=len, reverse=True)) + r")\b", re.I)
    texts = [x for x in web_sentences(held_back, 3_000_000) if x not in avoid]
    rng.shuffle(texts)
    pairs, used = {k: [] for k in ("agreement", "runon_short", "apostrophe", "sound")}, set()
    want = {k: v + WEAK_DEV_PER_KIND for k, v in WEAK_COUNTS.items()}
    sound_want = [WEAK_SOUND_PER_SET + 5 for _ in sets]

    def add(kind, broken, text, sub):
        pairs[kind].append({"input": broken, "target": text, "kind": f"weak_{kind}_{sub}", "source": "c4_200m"})
        used.add(text)

    # Short run-ons: 2 consecutive clean Wikinews sentences of 8-24 words in all, fused or comma-spliced (long ones are in web3heb).
    for group in wikinews_runs(rng, 3 * want["runon_short"], lo=8, hi=24, sizes=(2,)):
        if len(pairs["runon_short"]) >= want["runon_short"]:
            break
        group = group[:2]
        target = " ".join(group)
        if key(target) in held_back or target in avoid:
            continue
        first, rest = group[1].split(" ", 1) if " " in group[1] else (group[1], "")
        low = first.lower() if first.lower() in vocab and first != "I" else first
        kind = rng.choices(("fused", "splice"), weights=(3, 2))[0]
        broken = group[0][:-1] + (", " if kind == "splice" else " ") + f"{low} {rest}".strip()
        if broken != target:
            add("runon_short", broken, target, kind)
    for text in texts:
        if all(len(pairs[k]) >= want[k] for k in want) and all(v <= 0 for v in sound_want):
            break
        if text in used:
            continue
        options = []
        if len(pairs["apostrophe"]) < want["apostrophe"]:
            options += [("apostrophe", "contraction", m) for m in CONTRACTION.finditer(text) if m[2] != "s" or m[1].lower() in ("it", "that", "what", "let", "he", "she", "there")]
            options += [("apostrophe", "possessive", m) for m in POSSESSIVE.finditer(text) if m[1].lower() not in ("it",)]
        words = re.findall(r"[A-Za-z]+", text)
        options += [("sound", set_of[m[0].lower()], m) for m in any_member.finditer(text) if sound_want[set_of[m[0].lower()]] > 0]
        if len(pairs["agreement"]) < want["agreement"] and len(words) >= 6:
            options.append(("agreement", "parse", None))
        if not options:
            continue
        kind, sub, m = rng.choice(options)
        if kind == "apostrophe":
            broken = text[:m.start()] + m[0].replace("'", "") + text[m.end():]
            add(kind, broken, text, sub)
        elif kind == "sound":
            s = sets[sub]
            word = m[0]
            wrong = rng.choice([w for w in s if w != word.lower()])
            wrong = wrong[:1].upper() + wrong[1:] if word[:1].isupper() else wrong
            add(kind, text[:m.start()] + wrong + text[m.end():], text, s[0])
            sound_want[sub] -= 1
        else:
            found = agreement_error(nlp(text), flips, rng)
            if found:
                a, b, wrong, hard = found
                add(kind, text[:a] + wrong + text[b:], text, "hard" if hard else "near")
    train, dev = [], []
    for kind, rows in pairs.items():
        if kind == "sound":  # dev: the last few of each set
            by_set = {}
            for r in rows:
                by_set.setdefault(r["kind"], []).append(r)
            for rs in by_set.values():
                dev += rs[-5:]
                train += rs[:-5]
        else:
            dev += rows[-WEAK_DEV_PER_KIND:]
            train += rows[:-WEAK_DEV_PER_KIND]
    twins = [{"input": r["target"], "target": r["target"], "kind": "weak_twin", "source": r["source"]} for r in train if rng.random() < WEAK_TWIN_SHARE]
    print("weak pairs (train): " + ", ".join(f"{k} {sum(r['kind'].startswith('weak_' + k) for r in train)}" for k in pairs)
          + f", unchanged twins {len(twins)}; dev {len(dev)}", flush=True)
    return train + twins, dev



# On the development sets G24's lost apostrophes were mostly possessives neither
# model proposes ("users browser", "firms business"), and its new false alarms were splits after an opening clause ("If you use X,
# the best way"), sound-alikes used rightly ("I brake hard", "personnel office") and agreement that was fine. Not more of the same.
G25_COUNTS = {"possessive": 6_000, "intro": 3_000, "sound_ok": 6_000, "agreement_ok": 3_000}
POSSESSIVE_ANY = re.compile(r"\b([A-Za-z][a-z]{2,})(s?)'(s?)(?= [a-z])")
INTRO_OK = re.compile(r"^(If|When|While|Although|Though|Because|Since|As|With|Whatever|Whether|Once|Unless|Until|After|Before|Wherever|"
                      r"Whenever|However much|No matter)\b[^,.;:!?]{3,80}, (it|the|we|you|they|this|that|I|he|she|there|a|an|our|my|your)\b")
HUMAN = [("clang8", RESTRAINT), ("wiked", WIKED_TRAIN), ("wi", WI.format("train")), ("stackexchange", "data/stack-edits.jsonl")]


def weak_only(src, tgt, nlp=None, flips=None):
    """True if every word-level edit from src to tgt is a weak kind the easy model is allowed (easy_merge.easy_kind, WEAK_KINDS on).
    With nlp and flips, stricter for mining: a verb edit must be a number pair (go/goes, was/were, not claimed/claims) on a word
    spaCy tags as a verb in src (not finger/fingers as nouns)."""
    import difflib

    from nitpicky_eval import easy_merge as em
    a, b = src.split(), tgt.split()
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
    if not ops or len(ops) > 3:
        return False
    em.WEAK_KINDS["on"] = True
    try:
        if not all(em.easy_kind(" ".join(a[i1:i2]), " ".join(b[j1:j2]), a[i1 - 1] if i1 else "") for _, i1, i2, j1, j2 in ops):
            return False
    finally:
        em.WEAK_KINDS["on"] = False
    if nlp is None:
        return True
    plain = lambda w: re.sub(r"[^a-z']", "", w.lower())
    spans, doc = [m.span() for m in re.finditer(r"\S+", src)], None
    for _, i1, i2, j1, j2 in ops:
        o, n = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        po, pn = plain(o), plain(n)
        if re.search(r"[.;!?] [A-Z]", n) and not re.search(r"[.;!?] [A-Z]", o) and re.sub(r"[^a-z ]", "", o.lower()).split() != re.sub(r"[^a-z ]", "", n.lower()).split():
            return False  # a split that also changes words ("innocence so it" -> "innocence. It")
        if any(w[:1] in "'’" for w in a[i1:i2] + b[j1:j2]):
            return False  # a quote mark, not an apostrophe ("'to" -> "to")
        if o.replace("’", "'") == n.replace("’", "'") or ("’" in o) != ("’" in n):
            return False  # straight and curly apostrophes swapped: the writer's style, not a fix
        if i2 - i1 != 1 or j2 - j1 != 1 or po.replace("'", "") == pn.replace("'", "") or any(po in s and pn in s for s in em.head_sets())                 or re.search(r"[.;!?] [A-Z]", " ".join(b[max(0, j1 - 1):j2 + 1])) or any(po in g and pn in g for g in em.SOUND):
            continue  # an apostrophe, a sound-alike swap or a run-on split
        if flips.get(po) != pn:
            return False
        doc = doc or nlp(src)
        span = doc.char_span(*spans[i1], alignment_mode="expand")
        if span is None or not any(tok.pos_ in ("VERB", "AUX") for tok in span):
            return False
    return True


def g25_demo():
    assert weak_only("I think its a glitch.", "I think it's a glitch.")
    assert weak_only("The list of changes are here.", "The list of changes is here.")
    assert not weak_only("He go to the shop.", "He went to a shop.")
    import spacy
    nlp, flips = spacy.load("en_core_web_sm", disable=["ner"]), number_flips()
    assert weak_only("He go to the shop.", "He goes to the shop.", nlp, flips)
    assert not weak_only("He claimed it.", "He claims it.", nlp, flips)
    assert not weak_only("I hurt my finger badly.", "I hurt my fingers badly.", nlp, flips)
    assert weak_only("I think its a glitch.", "I think it's a glitch.", nlp, flips)
    assert weak_only("It was late we left.", "It was late. We left.", nlp, flips)
    assert not weak_only("It was innocence so it ended.", "It was innocence. It ended.", nlp, flips)
    assert not weak_only("He said 'to go home.", "He said to go home.", nlp, flips)
    assert not weak_only("I won't go.", "I won’t go.", nlp, flips)
    assert INTRO_OK.match("If you use Linux, the best way is apt.") and not INTRO_OK.match("It was late, we left.")


def wikinews_sentences():
    """Every clean sentence of the Wikinews training-split articles (the filters of wikinews_runs)."""
    from .rewrite_set import ABBREVIATION, SENTENCE_BREAK, split_of
    from .sources import wikinews
    return [s for doc, paras in wikinews() if split_of(doc) == "train" for para in paras for s in SENTENCE_BREAK.split(para)
            if s.isascii() and s[:1].isupper() and s.endswith(".") and not ABBREVIATION.search(s) and '"' not in s and 8 <= len(s.split()) <= 40]


def shingles(text, n=8):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def gmeg_shingles():
    """8-word runs of GMEG-wiki dev and test, to keep WikEd-like pairs that overlap them out of training."""
    return {s for f in ("data/heldout/gmeg/gmeg-wiki-dev.raw.txt", "data/heldout/gmeg/gmeg-wiki-test.raw.txt")
            for line in Path(f).read_text(encoding="utf-8").splitlines() for s in shingles(line)}


def g25_pairs(held_back, avoid):
    """G25's training pairs: possessives with their unchanged twins, unchanged look-alikes (opening clauses before a comma, sound-alike
    set members used rightly, verbs far from a subject that agree), and every human pair in the cleared sources whose edits are all weak
    kinds. Clean sentences come from the same C4 shard as G24, minus every sentence G24 or the held-back dev set used."""
    import spacy
    g25_demo()
    rng = random.Random(41)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    head = json.loads(Path("data/soundalike/head/head.json").read_text(encoding="utf-8"))
    members = {" ".join(head["members"][i]) for s in head["sets"] for i in s}
    any_member = re.compile(r"\b(" + "|".join(sorted(map(re.escape, (m for m in members if " " not in m)), key=len, reverse=True)) + r")\b")
    flips = number_flips()
    # Sentences labelled correct should come from well-edited text, since web text has the very errors
    # they'd teach the model to leave. Wikinews training-split sentences first; clean C4 web sentences only fill what's left.
    wiki = [s for s in wikinews_sentences() if key(s) not in held_back and s not in avoid]
    web = [x for x in web_sentences(held_back, 3_000_000) if x not in avoid]
    rng.shuffle(wiki)
    rng.shuffle(web)
    texts = [(s, "wikinews") for s in wiki] + [(s, "c4_200m") for s in web]
    out = {k: [] for k in G25_COUNTS}

    def add(kind, broken, text):
        out[kind].append({"input": broken, "target": text, "kind": f"g25_{kind}", "source": source})

    for text, source in texts:
        if all(len(out[k]) >= v for k, v in G25_COUNTS.items()):
            break
        if len(out["possessive"]) < G25_COUNTS["possessive"]:
            found = [m for m in POSSESSIVE_ANY.finditer(text) if m[1].lower() not in ("it", "let") and not (m[1][0].isupper() and m[1].endswith("s"))]
            if found:
                m = rng.choice(found)
                add("possessive", text[:m.start()] + m[0].replace("'", "") + text[m.end():], text)
                continue
        if len(out["intro"]) < G25_COUNTS["intro"] and INTRO_OK.match(text):
            add("intro", text, text)
            continue
        if len(out["sound_ok"]) < G25_COUNTS["sound_ok"] and any_member.search(text) and rng.random() < 0.3:
            add("sound_ok", text, text)
            continue
        if len(out["agreement_ok"]) < G25_COUNTS["agreement_ok"] and rng.random() < (0.25 if source == "wikinews" else 0.05):
            found = agreement_error(nlp(text), flips, rng)
            if found and found[3]:
                add("agreement_ok", text, text)
    twins = [{"input": r["target"], "target": r["target"], "kind": "g25_possessive_twin", "source": r["source"]} for r in out["possessive"]]
    print("G25 sentence sources: " + ", ".join(f"{k} {sum(r['source'] == 'wikinews' for r in v)}/{len(v)} from Wikinews" for k, v in out.items()), flush=True)
    gmeg = gmeg_shingles()
    human = []
    for source, path in HUMAN:
        rows = [r for r in read(path) if r["input"] != r["target"] and key(r["input"]) not in held_back and key(r["target"]) not in held_back
                and (source != "stackexchange" or r.get("by_other") or r.get("says_fix"))]
        mined = [{**r, "kind": f"g25_human_{source}"} for r in rows if weak_only(r["input"], r["target"], nlp, flips)
                 and not (shingles(r["input"]) & gmeg or shingles(r["target"]) & gmeg)]  # GMEG-wiki was sampled from WikEd
        print(f"G25 human weak-kind fixes from {source}: {len(mined)} of {len(rows)}", flush=True)
        human += mined
    print("G25 pairs: " + ", ".join(f"{k} {len(v)}" for k, v in out.items()) + f", possessive twins {len(twins)}, human {len(human)}", flush=True)
    return [r for rows in out.values() for r in rows] + twins + human


def web3h_sets(held_back):
    """Rounds one to three as text pairs: W&I dev, replay, restraint and web1/web3/web6/web3h (also read by nitpicky_data.llm_data)."""
    clear = lambda rows: [r for r in rows if key(r["input"]) not in held_back and key(r["target"]) not in held_back]
    rng = random.Random(13)
    wi_train, wi_dev = clear(read(WI.format("train"))), clear(read(WI.format("dev")))
    pool = clear(read(RESTRAINT))
    lang8 = rng.sample([r for r in pool if r["kind"] == "learner"], 10_000)
    clean = [r for source in ("gutenberg", "tatoeba", "wikinews")
             for r in rng.sample([r for r in pool if r["kind"] == "no_change" and r["source"] == source], 4_000)]
    assert all(r["input"] == r["target"] for r in clean)
    replay = wi_train + lang8
    restraint = replay + clean
    # Round two: web text, the domain the first round lacked. CWEB's training part (4,655 pairs, three quarters
    # unchanged, from nitpicky_eval.cweb) once or three times, plus 4,000 clean C4 web sentences left unchanged.
    rng.shuffle(replay)
    rng.shuffle(restraint)  # in this order, so round one's files come out exactly as they were trained on
    cweb = clear(read(CWEB_TRAIN))
    c4 = rng.sample([r for r in clear(read(SCALE_A)) if r["kind"] == "no_change" and r["source"] == "c4_web"], 4_000)
    web = {f"web{n}": restraint + cweb * n + c4 for n in (1, 3, 6)}
    for rows in web.values():
        rng.shuffle(rows)
    # Missing compound hyphens were the largest kind of missed edit on cweb-tune. Clean sentences with a lowercase
    # hyphenated compound ("long-term") give pairs whose input has a space instead ("long term"). Own seed, so the files above don't change.
    other = random.Random(14)
    taken = {key(r["input"]) for r in c4}
    with_hyphen = [r for r in clear(read(SCALE_A)) if r["kind"] == "no_change" and key(r["input"]) not in taken and HYPHENATED.search(r["input"])]
    hyphens = []
    for r in other.sample(with_hyphen, min(HYPHEN_PAIRS, len(with_hyphen))):
        found = other.choice(list(HYPHENATED.finditer(r["input"])))
        broken = r["input"][:found.start()] + f"{found[1]} {found[2]}" + r["input"][found.end():]
        hyphens.append({**r, "kind": "hyphen", "input": broken})
    web["web3h"] = web["web3"] + hyphens
    other.shuffle(web["web3h"])
    print(f"hyphen pairs: {len(hyphens)} from {len(with_hyphen)} clean sentences with a compound", flush=True)
    return wi_dev, replay, restraint, web


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    held_back = test_sentences()
    clear = lambda rows: [r for r in rows if key(r["input"]) not in held_back and key(r["target"]) not in held_back]
    wi_dev, replay, restraint, web = web3h_sets(held_back)
    # Round four: native writers' corrections of formal text, for recall on error-dense writing (GMEG-wiki).
    wiked = clear(read(WIKED_TRAIN))
    web["web3hw"] = web["web3h"] + wiked
    random.Random(15).shuffle(web["web3hw"])
    print(f"WikEd pairs: {len(wiked)}", flush=True)
    nlp = annotator().nlp
    # G8: capitals and commas, the punctuation kinds the browser model misses that its labels can express.
    if only is None or "web3hp" in only:
        punct = punct_pairs(held_back, nlp)
        (OUT / "punct-pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in punct), encoding="utf-8")
        web["web3hp"] = web["web3h"] + punct
        random.Random(17).shuffle(web["web3hp"])
    # G8: typos and run-together words for the $SPELL and $SPLIT labels; the tagged file is relabelled by nitpicky_model.spell.
    if only is None or "web3hs" in only:
        avoid = {json.loads(line)["target"] for line in (OUT / "punct-pairs.jsonl").read_text(encoding="utf-8").splitlines()}
        spelled = spell_pairs(held_back, avoid)
        (OUT / "spell-pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in spelled), encoding="utf-8")
        web["web3hs"] = web["web3h"] + spelled
        random.Random(19).shuffle(web["web3hs"])
    # G8b: run-ons and sound-alikes (easy_pairs).
    if only is None or "web3he" in only:
        avoid = {json.loads(line)["target"] for f in ("punct-pairs.jsonl", "spell-pairs.jsonl")
                 for line in (OUT / f).read_text(encoding="utf-8").splitlines()}
        easy = easy_pairs(held_back, avoid)
        (OUT / "easy-pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in easy), encoding="utf-8")
        web["web3he"] = web["web3h"] + easy
        random.Random(21).shuffle(web["web3he"])
    # The same kinds at about four times the size: 12,000 run-ons, ~18,000 slips.
    if only is None or "web3heb" in only:
        avoid = {json.loads(line)["target"] for f in ("punct-pairs.jsonl", "spell-pairs.jsonl")
                 for line in (OUT / f).read_text(encoding="utf-8").splitlines()}
        big = easy_pairs(held_back, avoid, runons=12_000, per_kind=1_200, web_lines=3_000_000)
        (OUT / "easy-pairs-big.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + chr(10) for p in big), encoding="utf-8")
        web["web3heb"] = web["web3h"] + big
        random.Random(22).shuffle(web["web3heb"])
    # The weak kinds (weak_pairs) on top of web3heb, for the easy model; a held-back dev set per kind in eval_sets/weak_dev.jsonl.
    if only is not None and "web3hg" in only:
        avoid = {json.loads(line)["target"] for f in ("punct-pairs.jsonl", "spell-pairs.jsonl", "easy-pairs.jsonl", "easy-pairs-big.jsonl", "comma-pairs.jsonl")
                 if (OUT / f).exists() for line in (OUT / f).read_text(encoding="utf-8").splitlines()}
        weak, weak_dev = weak_pairs(held_back, avoid)
        (OUT / "weak-pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + chr(10) for p in weak), encoding="utf-8")
        Path("eval_sets/weak_dev.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + chr(10) for p in weak_dev), encoding="utf-8")
        big = [json.loads(line) for line in (OUT / "easy-pairs-big.jsonl").read_text(encoding="utf-8").splitlines()]
        web["web3hg"] = web["web3h"] + big + weak
        random.Random(32).shuffle(web["web3hg"])
    # G25: web3hg + g25_pairs; the same held-back dev set as G24 (eval_sets/weak_dev.jsonl), kept out of the new pairs.
    if only is not None and "web3hg25" in only:
        avoid = {json.loads(line)["target"] for f in ("punct-pairs.jsonl", "spell-pairs.jsonl", "easy-pairs.jsonl", "easy-pairs-big.jsonl", "comma-pairs.jsonl", "weak-pairs.jsonl")
                 if (OUT / f).exists() for line in (OUT / f).read_text(encoding="utf-8").splitlines()}
        avoid |= {json.loads(line)[k] for line in Path("eval_sets/weak_dev.jsonl").read_text(encoding="utf-8").splitlines() for k in ("input", "target")}
        g25 = g25_pairs(held_back, avoid)
        (OUT / "g25-pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + chr(10) for p in g25), encoding="utf-8")
        big = [json.loads(line) for line in (OUT / "easy-pairs-big.jsonl").read_text(encoding="utf-8").splitlines()]
        weak = [json.loads(line) for line in (OUT / "weak-pairs.jsonl").read_text(encoding="utf-8").splitlines()]
        web["web3hg25"] = web["web3h"] + big + weak + g25
        random.Random(42).shuffle(web["web3hg25"])
    # G8d: standard commas only (comma_pairs), on top of web3h.
    if only is None or "web3hc" in only:
        avoid = {json.loads(line)["target"] for f in ("punct-pairs.jsonl", "spell-pairs.jsonl", "easy-pairs.jsonl", "easy-pairs-big.jsonl")
                 for line in (OUT / f).read_text(encoding="utf-8").splitlines()}
        commas = comma_pairs(held_back, avoid)
        (OUT / "comma-pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + chr(10) for p in commas), encoding="utf-8")
        web["web3hc"] = web["web3h"] + commas
        random.Random(26).shuffle(web["web3hc"])
    # G8c: real copyedits from Stack Exchange (nitpicky_data.stackedits; strict subset: edited by someone other than the writer, or
    # labelled as a fix), on top of web3h plus G8b's small (web3he) or big (web3heb) easy pairs: "web3hex40" adds 40,000 of them,
    # "web3hexall" all of them.
    for name in [n for n in (only or ()) if re.fullmatch(r"web3he(b?)x(40|all)", n)]:
        easy_file = "easy-pairs-big.jsonl" if "hebx" in name else "easy-pairs.jsonl"
        easy = [json.loads(line) for line in (OUT / easy_file).read_text(encoding="utf-8").splitlines()]
        strict = [r for r in read("data/stack-edits.jsonl") if r["by_other"] or r["says_fix"]]
        if name.endswith("x40"):
            strict = random.Random(23).sample(strict, 40_000)
        web[name] = web["web3h"] + easy + clear(strict)
        random.Random(24).shuffle(web[name])
        print(f"{name}: {len(easy)} easy pairs + {len(strict)} Stack Exchange fixes", flush=True)
    for name, rows in {"replay": replay, "restraint": restraint, **web}.items():
        if only is None or name in only:
            tag(rows, f"{name}.train", nlp)
    if only is None or "web3hs" in only:
        from collections import Counter

        from nitpicky_model.spell import relabel
        path = OUT / "web3hs.train.tagged"
        lines = [relabel(line) for line in path.read_text(encoding="utf-8").splitlines()]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        found = Counter(label for line in lines for label in ("$SPELL", "$SPLIT") for _ in range(line.count("SEPR" + label)))
        print(f"web3hs.train relabelled: {dict(found)}", flush=True)
    if only is None:
        tag(wi_dev, "wi.dev", nlp)
    # The held-out W&I sentences, for picking a checkpoint by F0.5: scored on the test machine against annotator 0.
    (OUT / "wi.dev.jsonl").write_text("".join(json.dumps({"input": r["input"], "target": r["target"]}, ensure_ascii=False) + "\n"
                                              for r in wi_dev), encoding="utf-8")


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)  # e.g. "web3hp" to build only that file
