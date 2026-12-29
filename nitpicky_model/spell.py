"""Dictionary fixes for the tagger's "$SPELL" and "$SPLIT" labels (after Mesham et al. 2023).

The model decides from context that a word is misspelled or run together; this only supplies the fix. A word in SCOWL's US or British
large list is never changed, so real but rare words ("wail", "apace") and British spellings stay. A misspelling is fixed to the
dictionary word one edit away (a letter added, dropped, changed, or two swapped) that is most common in web text (C4_200M counts in
data/spell_counts.json). A run-together word is split into the two dictionary words whose rarer half is most common, or at a
letter-digit boundary ("than10").

The first version (a stand-alone check from counts alone) changed real words and was not adopted; edits() keeps that use
open for re-scoring with the dictionary.

uv run python -m nitpicky_model.spell          # self-check
uv run python -m nitpicky_model.spell build    # rebuild data/spell_counts.json
"""
import json
import re
from functools import lru_cache
from pathlib import Path

from nitpicky_model import rules

HERE = Path(__file__).resolve().parent
# On a GPU machine the files sit next to this one; in the repo they are under data/.
FILES = {"us": ["en_US-large.txt", "data/scowl/en_US-large.txt"], "gb": ["en_GB-large.txt", "data/scowl/en_GB-large.txt"],
         "counts": ["spell_counts.json", "data/spell_counts.json"],
         "misspellings": ["for_machines.txt", "data/wiki-misspellings/for_machines.txt"],
         "channel": ["spell_channel.json", "data/spell_channel.json"],
         "use": ["spell_use.json", "data/spell_use.json"],
         "mined": ["spell_mined.json", "data/spell_mined.json"]}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORD = re.compile(r"(?<![\w'-])[a-z]{4,20}(?![\w'-])")


def find(name):
    for option in FILES[name]:
        for base in (Path("."), HERE, HERE.parent):
            if (base / option).exists():
                return base / option
    raise FileNotFoundError(FILES[name][-1])


@lru_cache(maxsize=1)
def dictionary():
    words = set()
    for name in ("us", "gb"):
        words |= set(find(name).read_text(encoding="utf-8").split())
    return words, {w.lower() for w in words}


@lru_cache(maxsize=1)
def counts():
    return json.loads(find("counts").read_text(encoding="utf-8"))


def known(word):
    words, lower = dictionary()
    return word in words or word.lower() in lower


def one_edit(word):
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return ({a + b[1:] for a, b in splits if b} | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
            | {a + c + b[1:] for a, b in splits if b for c in LETTERS} | {a + c + b for a, b in splits for c in LETTERS}) - {word}


def same_case(source, word):
    if source.isupper() and len(source) > 1:
        return word.upper()
    return word[:1].upper() + word[1:] if source[:1].isupper() else word


def correct(word):
    """The likely spelling of a word missing from the dictionary, or None."""
    if not word.isalpha() or known(word):
        return None
    lower, c = dictionary()[1], counts()
    found = [w for w in one_edit(word.lower()) if w in lower]
    return same_case(word, max(found, key=lambda w: (c.get(w, 0), w))) if found else None


def split(word):
    """A run-together word as two words ("coffeetable" -> "coffee table", "than10" -> "than 10"), or None."""
    if known(word):
        return None
    digits = re.fullmatch(r"([A-Za-z]+)(\d+)|(\d+)([A-Za-z]+)", word)
    if digits:
        a, b = [g for g in digits.groups() if g]
        return f"{a} {b}" if known(a) or known(b) else None
    if not word.isalpha():
        return None
    c = counts()
    options = [(word[:i], word[i:]) for i in range(1, len(word)) if known(word[:i]) and known(word[i:])
               and (len(word[:i]) > 1 or word[0] in "aAI") and (len(word[i:]) > 1 or word[i:] in "aAI")]
    if not options:
        return None
    a, b = max(options, key=lambda ab: (min(c.get(ab[0].lower(), 0), c.get(ab[1].lower(), 0)), ab))
    return f"{a} {b}"


@lru_cache(maxsize=1)
def pairs():
    return json.loads(Path(PAIRS).read_text(encoding="utf-8"))


def sound_key(word):
    """A rough phonetic key, so a misspelling that sounds like a word ranks that word higher ("decifer" -> "decipher",
    "permition" -> "permission", "verticle" -> "vertical")."""
    w = word.lower().replace("'", "")
    for a, b in (("ph", "f"), ("ck", "k"), ("tion", "shn"), ("ssion", "shn"), ("sion", "shn"), ("cion", "shn"), ("th", "0"), ("wh", "w"),
                 ("qu", "kw"), ("x", "ks")):
        w = w.replace(a, b)
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k").replace("q", "k").replace("z", "s")
    w = re.sub(r"(.)\1+", r"\1", w)  # doubled letters count once
    return w[:1] + re.sub(r"[aeiouy]", "", w[1:])


LONG_WORD = 20  # letters; longer words get one-letter fixes only (spell.js and desktop/engine/src/spell.rs use the same)


def two_edits(word):
    lower = dictionary()[1]
    return {w2 for w1 in one_edit(word) for w2 in one_edit(w1) if w2 in lower} - {word}


def suggest(word, left="", right="", margin=2.0):
    """The one fix the spelling layer is sure of for a word missing from the dictionary, or None (see candidates)."""
    found = candidates(word, left, right, margin=margin)
    return found["words"][0] if found and found["sure"] else None


def candidates(word, left="", right="", k=3, margin=2.0, start=False, context=None):
    """The spelling layer: for a word missing from the dictionary, up to k ranked fixes and whether the
    first is sure (shown alone) or the list is a choice for the writer ("buld" -> build, bulb, bold). None if it isn't a misspelling
    or nothing is close.

    Candidates are dictionary words one or two edits away, or a split into two dictionary words ("otherhand" -> "other hand").
    Each is scored by how common it is and how often it sits next to the actual neighbouring words in web text (data/spell_pairs.json),
    with a penalty for a second edit; the first is sure when it beats the next by `margin` (natural-log units).
    start: the word opens a sentence (FLAGS["starts"] checks it even with a capital). context: options -> {option: score} from a
    model reading the sentence (FLAGS["context"]; see context_scores)."""
    import math
    # Capitalized words are names more often than misspellings ("Sachin", "Alessandro"), except at a sentence start (flag 6);
    # spaCy's pieces of "gonna", "wanna", "gotta" and contractions aren't misspellings either.
    title = (start and FLAGS["starts"] or not rules.ON["names"]) and word[:1].isupper() and word[1:].islower()  # rules "names": off = checked anywhere
    # SP "listed_caps": a listed misspelling is no name, even Capitalized ("Nowdays" opening a sentence); only the listed words
    title = title or "listed_caps" in SP and word[:1].isupper() and word[1:].islower() and word.lower() in misspellings()
    # SP "starts": a Capitalized word that opens a sentence is checked too, when its use says it is a slip (rare_use)
    opens = not title and "starts" in SP and start and len(word) > 3 and word[:1].isupper() and word[1:].islower()
    title = title or opens
    if irregular(word):
        return None
    if not word.isalpha() or known(word) or len(word) < 3 or not (word.islower() or title) or word.lower() in INFORMAL_PIECES:
        return None
    if FLAGS["skip"] and rules.ON["chat-words"] and (word.lower() in CHAT or word.lower() in CHAT_EXTRA or re.search(r"(.)\1\1$", word)):  # "yasss", "sooo": drawn out on purpose
        # (only at the end: "dresssing", "acccused" are slips)
        return None
    if mined(word):
        return {"words": [same_case(word, mined(word))], "sure": True}
    w, uni, pair = word.lower(), counts(), pairs()
    left, right = left.lower(), right.lower()
    lower = dictionary()[1]
    # One-letter edits, an added apostrophe ("dont" -> "don't", "todays" -> "today's"), and two-letter edits, always considered:
    # "decifer" is two edits from "decipher" but one from "decider", and only the sound tells them apart.
    apostrophe = [w[:i] + "'" + w[i:] for i in range(1, len(w)) if w[:i] + "'" + w[i:] in lower and uni.get(w[:i] + "'" + w[i:], 0) >= APOSTROPHE_MIN]
    if apostrophe:  # a real word with the apostrophe put back is almost always what was meant
        return {"words": [same_case(word, max(apostrophe, key=lambda c: uni.get(c, 0)))], "sure": True}
    # Two-letter changes only when they sound like the misspelling ("decifer" -> "decipher"); otherwise a common word two letters
    # away wins too often ("weigth" -> "with").
    # An unknown word common in web text is a word the dictionary lacks ("merch", "selfie"), unless it is a well-known misspelling
    # ("alot", "untill", "definately" are on Wikipedia's list).
    # Flag 13 reaches far more words, so from 4 letters ("doth" 36, "hath" 178; "cach" 14 is still checked).
    min_len = CHANNEL_COMMON_MIN_LEN if FLAGS["channel"] else COMMON_MIN_LEN
    common = uni.get(w, 0) >= COMMON_UNKNOWN and not ("real" in SP and slip(w))  # SP "real": seen often, but no more than slips explain
    if COMMON_RULE and len(w) >= min_len and common and w not in misspellings():
        return None
    if FLAGS["channel"]:
        found = channel_pick(word, w, left, right, k, context if FLAGS["context"] else None, opens)
        if "listed" in SP and not opens and not (found and found["sure"]) and w in listed():  # SP "listed": the list's one fix where the layer isn't sure
            return {"words": [same_case(word, listed()[w])], "sure": True}
        if "used" in SP and found and w not in misspellings() and w in uses()["used"] and not sp_same(word, found["words"][0]):
            return None  # SP "used": a word of its own, only never seen in the 2M counts ("submachine" is no "submarine")
        return found
    # Two-letter edits grow with the square of the length: skipped for long words, so a keysmash can't stall a check.
    found = {c: 2 for c in two_edits(w) if FLAGS["two_edits"] or sound_key(c) == sound_key(w)} if len(w) <= LONG_WORD else {}
    # Dropping the first letter is how names become words ("npm" -> "pm", "xcode" -> "code"), not how typos happen.
    found.update({c: 1 for c in one_edit(w) if c in lower and not (FIRST_LETTER_RULE and c == w[1:] and w[0] != w[1])})
    if FLAGS["apostrophe"]:  # flag 7: a slip plus the missing apostrophe ("dotn" -> "dont" -> "don't")
        found.update({c: 1 for v in one_edit(w) for c in (v[:i] + "'" + v[i:] for i in range(1, len(v)))
                      if c in lower and uni.get(c, 0) >= APOSTROPHE_MIN})
    # A split only when the two words are a common pair in web text ("other hand"), not any two dictionary words ("kit tie").
    if (s := split(w)) and " " in s and pair.get(s, 0) >= SPLIT_PAIR_MIN:
        found[s] = 1
    if not found:
        return None

    def score(c, pw=2):
        parts = c.split()
        first, last = parts[0], parts[-1]
        s = math.log(uni.get(first, 0) + 1) + pw * math.log(pair.get(f"{left} {first}", 0) + 1) + pw * math.log(pair.get(f"{last} {right}", 0) + 1)
        if len(parts) == 2:
            s = min(s, math.log(uni.get(last, 0) + 1) + pw * math.log(pair.get(f"{first} {last}", 0) + 1) + pw * math.log(pair.get(f"{last} {right}", 0) + 1))
        return s - 2.0 * (found[c] - 1) + (SOUND_BONUS if sound_key(c.replace(" ", "")) == sound_key(w) else 0)

    cased = lambda c: same_case(word, c) if " " not in c else same_case(word, c.split()[0]) + " " + c.split()[1]
    ranked = sorted(found, key=score, reverse=True)
    ranking = score
    if context is not None and FLAGS["context"]:
        # Flag 4: the main model's reading of the sentence instead of the web pair counts ("doesn't care" outweighs "cach" ->
        # catch); how common a word is, the edit count and the sound still decide among words outside its labels ("Literaly").
        model = context([cased(c) for c in ranked])
        ranking = lambda c: CONTEXT_WEIGHT * model[cased(c)] + score(c, CONTEXT_PAIRS)
        ranked.sort(key=ranking, reverse=True)
    # A real word our dictionary lacks ("graphene", "biomolecular", "https") is common in web text next to its candidates; a
    # misspelling is rare next to the word it should be ("sucessful" 5 times against "successful" 5,234).
    if uni.get(ranked[0].split()[0], 0) < (RELAXED_RATIO if FLAGS["ratio"] else RATIO_MIN) * max(uni.get(w, 0), 1):
        return None
    if FLAGS["margin"]:  # flag 3: the first candidate when it wins by a margin tuned on everyday dev, never a list
        need = CONTEXT_MARGIN if ranking is not score else MARGIN
        sure = len(ranked) == 1 or ranking(ranked[0]) - ranking(ranked[1]) >= need
    else:
        need = margin + (TWO_EDIT_EXTRA if found[ranked[0]] == 2 else 0)
        sure = (len(ranked) == 1 or ranking(ranked[0]) - ranking(ranked[1]) >= need) and not (
            found[ranked[0]] == 2 and uni.get(ranked[0].split()[0], 0) < TWO_EDIT_MIN_COUNT)  # a two-letter guess must be a common word
    # A list for the writer keeps words people actually use, so it isn't padded with oddities from the dictionary.
    shown = [c for c in ranked if uni.get(c.split()[0], 0) >= CHOICE_MIN_COUNT][:k] or ranked[:1]
    return {"words": [cased(c) for c in (ranked[:1] if sure else shown)], "sure": sure}


def fix(word, label):
    """The replacement for a word the model tagged "$SPELL" or "$SPLIT", or None to leave it."""
    return correct(word) if label == "$SPELL" else split(word) if label == "$SPLIT" else None


def relabel(line, delimiter="SEPL|||SEPR", joiner="SEPL__SEPR"):
    """One GECToR-tagged training line with $REPLACE_x turned into $SPELL where the dictionary gives x itself, and $REPLACE_a +
    $APPEND_b into $SPLIT where it gives "a b" (Mesham et al.'s preprocessing). Other tags are left as they are."""
    out = []
    for token in line.split(" "):
        word, _, labels = token.partition(delimiter)
        parts = labels.split(joiner)
        if len(parts) == 1 and parts[0].startswith("$REPLACE_") and correct(word) == parts[0][len("$REPLACE_"):]:
            labels = "$SPELL"
        elif (len(parts) == 2 and parts[0].startswith("$REPLACE_") and parts[1].startswith("$APPEND_")
              and split(word) == f"{parts[0][len('$REPLACE_'):]} {parts[1][len('$APPEND_'):]}"):
            labels = "$SPLIT"
        out.append(f"{word}{delimiter}{labels}")
    return " ".join(out)


def edits(text):
    """Stand-alone: span edits for lowercase words missing from the dictionary (no model involved)."""
    out = []
    for m in WORD.finditer(text):
        if m.start() > 0 and text[m.start() - 1] in "@#/\\":  # handles, tags, paths
            continue
        right = correct(m.group())
        if right:
            out.append({"start": m.start(), "end": m.end(), "replacement": right})
    return out


# Cheap spelling fixes, each behind its own flag so each is scored alone. Adopted by the
# pass rule: 1, 4, 8, 10 ("nonword"), 13 and 15 on ; the rest off, with their
# scores in our notes. Ported to the extension and the engine: spelling.json carries PORTED's flags (export_spelling), and the
# parity tests run with only these.
FLAGS = {
    "lower_guard": True,   # 1: a text with no capital letter gets none from any edit (easy_merge.merge)
    "two_edits": False,    # 2: two-letter candidates whether or not they sound alike
    "margin": False,       # 3: the first candidate when it wins by MARGIN (CONTEXT_MARGIN with flag 4), never a list
    "context": True,       # 4: candidates ranked by the main model reading the sentence, not by web pair counts
    "ratio": False,        # 5: the fix must be RELAXED_RATIO times commoner than the word, not RATIO_MIN
    "starts": False,       # 6: a capitalized word at a sentence start is checked
    "apostrophe": False,   # 7: apostrophe forms one edit past the bare word
    "skip": True,          # 8: inline code (easy_merge.spelling_edits), CHAT and drawn-out words are skipped
    "capitals": False,     # 9: lowercase i and sentence starts get capitals in text that has capitals (easy_merge.merge)
    "spell_first": True,   # 10: on a word missing from the dictionary, the layer's sure fix beats the models' edits (easy_merge.merge)
    "hyphen": False,       # 14: a hyphenated compound's unknown part is checked when the other parts are words (easy_merge)
    "quoted": True,        # 15: a word alone inside quotes is a mention ("nor does it catch \"cach\""), left (easy_merge)
    "channel": True,       # 13:candidates up to 2-3 edits, ranked by a learned error model, frequency and context (channel_pick)
    # PF1 "Precision fixes from real casual text"
    "final_stop": True,    # no edit adds a terminal mark to a sentence that ends without one (chat lines; easy_merge.merge)
    "affix": True,         # a fix never drops a productive prefix or suffix off a dictionary word ("unfollowed" -> "followed")
    "risky": True,         # a new first letter or 3+ changes must win by RISKY_GAP (risky(); spell.channel_pick)
    "foreign": True,       # a sentence in another language gets no spelling fix (foreign(); easy_merge.merge)
}
PORTED = {"lower_guard", "context", "skip", "spell_first", "channel", "quoted",  # what spell.js and spell.rs have
          "final_stop", "affix", "risky", "foreign"}  # PF1
MARGIN = 2.0              # flag 3 alone, web-count units
CONTEXT_MARGIN = 2.0      # flag 3 with flag 4
CONTEXT_WEIGHT = 1.0      # model log-probability against log web count (tuned on everyday dev: 1, 2, 3)
CONTEXT_PAIRS = 0         # weight left on the web pair counts under flag 4 (2 without it)
CONTEXT_FLOOR = 1e-3      # added to the model's probability, so an option outside its labels isn't ruled out
RELAXED_RATIO = 3
CHANNEL_MARGIN = 0.0      # flag 13 (tuned on everyday dev: 0, 0.5, 1, 2)
FREQ_WEIGHT = 0.25        # flag 13: log web count against log P(typo | word) (tuned: 0.25, 0.5, 1)
LONG_EDITS_AT = 8         # flag 13: from this many letters, candidates up to 3 edits away
LEXICON_MIN = 2           # flag 13: web count a candidate needs
SPELL_FIRST = "nonword"     # flag 10: "all" clashes, or "nonword": only where the model's replacement isn't a word
CHANNEL_COMMON_MIN_LEN = 4  # flag 13: the common-unknown-word rule from this length (COMMON_MIN_LEN without it)
KEEP_GATE = 1.01          # with flag 4: a word the main tagger keeps with this probability is left (1.01: off)
CHAT ={"thx", "idk", "tbh", "imo", "imho", "btw", "lmao", "lol", "omg", "pls", "plz", "brb", "afaik", "ngl", "smh", "fyi",
        "tho", "cuz", "nvm", "ikr", "ofc", "jk", "wtf", "rofl", "ttyl", "tysm", "lmk", "wyd", "hmu", "irl",
        # Chat words the channel layer changed ("srsly" -> "surely", "fam" -> "farm", "smth" -> "smith"); dev-neutral
        "srsly", "fam", "smth", "sth", "lmaoo", "tryna", "gotchu", "lowkey", "highkey", "bruh", "tmr", "tyvm", "omw", "istg", "wbu",
        "hbu", "ftw", "ppl", "bae", "yeet", "obvi", "sry", "ight", "ayy", "imma"}
CHAT_EXTRA = set()  # everyday_flags' knob for trying slang before it joins CHAT
MAIN_MODEL, VERBS = "data/job-gector/out/debertabase-g8-best", "data/gector/verb-form-vocab.txt"


@lru_cache(maxsize=1)
def context_model():
    from .tagger import Tagger
    tagger = Tagger(MAIN_MODEL, VERBS)
    tagger.cache = {}
    return tagger


def align(typo, word):
    """How a typist turned word into typo, as the edits of an optimal string alignment: ("sub", meant, typed), ("del", previous,
    dropped), ("ins", previous, added), ("trans", first, second); "previous" is "^" at the word's start."""
    n, m, w = len(word), len(typo), "^" + word
    d = [[i + j if not i * j else 0 for j in range(m + 1)] for i in range(n + 1)]
    swap = lambda i, j: i > 1 and j > 1 and word[i - 1] == typo[j - 2] and word[i - 2] == typo[j - 1] and word[i - 1] != word[i - 2]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (word[i - 1] != typo[j - 1]), d[i - 2][j - 2] + 1 if swap(i, j) else n + m)
    ops, i, j = [], n, m
    while i or j:
        if i and j and word[i - 1] == typo[j - 1] and d[i][j] == d[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif swap(i, j) and d[i][j] == d[i - 2][j - 2] + 1:
            ops.append(("trans", word[i - 2], word[i - 1]))
            i, j = i - 2, j - 2
        elif i and j and d[i][j] == d[i - 1][j - 1] + 1:
            ops.append(("sub", word[i - 1], typo[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", w[i - 1], word[i - 1]))
            i -= 1
        else:
            ops.append(("ins", w[i], typo[j - 1]))
            j -= 1
    return ops


def opportunity(op, a, b):
    """The text in the intended word that an edit needs: a letter for a change or an insertion after it, a pair for a drop or a swap."""
    return a + b if op in ("del", "trans") else a


@lru_cache(maxsize=1)
def channel():
    """Flag 13's error model (Kernighan, Church and Gale 1990), counted by nitpicky_eval.everyday_flags.build_channel from the
    typo datasets' training shares: {"edits": {"op|a|b": n}, "chars": {letter or pair of the intended words: n}}."""
    return json.loads(find("channel").read_text(encoding="utf-8"))


def channel_logp(typo, word):
    """log P(typo | word): each edit's rate among the times its letters came up in the intended words, smoothed. A word's apostrophe
    the typo lacks counts as one drop wherever it sat ("dotn" for "don't": a swap and a dropped apostrophe)."""
    import math
    edits, chars = channel()["edits"], channel()["chars"]
    if "'" in word and "'" not in typo:
        drops = sum(n for key, n in edits.items() if key.startswith("del|") and key.endswith("|'"))
        rate = math.log((drops + 0.5) / (chars.get("'", 0) + 15))
        return word.count("'") * rate + channel_logp(typo, word.replace("'", ""))
    return sum(math.log((edits.get(f"{op}|{a}|{b}", 0) + 0.5) / (chars.get(opportunity(op, a, b), 0) + 15)) for op, a, b in align(typo, word))


@lru_cache(maxsize=1)
def lexicon():
    """The words flag 13 may offer, dictionary words seen in web text, as {key: words}: the key without apostrophes, which typos drop
    ("dotn" is one swap from "dont"). Only words the dictionary has in lowercase: a name it has only capitalized ("Emma", "Pedro",
    "Jason") is never offered for a lowercase word ("imma", "pero", "jaxon")."""
    from collections import defaultdict
    uni, out = counts(), defaultdict(list)
    for w in dictionary()[0]:
        if w != w.lower():
            continue
        if uni.get(w, 0) >= LEXICON_MIN and w.isascii():
            out[w.replace("'", "")].append(w)
    return dict(out)


@lru_cache(maxsize=1)
def lexicon_keys():
    return list(lexicon())


START_USE, SLIP_USE, USED = -4, -3, 3  # tuned on the tune half of the Stack Exchange edits


@lru_cache(maxsize=1)
def uses():
    """What 200M web sentences say about words missing from the dictionary (scripts/spell_real.py table), by e: the log of how often the word is used
    against how often it would turn up as a slip of the dictionary word that explains it best.
    slips   seen often in the 2M counts too, but e < SLIP_USE: slips more than explain its use ("woud", "couse")
    used    e >= USED: a word of its own ("submachine", "upvotes")
    starts  e from START_USE to USED where use() alone would say less
    terms   not from the counts: words human editors leave alone (scripts/mine_mistakes.py terms)"""
    return {k: frozenset(v.split()) for k, v in json.loads(find("use").read_text(encoding="utf-8")).items()}


# words whose full stop is followed by a name ("Dr. Failey"); a letter or letters with stops ("J.", "U.S.") are one too
NO_STOP = set("al approx capt cf cmdr col dr e.g etc fig gen gov hon i.e jr lt maj messrs mr mrs ms mx ph.d pres prof rep rev sen sgt sr st vs".split())


def after_title(before):
    """True when `before` ends in a title, an abbreviation or an initial and its full stop: a Capitalized word there is a name, not a sentence start."""
    m = re.search(r"([\w.]*)\.[\"')\]]*\s+$", before)
    return bool(m) and (m[1].lower() in NO_STOP or bool(re.fullmatch(r"(?:[^\W\d_]\.)*[^\W\d_]", m[1])))


def slip(w):
    return w in uses()["slips"]


def rare_use(w, found):
    """True when slips of `found`, the dictionary words in reach, more than explain how often w is seen: e below START_USE. A word the table lacks counts as
    never seen, with the 2M counts standing in for the 200M ones."""
    import math
    near = [c for c in found if " " not in c]
    return bool(near) and not any(w in uses()[k] for k in ("used", "starts")) and (
        math.log(4) - max(math.log(100 * max(counts().get(c, 0), 1)) + channel_logp(w, c) for c in near) < START_USE)


def channel_pick(word, w, left, right, k, context, opens=False):
    """Flag 13: every lexicon word within 2 edits (3 from LONG_EDITS_AT letters) or a common two-word split, ranked by
    log P(typo | word) + FREQ_WEIGHT log count + CONTEXT_WEIGHT context (+ CONTEXT_PAIRS pair counts); sure when the first wins by
    CHANNEL_MARGIN."""
    import math

    from rapidfuzz import process
    from rapidfuzz.distance import OSA
    uni, pair = counts(), pairs()
    keys = lexicon()
    near_keys = process.extract(w, lexicon_keys(), scorer=OSA.distance, score_cutoff=2 if len(w) < LONG_EDITS_AT else 3, limit=None)
    found = {c for key, _, _ in near_keys for c in keys[key]} - {w}
    if FLAGS["affix"]:
        found = {c for c in found if keeps_affix(w, c)}
    if FIRST_LETTER_RULE:
        found -= {w[1:]} if w[0] != w[1:2] else set()
    if (s := split(w)) and " " in s and pair.get(s, 0) >= SPLIT_PAIR_MIN:
        found.add(s)
    if not found:
        return None
    if opens and not rare_use(w, found):
        return None
    cased = lambda c: same_case(word, c) if " " not in c else same_case(word, c.split()[0]) + " " + c.split()[1]
    model = context([cased(c) for c in found]) if context is not None else {}
    near = lambda c: math.log(pair.get(f"{left} {c.split()[0]}", 0) + 1) + math.log(pair.get(f"{c.split()[-1]} {right}", 0) + 1)
    rank = {c: channel_logp(w, c) + FREQ_WEIGHT * math.log(uni.get(c.split()[0], 0) + 1) + CONTEXT_WEIGHT * model.get(cased(c), 0.0)
            + CONTEXT_PAIRS * near(c) for c in found}
    def decide(ranked, rank):
        if uni.get(ranked[0].split()[0], 0) < (RELAXED_RATIO if FLAGS["ratio"] else RATIO_MIN) * max(uni.get(w, 0), 1):
            return None
        sure = len(ranked) == 1 or rank[ranked[0]] - rank[ranked[1]] >= CHANNEL_MARGIN
        if FLAGS["risky"] and risky(w, ranked[0]):  # PF1: a new first letter or 3+ changes must beat a runner-up clearly
            sure = len(ranked) > 1 and rank[ranked[0]] - rank[ranked[1]] >= RISKY_GAP
        shown = [c for c in ranked if uni.get(c.split()[0], 0) >= CHOICE_MIN_COUNT][:k] or ranked[:1]
        return {"words": [cased(c) for c in (ranked[:1] if sure else shown)], "sure": sure}

    ranked = sorted(found, key=lambda c: (-rank[c], c))
    where = getattr(context, "where", None)  # (sentence, start, end): easy_merge.spelling_edits sets it
    if "keep_rerank" not in BF or not where:
        return decide(ranked, rank)
    before = decide(ranked, rank)
    if "rerank_order" in BF and not (before and before["sure"]):  # BF1 retry: the reading picks WHICH word, never WHETHER
        return before
    # BF1 "keep_rerank": the RERANK_K best are put in the sentence and the main tagger reads each in place; its keep probability
    # (as a clamped logit) is added at RERANK_W ("motives denigy the": density 0.54, deny 0.999).
    rank = dict(rank)
    for c in ranked[:RERANK_K]:
        p = min(max(keep_prob(where[0][:where[1]] + cased(c) + where[0][where[2]:], where[1]), 1e-6), 1 - 1e-6)
        rank[c] += RERANK_W * max(-RERANK_CLAMP, min(RERANK_CLAMP, math.log(p / (1 - p))))
    ranked = sorted(ranked[:RERANK_K], key=lambda c: (-rank[c], c)) + ranked[RERANK_K:]
    return decide(keep_ending(w, ranked, rank) if "inflect" in SP else ranked, rank)


# G7a "inflect": what is left of two forms of one word once their common beginning is taken off
FORM_ENDINGS = frozenset(("", "s", "es", "d", "ed", "ing", "r", "er", "ly", "y", "ies", "ied", "e", "n", "'s", "al", "ion", "or"))
INFLECT_GAP = 12.0  # how far below the first the other form may rank (tune half: 4, 8, 12, 18)


def same_word(a, b):
    """Two forms of one word: the same first letters (3 or more), then an ending each."""
    import os
    n = len(os.path.commonprefix([a, b]))
    return a != b and n >= 3 and a[n:] in FORM_ENDINGS and b[n:] in FORM_ENDINGS


def keep_ending(w, ranked, rank):
    """G7a: when the first candidate loses the typo's last two letters and another form of the same word among the RERANK_K best keeps them, is no further from the typo
    and ranks within INFLECT_GAP, that form goes first."""
    from rapidfuzz.distance import OSA
    first, away = ranked[0], lambda c: OSA.distance(w.replace("'", ""), c.replace("'", ""))
    if " " in first or first[-2:] == w[-2:]:
        return ranked
    other = next((c for c in ranked[1:RERANK_K] if " " not in c and c[-2:] == w[-2:] and same_word(c, first) and away(c) <= away(first)
                  and rank[first] - rank[c] <= INFLECT_GAP), None)
    return [other] + [c for c in ranked if c != other] if other else ranked


# PF1 flag "affix": productive prefixes and suffixes. A word missing from the dictionary that is one of them on a lexicon word of 4+
# letters is a coinage ("unfollowed", "reroll", "dedicatedly"); a fix may change its letters but must keep the affix, so the meaning
# the writer built stays ("recommand" -> "recommend" keeps "re"; "unfollowed" -> "followed" drops "un" and reverses it).
PREFIXES = ("un", "re", "dis", "pre", "non", "mis", "over", "under", "out", "co", "anti", "de", "sub", "super", "inter")
SUFFIXES = ("ly", "ish", "ness")


def keeps_affix(old, new):
    """False when old is one unknown word made of a productive affix on a lexicon word and new (one word) drops that affix."""
    w, c = old.lower(), new.lower()
    if not w.isalpha() or not c.isalpha() or known(w):
        return True
    stem = lambda s: len(s) >= 4 and s in lexicon()
    return not (any(w.startswith(p) and stem(w[len(p):]) and not c.startswith(p) for p in PREFIXES)
                or any(w.endswith(x) and stem(w[:-len(x)]) and not c.endswith(x) for x in SUFFIXES))


# PF1 flag "foreign": a sentence in another language reads to the dictionary as a run of typos ("faltas" -> "faults").
FOREIGN_MIN, FOREIGN_SHARE = 3, 0.25


def foreign(text, minimum=None, share=None):
    """True when FOREIGN_MIN (or minimum) or more of the sentence's lowercase words (links, handles and tags left out) are missing from the
    dictionary and are FOREIGN_SHARE of its words or more; chat words and contractions without their apostrophe ("dont") don't count,
    words with letters outside ASCII do. No spelling fix touches such a sentence."""
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.sub(r"\S*[@#/:]\S*", " ", text))
    odd = lambda w: not w.isascii() or w.islower() and not known(w) and w not in CHAT and not any(
        known(w[:i] + "'" + w[i:]) for i in range(1, len(w)))
    n = sum(map(odd, words))
    return n >= (FOREIGN_MIN if minimum is None else minimum) and n >= (FOREIGN_SHARE if share is None else share) * len(words)


# PF1 flag "risky": a fix that changes the word's first letter or 3+ of its letters is a guess that often changes the meaning
# ("aprodites" -> "parodies", "xans" -> "cans", "websocket" -> "socket"); it is sure only when it beats the runner-up by RISKY_GAP
# (tuned on everyday dev), never alone.
RISKY_GAP = 3.0


def risky(w, c):
    from rapidfuzz.distance import OSA
    a, b = w.replace("'", ""), c.replace("'", "").replace(" ", "")
    return a[:1] != b[:1] or OSA.distance(a, b) >= 3


# Parts named in SP are on. SP = SP1 by default; SP0 (none) is what every result recorded before it used, and what the ported engines
# have (spell.js / spell.rs: their parity tests and everyday_t6.setup pin SP0).
#   keep      the layer leaves a word the main tagger keeps with probability >= SP_KEEP ("upvote", "battlepass", "seguim")
#   common    a word of 3+ letters seen SP_COMMON+ times in web text, not a listed misspelling, is left by any edit ("gow", "vid")
#   vowelless a lowercase word with no a/e/i/o/u is an abbreviation, left by any edit ("rlly", "pfp", "ttrpgs")
#   derived   an -edly / -ingly word on a dictionary word is the writer's coinage, left by any edit ("dedicatedly")
#   repeat    a word inside a @handle / #tag of the text, or written there with -s/-es/'s too, is a name or term ("teanna")
#   foreign_text  the whole message, not the sentence, is checked by foreign() with SP_FOREIGN_MIN unknown words (easy_merge.merge)
#   real a word of 4+ letters that was seen often is checked all the same when slips of dictionary words far more than explain its use in 200M
#             web sentences ("woud", "couse"; uses()): "common" and COMMON_UNKNOWN only look at how often it was seen
#   starts a Capitalized word that opens a sentence is checked when its use is far below what slips explain ("Accordng")
#   used a word used far more than slips explain is left alone, unless the fix only splits it ("submachine" is no "submarine")
#   listed a listed misspelling gets the list's one correction where the layer has no sure fix
#   terms     (G4) a word human editors meet and never correct ("ldap", "logit": uses()) is left alone by every part, the real-words check too
#   ending    (G5) own_ending(): the layer's fix beats the grammar model's word when only the fix keeps the typo's ending
#   closer    (G7d) own_ending() without the ending: one letter from the typed word is enough ("belife": "belief", not "believed")
#   irregular (G7f) a regular ending on an irregular word ("teached") is left to the grammar model and the table of rule "overreg" (irregular())
#   inflect   (G7a) of two forms of one word, the one with the typo's own ending is offered (keep_ending: "senarios": "scenarios", not "scenario")
#   mined     (G7e) a typo that editors of three or more posts corrected the same way (scripts/mined_typos.py) gets that correction, whatever
#             the rankings and the grammar model say ("personel": "personnel", "contex": "context")
#   listed_caps   (Nowdays) a Capitalized listed misspelling ("Nowdays", "Wich") is checked like its lowercase form (candidates), and
#                 a Capitalized copy of it elsewhere in the text is no name (easy_merge.spelling_edits' repeated-terms guard)
# All six; ADOPTED: the three parts that passed ablation
# (keep failed everyday dev, -0.47; derived and repeat left the casual-real share unchanged).
# listed_caps and USE_PARTS, below:
USE_PARTS = frozenset({"real", "starts", "used", "listed", "terms", "ending"})
SP1 = frozenset({"common", "vowelless", "foreign_text", "listed_caps"}) | USE_PARTS
SP0 = frozenset()
SP = set(SP1)
SP_KEEP, SP_COMMON, SP_FOREIGN_MIN = 0.95, 10, 2  # tuned on everyday dev + casual-real dev only

# Fixes named in BF are on (empty = every result before BF1). BF1 holds the adopted ones;
# everyday_t6.adopted() switches them on, everyday_t6.setup(arm) pins none.
#   agree_case    a capitalization-only edit ("were" -> "Were") is no vote that the word is wrong: the sound-alike head's member
#                 replaces it only above the head's own set threshold, not at 0.5 (easy_merge.agree; "were you able" -> "where")
#   keep_rerank   see channel_pick: the main tagger reads the RERANK_K best candidates in place ("denigy" -> "density" / "deny")
#   rerank_order  with keep_rerank: the in-place reading only reorders a sure fix; a word the layer left (no sure fix) stays left
BF = set()
BF1 = frozenset({"agree_case", "keep_rerank", "rerank_order"})  
SP_BROWSER = frozenset({"vowelless", "foreign_text", "listed_caps"}) | USE_PARTS  # BF1 fix 3 (adopted): SP1 minus "common" in the browser tier (no MLM); desktop SP1
# Sentence-start capitals: easy_merge.cap_starts, the last step on every tier's output (empty = every result before
# CAP1). Evidence of normal capitalization is read from the writer's text, never from a model's output.
#   i_start  the text's first word, a lowercase dictionary word (not CHAT), gets a capital when the text has a capital standalone "I"
#            (I, I'm, I've, I'll, I'd) and no lowercase standalone "i" ("but also I would like ..." -> "But also ...")
#   stops    a lowercase dictionary word after the writer's . ! ? (not after an abbreviation) gets one when the text has that "I"
#            or starts with a capital letter
# Proper-noun capitals (same step, same evidence: the text's first letter is a capital or it has a capital standalone
# "I", and it has no lowercase standalone "i"):
#   proper   a lowercase word of proper_words() ("italy", "chinese", "monday") gets its capital; not inside a link, handle, code,
#            quotes or a longer identifier, nor after north / south / east / west / new ("south africa")
#   seasons  a capitalized CAP_LOWER word ("Summer", "Golf") mid-sentence gets a small letter when the word before it is lowercase,
#            the next one is no capital or number ("Spring Street", "Fall 2025") and the line is not title case
CAP = set()
CAP1 = frozenset({"i_start"})  
CAP2 = frozenset()  # CAP2 (empty until adopted; consolidate.final applies CAP1 | CAP2)
# CAP2's closed list beyond the ISO country names (tzdata's iso3166.tab) and the stdlib's day and month names: nationalities,
# languages, continents, religions, holidays. proper_words() keeps a word only when SCOWL has it capitalized and not in lowercase
# (so "may", "march", "august", "china", "turkey", "polish", "dutch" never change), except CAP_KEEP, whose lowercase sense is rare.
CAP_EXTRA = """English French Spanish German Italian Chinese Japanese Korean Russian Arabic Portuguese Greek Turkish Swedish Hindi Thai
Vietnamese Swiss Norwegian Finnish Persian Hebrew Latin Filipino Indonesian Egyptian Iranian Iraqi Pakistani Bengali Urdu Ukrainian Czech
Hungarian Romanian Malay Tamil Punjabi Cantonese Taiwanese Nepali Austrian Belgian Irish Scottish British American Canadian Mexican
Brazilian Argentinian Argentine Colombian Peruvian Chilean Cuban Australian Indian African Asian European Nigerian Kenyan Ethiopian
Moroccan Algerian Tunisian Lebanese Syrian Israeli Saudi Bulgarian Serbian Croatian Slovak Slovenian Lithuanian Latvian Estonian
Icelandic Albanian Armenian Mongolian Tibetan Malaysian Singaporean Bangladeshi Kazakh Uzbek Swahili Arab Hispanic Scandinavian
Caribbean Europe Asia Africa America Oceania Britain England Scotland Korea Christian Christianity Muslim Islam Islamic Jewish Judaism
Hindu Hinduism Buddhist Buddhism Sikh Christmas Easter Halloween Ramadan""".split()
CAP_KEEP = {"English", "German", "Germans", "Christian"}  # lowercase in SCOWL too: billiards spin, an old "germane", "decent"
CAP_LOWER = {"spring", "summer", "autumn", "fall", "winter", "golf", "tennis", "football", "soccer", "basketball", "baseball",
             "volleyball", "hockey", "cricket", "rugby", "badminton"}


@lru_cache(maxsize=1)
def proper_words():
    """CAP2 "proper": {lowercase: written form} for the closed list (and its plurals), filtered by SCOWL as above."""
    import calendar
    from importlib.resources import files
    iso = [line.split("\t")[1].strip() for line in files("tzdata").joinpath("zoneinfo/iso3166.tab").read_text(encoding="utf-8").splitlines()
           if line and not line.startswith("#")]
    words = dictionary()[0]
    ok = lambda w: w in CAP_KEEP or w in words and w.lower() not in words
    names = [w for w in iso + list(calendar.day_name) + list(calendar.month_name) + CAP_EXTRA if w.isalpha() and w.isascii() and ok(w)]
    return {w.lower(): w for w in names + [w + "s" for w in names if ok(w + "s")]}
RERANK_K, RERANK_W, RERANK_CLAMP = 8, 3.0, 6.0  # K, W tuned on everyday dev + casual-real dev (K {5, 8} x W {0.5, 1, 2, 3, 5})


def sp_same(word, replacement):
    """SP1: the word's letters survive in the replacement (an apostrophe, a space or a capital: "thats" -> "That's", "infront" ->
    "in front"); the parts block respellings only. A negative's agreement fix ("dont" -> "doesn't") and a dropped plural s
    ("informations" -> "information") are fixes too (the meaning guard plan)."""
    w, new = word.lower().replace("'", ""), replacement.lower().replace("’", "'")
    return (w in re.sub(r"[^a-z]", "", new) or w.endswith("nt") and bool(re.search(r"n't\b", new))
            or w.endswith("s") and w[:-1] in NO_PLURAL and w[:-1] in re.findall(r"[a-z]+", new))


# sp_same: nouns that take no -s, so "informations" -> "information" is a fix (not "thats" -> "that" or "someones" -> "someone")
NO_PLURAL = set("information feedback advice equipment furniture homework luggage baggage knowledge software research evidence children women men people".split())


def term(word):
    """SP "terms": a technical word or name that human editors never correct (uses()["terms"])."""
    return "terms" in SP and word.lower() in uses().get("terms", ())


def irregular(word):
    """SP "irregular" (G7f): an irregular verb or noun with a regular ending ("teached", "thinked", "childs"). The layer and the real-words check leave it: the grammar model or
    the table of rule "overreg", which runs last, has the right form ("taught"), and the nearest word is another one ("reached", "thanked")."""
    from . import rules_new
    return "irregular" in SP and rules_new.RULES["overreg"] and word.lower() in rules_new.irregular_table() and not known(word)


@lru_cache(maxsize=1)
def _mined():
    return json.loads(find("mined").read_text(encoding="utf-8"))


def mined(word):
    """SP "mined": the correction editors agree on for this typo, or None."""
    return _mined().get(word.lower()) if "mined" in SP else None


def own_ending(word, model, fix):
    """SP "ending": the layer's `fix` is one letter from the typed word and keeps its last two letters, the grammar model's word is further away and doesn't
    ("frequecies": "frequencies", not "frequently"). SP "closer" (G7d): the endings don't matter."""
    w, m, f = word.lower(), model.lower(), fix.lower()
    if m != f and f == mined(w):
        return True
    if not all(x.isascii() and x.isalpha() for x in (w, m, f)) or f not in one_edit(w) or m == w or m in one_edit(w):
        return False
    return "ending" in SP and f[-2:] == w[-2:] != m[-2:] or "closer" in SP


def sp_leave(word, text=""):
    """SP1: True when a word missing from the dictionary is the writer's term, name or abbreviation, so no edit may change it.
    text: the whole message (for "repeat"); the sentence when that is all there is."""
    w = word.lower()
    if not SP or not w.isalpha() or not w.isascii() or known(w) or mined(w):
        return False
    if term(w):
        return True
    often = counts().get(w, 0) >= SP_COMMON and not ("real" in SP and len(w) > 3 and slip(w))
    if "common" in SP and len(w) >= 3 and often and w not in misspellings():
        return True
    if "vowelless" in SP and word.islower() and not re.search("[aeiou]", w):
        return True
    if "derived" in SP and re.search(r"(?:ed|ing)ly$", w) and known(w[:-2]):
        return True
    if "repeat" in SP and text:
        t = text.lower()
        return any(w in tag for tag in re.findall(r"[@#]\w+", t)) or bool(re.search(rf"(?<![a-z]){w}(?:s|es|'s|’s)(?![a-z])", t))
    return False


LABEL_CACHE = {}  # sentence -> label_probs(sentence); evals keep it on disk


def label_probs(sentence):
    """The main tagger's words for sentence and, per word, its 64 likeliest labels {label id: probability} (one pass; the
    extension's check already makes it)."""
    if sentence not in LABEL_CACHE:
        tagger, cfg = context_model(), context_model().config
        words = [list(w) for w in tagger.words(sentence)]
        enc = tagger.tok([["$START"] + [w[0] for w in words]], return_tensors="pt", max_length=cfg.max_length, truncation=True,
                         is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with tagger.torch.no_grad():
            labels, _ = tagger.logits(enc["input_ids"], enc["attention_mask"])
        top, ids, first = labels[0].softmax(-1).topk(64), enc.word_ids(0), {}
        for j, w in enumerate(ids):
            if w is not None and w > 0 and w - 1 not in first:
                first[w - 1] = {int(i): float(p) for p, i in zip(top.values[j], top.indices[j])}
        LABEL_CACHE[sentence] = (words, first)
    return LABEL_CACHE[sentence]


def keep_prob(sentence, start):
    """The main tagger's probability that the word at start needs no change (from label_probs' pass): the layer's gate (KEEP_GATE)."""
    words, first = label_probs(sentence)
    k = next((i for i, (_, a, b) in enumerate(words) if a <= start < b), None)
    return first.get(k, {}).get(context_model().config.label2id["$KEEP"], 0.0) if k is not None else 0.0


def context_scores(sentence, start, end, options):
    """Flag 4: per option, log of the main tagger's probability, at the misspelled word, of replacing it with the option's first
    token ("cach" in "doesn't cach mistakes": $REPLACE_catch 0.10, cash and coach near 0; "dotn": $REPLACE_do for "don't").
    An option outside the tagger's 5,000 labels gets CONTEXT_FLOOR alone."""
    import math
    tagger = context_model()
    words, first = label_probs(sentence)
    k = next((i for i, (_, a, b) in enumerate(words) if a <= start < b), None)
    if k not in first:
        return dict.fromkeys(options, 0.0)
    label = tagger.config.label2id

    def one(option):
        token = option.split()[0]  # its first token as the tagger's spaCy splits it: "don't" -> "do", "can't" -> "ca"
        token = token[:-3] if token.endswith("n't") else token.split("'")[0]
        i = label.get("$REPLACE_" + token, label.get("$REPLACE_" + token.lower()))
        return math.log(first[k].get(i, 0.0) + CONTEXT_FLOOR)
    return {o: one(o) for o in options}


PAIRS = "data/spell_pairs.json"
INFORMAL_PIECES = {"gon", "wan", "na", "ta", "ca", "wo", "ai", "lem", "gim", "dunno", "kinda", "sorta", "y'all"}
SPLIT_PAIR_MIN = 50       # "other hand" is far above this; "kit tie" and "dam care" are below
TWO_EDIT_EXTRA = 2.0      # a two-letter change needs a clearer win
TWO_EDIT_MIN_COUNT = 200
SOUND_BONUS = 2.0         # for a candidate that sounds like the misspelling
RATIO_MIN = 20            # the fix must be this many times commoner than the word ("accomodate": 902 against 37)
CHOICE_MIN_COUNT = 20      # a word offered in a list of choices must be one people use
APOSTROPHE_MIN = 500      # "that's", "today's", "don't"; not rare dictionary entries like "ak's"
COMMON_RULE, COMMON_MIN_LEN, FIRST_LETTER_RULE = True, 5, True  # switches for the measurements in G14 step 2
COMMON_UNKNOWN = 30       # web count from which an unknown word is taken as real (blind test: merch -> march)


@lru_cache(maxsize=1)
def misspellings():
    """Wikipedia's list of common misspellings (data/wiki-misspellings/for_machines.txt, CC BY-SA), the misspelled sides."""
    try:
        text = find("misspellings").read_text(encoding="utf-8")
    except FileNotFoundError:
        return frozenset()
    return frozenset(line.split("->")[0].strip().lower() for line in text.splitlines() if "->" in line)


LISTED_NOT = {"inbetween", "alse"}  # the list says "between" and "else"; writers mean "in between" and "also"


@lru_cache(maxsize=1)
def listed():
    """The misspellings on Wikipedia's list that have one correction, a word we know: {misspelling: correction}."""
    rows = (line.split("->") for line in find("misspellings").read_text(encoding="utf-8").splitlines() if "->" in line)
    return {a.strip().lower(): b.strip() for a, b in rows if "," not in b and b.strip().isalpha() and known(b.strip()) and a.strip().lower() not in LISTED_NOT}


def build_pairs(lines=2_000_000, keep=3):
    """data/spell_pairs.json: lowercase word-pair counts ("next to" context) from the same 2M C4_200M sentences, pairs seen 3+ times."""
    import io
    import zipfile
    from collections import Counter
    seen = Counter()
    with zipfile.ZipFile("data/c4_200m/data.zip") as z, z.open("C4_200M.tsv-00002-of-00010") as raw:
        for n, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
            if n >= lines:
                break
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 2:
                words = re.findall(r"[a-z]+(?:'[a-z]+)?", parts[1].lower())
                seen.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    kept = {p: k for p, k in seen.items() if k >= keep}
    Path(PAIRS).write_text(json.dumps(kept), encoding="utf-8")
    print(f"{len(seen)} pairs counted, kept {len(kept)} seen {keep}+ times -> {PAIRS}")


def build(lines=2_000_000):
    """data/spell_counts.json: word counts from the corrected side of 2M C4_200M sentences (shard 2)."""
    import io
    import zipfile
    from collections import Counter
    seen = Counter()
    with zipfile.ZipFile("data/c4_200m/data.zip") as z, z.open("C4_200M.tsv-00002-of-00010") as raw:
        for n, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
            if n >= lines:
                break
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 2:
                seen.update(w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", parts[1]))
    Path("data/spell_counts.json").write_text(json.dumps({w: k for w, k in seen.items() if k >= 2}), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["build"]:
        build()
        raise SystemExit
    if sys.argv[1:] == ["pairs"]:
        build_pairs()
        raise SystemExit
    for w, want in [("annouce", "announce"), ("wail", None), ("colour", None), ("Teh", "The"), ("apace", None)]:
        assert correct(w) == want, (w, correct(w))
    for w, want in [("coffeetable", "coffee table"), ("than10", "than 10"), ("table", None)]:
        assert split(w) == want, (w, split(w))
    for old, new, want in [("unfollowed", "followed", False), ("reroll", "enroll", False), ("dedicatedly", "dedicated", False),
                           ("recommand", "recommend", True), ("resluts", "results", True), ("finially", "finally", True),
                           ("untill", "until", True), ("stay", "say", True), ("unfollowed", "un followed", True)]:
        assert keeps_affix(old, new) == want, (old, new)
    SP.update({"ending"})
    for w, model, fix, want in [("frequecies", "frequently", "frequencies", True), ("celcius", "calcium", "celsius", True), ("recieve", "received", "receive", True),
                                ("choosed", "chose", "choose", False), ("thier", "there", "their", False), ("crached", "cached", "crashed", False),
                                ("dont", "doesn't", "don't", False), ("parrent", "parents", "parent", True)]:
        assert own_ending(w, model, fix) is want, w
    SP.update({"closer"})
    for w, model, fix, want in [("belife", "believed", "belief", True), ("workd", "workers", "world", True), ("thier", "there", "their", True), ("swould", "would", "should", False),
                                ("dont", "doesn't", "don't", False)]:
        assert own_ending(w, model, fix) is want, (w, "closer")
    for w, ranked, want in [("senarios", ["scenario", "scenarios"], "scenarios"), ("miror", ["mirrors", "mirror"], "mirror"), 
                            ("drawed", ["drew", "drowned"], "drew"), ("wonderfull", ["wonderful", "wonderfully"], "wonderful")]:
        assert keep_ending(w, ranked, {ranked[0]: 0.0, ranked[1]: -8.0})[0] == want, w
    assert keep_ending("senarios", ["scenario", "scenarios"], {"scenario": 0.0, "scenarios": -13.0})[0] == "scenario"
    assert risky("aprodites", "parodies") and risky("websocket", "socket") and not risky("dotn", "don't") and not risky("acurate", "accurate")
    assert foreign("Flamengo fez 21 faltas jogando contra o Boavista, quase o dobro do adversario.")
    assert not foreign("I dont drink but thats a funny little remark, redditor")
    SP.clear()
    assert not sp_leave("gow")  # SP1 parts are off unless named
    SP.update(SP1)
    assert sp_leave("gow") and sp_leave("rlly") and not sp_leave("becuase") and not sp_leave("acurate")
    SP.update({"derived", "repeat"})  # measured parts, not adopted
    assert sp_leave("dedicatedly") and sp_leave("teanna", "@TeannaTrump did a collab with teanna") and sp_leave("trubish", "trubishes become trubish")
    assert sp_same("thats", "That's") and sp_same("infront", "in front") and not sp_same("gow", "grow")
    assert foreign("Da domani a #Padova va in scena #Flormart", SP_FOREIGN_MIN) and not foreign("I dont apreciate your argument", 2)
    SP.clear()
    sure = lambda w, **k: (candidates(w, **k) or {}).get("words", [None])[0]
    three = lambda: [sure("submachine"), sp_leave("somthing"), sure("Accordng", start=True)]
    SP.update(SP1 - USE_PARTS)
    assert three() == ["submarine", True, None], three()
    SP.update(USE_PARTS)
    assert three() == [None, False, "According"], three()
    SP.update({"irregular"})
    assert irregular("teached") and irregular("Thinked") and not irregular("costed") and not irregular("walkd")
    assert candidates("teached") is None and candidates("swimmed") is None and sure("recieve") == "receive"
    assert not mined("personel") and sp_leave("contex") == (counts().get("contex", 0) >= SP_COMMON)
    SP.update({"mined"})
    assert sure("personel") == "personnel" and sure("Contex", start=True) == "Context" and not sp_leave("contex") and sure("goin") != "going"
    assert own_ending("personel", "personal", "personnel") and not own_ending("personel", "personnel", "personnel")
    assert sure("storebought") == "store bought" and sure("Anthropic", start=True) is None and sure("Accordng") is None
    SP.clear()
    SP.update(SP1)  # back to the default
    line = "$STARTSEPL|||SEPR$KEEP I SEPL|||SEPR$KEEP annouceSEPL|||SEPR$REPLACE_announce aSEPL|||SEPR$KEEP coffeetableSEPL|||SEPR$REPLACE_coffeeSEPL__SEPR$APPEND_table"
    assert relabel(line.replace("I SEPL", "ISEPL")).split(" ")[2:] == ["annouceSEPL|||SEPR$SPELL", "aSEPL|||SEPR$KEEP", "coffeetableSEPL|||SEPR$SPLIT"], relabel(line)
    print("ok")
