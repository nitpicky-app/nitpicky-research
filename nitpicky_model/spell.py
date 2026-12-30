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


# shared/words.json, lists of words:
#   english          everyday words no neighbouring language writes the same way: they say a message is English (foreign)
#   other_languages  everyday words of other languages that are no English word: two of them, a quarter of the words, and the text is not English
#   slang            everyday online words the dictionary doesn't have: nobody who types "smol" or "rlly" means "symbol" or "ally" (added to CHAT)
#   filtered         words the web text the counts come from was cleaned of: each is taken as seen FILTERED_COUNT times, so a slip of one is not turned into another word
#   listed_off       entries of the misspelling list that are words of their own, names, or slips of something else ("eles": "else")
#   after_letter     words one letter stands before in a term ("pvalue", "bschool"): that letter is no slip (first_letter)
#   short_words      the one- and two-letter words a run-together word may hold ("alot"), and not "rd" or "es"
#   names            names everybody writes: days, months, places, languages, holidays and the big apps. The dictionary's other names are never offered as a fix
#   names_follow     a capitalized word after these is one of `names` or like them, rarely a person
LISTS = {k: tuple(v.split()) for k, v in json.loads((HERE.parent / "shared" / "words.json").read_text(encoding="utf-8")).items()} if (HERE.parent / "shared" / "words.json").exists() else {}
FILTERED_COUNT = 400
IN_LIST = {k: frozenset(v) for k, v in LISTS.items()}
NAME_OF = {n.lower().replace("'", ""): n for n in LISTS.get("names", ())}  # the names by their key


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
    found = json.loads(find("counts").read_text(encoding="utf-8"))
    found.update({w: max(found.get(w, 0), FILTERED_COUNT) for w in LISTS.get("filtered", ())})
    return {**found, **{n: found.get(n.lower(), 0) for n in NAME_OF.values()}}


def known(word):
    words, lower = dictionary()
    return word in words or word.lower() in lower


def two_capitals(word, opens):
    """"HEllo", "THe": shift held too long on an everyday word. The word as it was meant, or None ("PCs" and "PhDs" are right)."""
    w = word.lower()
    if not re.fullmatch(r"[A-Z]{2}[a-z]+", word) or re.fullmatch(r"..s", word) or w not in dictionary()[0] or counts().get(w, 0) < 200:
        return None
    return word[0] + w[1:] if opens else w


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
    c, half = counts(), lambda s: known(s) and (len(s) > 2 or s.lower() in IN_LIST["short_words"])
    options = [(word[:i], word[i:]) for i in range(1, len(word)) if half(word[:i]) and half(word[i:])]
    if not options:
        return None
    a, b = max(options, key=lambda ab: (min(c.get(ab[0].lower(), 0), c.get(ab[1].lower(), 0)), ab))
    return f"{a} {b}"


SMALL_FIRST = "the his her their our your this that these those with from was were has have been and for are into very would could should will can not".split()
SMALL_LAST = "of and the for with from that was were has have are will is to in on at".split()


def with_small_word(w):
    """A small word and a common one run together ("lecturerof", "hisdistrict"), where the two are seen side by side and no word is a letter away: the words, or None."""
    if len(w) < 7 or counts().get(w, 0) > 1:
        return None
    both = [(w[len(p):], f"{p} {w[len(p):]}") for p in SMALL_FIRST if w.startswith(p)] + [(w[:-len(p)], f"{w[:-len(p)]} {p}") for p in SMALL_LAST if w.endswith(p)]
    two = next((s for rest, s in both if len(rest) > 3 and counts().get(rest, 0) >= 100 and known(rest) and pairs().get(s, 0) >= PAIR_MIN), None)
    return None if two is None or any(x != w for x in lexicon_near(w, 1)) else two


def run_together(w):
    """Two common words nobody writes as one ("diningroom", "theirown"): the words, where they often stand side by side and no usual word is a letter
    away ("importand" is "important"); or None. The models read past such a word, or keep half of it ("fastfood": "fast")."""
    if small := with_small_word(w):
        return small
    if len(w) < 7 or counts().get(w, 0) > 3 or not (s := split(w)) or " " not in s or min(map(len, s.split(" "))) < 3 or pairs().get(s, 0) < SPLIT_PAIR_MIN:
        return None
    return None if any(counts().get(x, 0) >= 20 for x in one_edit(w) & dictionary()[1]) else s


@lru_cache(maxsize=1)
def pairs():
    if Path(PAIRS).exists():
        return json.loads(Path(PAIRS).read_text(encoding="utf-8"))
    return json.loads(Path(ONNX_FOLDER, "spelling.json").read_text(encoding="utf-8"))["pairs"]  # the apps' copy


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
    capital = word[:1].isupper() and word[1:].islower()
    if capital and (name := near_name(word, left)):
        return {"words": [name], "sure": True}
    if not word.isalpha() or known(word) or len(word) < 3 or not (word.islower() or title) or word.lower() in INFORMAL_PIECES:
        return None
    if FLAGS["skip"] and rules.ON["chat-words"] and (word.lower() in CHAT or word.lower() in CHAT_EXTRA or re.search(r"(.)\1\1$", word) and not first_letter(word)):  # "yasss", "sooo": drawn out on purpose
        # (only at the end: "dresssing", "acccused" are slips)
        return None
    for end, right_end in (("ys", "ies"), ("yed", "ied")):  # "partys", "bodys", "marryed": a y after a consonant
        stem = word.removesuffix(end)
        if stem != word and len(stem) > 1 and stem[-1] not in "aeiou" and {(stem + right_end).lower(), (stem + "y").lower()} <= dictionary()[1]:
            return {"words": [stem + right_end], "sure": True}
    if mined(word):
        return {"words": [same_case(word, mined(word))], "sure": True}
    if word.islower() and (two := run_together(word)):
        return {"words": [two], "sure": True}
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
    if "listed" in SP and not opens and listed_fix(w):  # SP "listed": the list's one fix
        return {"words": [same_case(word, listed_fix(w))], "sure": True}
    if w in IN_LIST["other_languages"] or doer(w):
        return None  # "muy" is no "may"
    if word.islower() and (x := first_letter(w)):
        return {"words": [x], "sure": True}
    if FLAGS["channel"]:
        found = channel_pick(word, w, left, right, k, context if FLAGS["context"] else None, opens)
        if "used" in SP and found and not (not capital and is_name(found["words"][0])) and w not in misspellings() and w in uses()["used"] and not sp_same(word, found["words"][0]):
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
    "capitals": True,      # 9: lowercase i and sentence starts get capitals in text that has capitals (easy_merge.merge)
    "spell_first": True,   # 10: on a word missing from the dictionary, the layer's sure fix beats the models' edits (easy_merge.merge)
    "hyphen": True,        # 14: a hyphenated compound's unknown part is checked when the other parts are words (easy_merge)
    "quoted": True,        # 15: a word alone inside quotes is a mention ("nor does it catch \"cach\""), left (easy_merge)
    "channel": True,       # 13:candidates up to 2-3 edits, ranked by a learned error model, frequency and context (channel_pick)
    # PF1 "Precision fixes from real casual text"
    "final_stop": True,    # no edit adds a terminal mark to a sentence that ends without one (chat lines; easy_merge.merge)
    "affix": True,         # a fix never drops a productive prefix or suffix off a dictionary word ("unfollowed" -> "followed")
    "risky": True,         # a new first letter or 3+ changes must win by RISKY_GAP (risky(); spell.channel_pick)
    "foreign": True,       # a sentence in another language gets no spelling fix (foreign(); easy_merge.merge)
}
PORTED = {"lower_guard", "context", "skip", "spell_first", "channel", "quoted", "hyphen",  # what spell.js and spell.rs have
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
CHAT |= IN_LIST.get("slang", frozenset())
CHAT_EXTRA = set()  # everyday_flags' knob for trying slang before it joins CHAT
MAIN_MODEL, VERBS = "data/job-gector/out/debertabase-g8-best", "data/gector/verb-form-vocab.txt"
ONNX_FOLDER = "data/onnx/browser2-heads"  # the same model exported: used when the checkpoint is not on this machine


@lru_cache(maxsize=1)
def context_model():
    from .tagger import Tagger
    tagger = Tagger(MAIN_MODEL, VERBS) if Path(MAIN_MODEL).exists() else Tagger(ONNX_FOLDER, VERBS, onnx=Path(ONNX_FOLDER, "model.onnx"))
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
    word = word.lower()  # a name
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


# How much better the letters alone (typed) must explain one word than another: for swapped letters to need no reading, for a candidate to be left out of the
# reading, and for the layer's word to beat the model's.
SLIP_LEAD, LETTERS_GAP, OWN_LEAD = 4.0, 5.0, 3.0
# channel_pick: a rare word counts when the slip is this rare and long, and its letters lead every other word's by this much
CLEAR_COUNT, CLEAR_LEN, CLEAR_TYPED, RARE_LEAD, RIVAL_TYPED = 2, 6, -8.0, 2.5, -9.0
FAR, MADE_COUNT = -7.0, 20  # letters this far apart are a weak reason for a fix; a word is a part of another from this count
# A capitalised word that opens a sentence is a slip and no name from this length, for a word this common, this near and this far ahead of the rest
NAME_MIN, NAME_FAR, NAME_LEN, NAME_COUNT, NAME_TYPED, NAME_LEAD, PLAIN_LEN = 5, 7, 8, 20, -5.0, 4.0, 7
# The picker's weights beside the channel's, fitted on real slips and their corrections; PLAIN_KEEP: the reading the first plain word needs when a bolder one leads
RANK_COUNT, RANK_CONTEXT, RANK_KEEP = 0.53, 0.67, 1.1
DOUBLED, SAME_CONSONANTS, SAME_LETTERS, SAME_END, NEW_FIRST, POSSESSIVE = 2.8, 1.8, 1.5, 1.3, -3.0, -8.0
SURE, PLAIN_KEEP = -1.39, 0.8


def osa(a, b):
    from rapidfuzz.distance import OSA
    return OSA.distance(a, b)


def slipped(w, x):
    """Two neighbouring letters of `w` typed the other way round give `x`, apostrophes aside ("donw": "down", "cnat": "can't")."""
    x = x.replace("'", "")
    return w != x and len(w) == len(x) and swapped(w, x) and osa(w, x) == 1


def one_stem(a, b):
    """The same first five letters: which form of the word it is, only the sentence tells ("romantical": "romantic", "romantically")."""
    return len(a) >= 5 and a[:5] == b[:5]


@lru_cache(maxsize=100_000)
def typed(typo, word):
    """How well `word` explains the letters `typo`, whatever the sentence says."""
    import math
    return channel_logp(typo, word) + FREQ_WEIGHT * math.log(counts().get(word.split(" ")[0], 0) + 1)


def letters(w, x):
    """What the letters say beyond the channel's edits: a letter doubled or left single, a vowel swapped, letters in another order and a kept ending are the
    usual slips; a new first letter and a possessive are not."""
    if " " in x or "'" in x and not x.endswith("'s"):
        return 0.0  # "my hed hurts": no "he'd"
    y = x.replace("'", "").lower()
    single, consonants = lambda s: re.sub(r"(.)\1+", r"\1", s), lambda s: re.sub("[aeiouy]", "", s)
    a, b, swap = single(w), single(y), slipped(w, y)
    return ((a == b) * DOUBLED + (swap or consonants(a) == consonants(b)) * SAME_CONSONANTS + swapped(w, y) * SAME_LETTERS + (swap or w[-2:] == y[-2:]) * SAME_END
            + (w[:1] != y[:1]) * NEW_FIRST + x.endswith("'s") * POSSESSIVE)


def made_of(w, x):
    """`w` is a known word with an ending or a beginning, or two of them ("payings", "untasty", "modlist"), and `x` has nothing of it."""
    part = lambda s, n: len(s) >= n and counts().get(s, 0) >= MADE_COUNT and known(s)
    return (any(w.endswith(e) and part(w[:-len(e)], 5) and not x.startswith(w[:-len(e) - 1]) for e in ("s", "es", "ed", "al", "er"))
            or any(w.startswith(p) and part(w[len(p):], 4) and not x.endswith(w[len(p) + 1:]) for p in ("un", "non", "re", "over", "under"))
            or any(part(w[:i], 3) and part(w[i:], 4) for i in range(3, len(w) - 3)))


def first_letter(w):
    """The common word `w` is with its first letter missing or one typed before it ("articularly", "sbegan"), or with a third s at its end ("addresss"); None when
    another word is as near or a writer may mean `w`."""
    if counts().get(w, 0) > 2 or not w.islower() or len(w) < 5 or w in uses()["used"] or w in uses().get("terms", ()):
        return None
    if w.endswith("sss"):
        return w[:-1] if len(w) > 5 and known(w[:-1]) and counts().get(w[:-1], 0) >= 20 else None
    near = [c for c in one_edit(w) if "'" not in c and counts().get(c, 0) >= 50 and known(c)]
    x = near[0] if len(near) == 1 else ""
    if x[1:] == w:
        return x if counts()[x] >= (200 if len(w) > 5 else 1000) else None
    return x if x and x == w[1:] and len(w) > 5 and w[0] not in "aei" and counts()[x] >= 200 and x not in IN_LIST["after_letter"] else None


def doer(w):
    """Somebody who does it, made of a word ("commenters", "promenaders"), and no slip of "-or" or of a doubled letter ("visiter", "controler")."""
    m = re.fullmatch("([a-z]{4,}[a-xz])ers?", w)
    return bool(m) and any(counts().get(b, 0) >= MADE_COUNT and known(b) for b in (m[1], m[1] + "e")) and not known(m[1] + "or") and not known(m[1] + m[1][-1] + "er")


def no_name(w, found):
    """A long word no writer uses, letters away from one word and far from every other: a slip even with a capital ("Luckilly I could")."""
    plain = [x for x in found if " " not in x and "'" not in x]
    if counts().get(w, 0) > 0 or len(w) < NAME_LEN or not plain:
        return False
    top = min(plain, key=lambda x: (-typed(w, x), x))
    return (counts().get(top, 0) >= NAME_COUNT and not risky(w, top) and typed(w, top) >= NAME_TYPED
            and all(x == top or one_stem(x, top) or typed(w, top) - typed(w, x) >= NAME_LEAD for x in found))


def is_name(word):
    return word in IN_LIST["names"]


def near_name(word, left):
    """The everyday name a capitalized word nobody else writes is a slip of ("Wednsday", "Phillipines"), or None."""
    w, place = word.lower(), left.lower() in IN_LIST["names_follow"]  # "in Itlay": no person
    if not FLAGS["channel"] or len(w) < (NAME_MIN - 1 if place else NAME_MIN) or not w.isascii() or known(w) or counts().get(w, 0) > CLEAR_COUNT:
        return None

    def slip_of(key):  # "Californias" and "Bostoned" are made of the name, "Lindon", "Caminada" and "Virginio" are other people's
        if key[0] != w[0] or w.startswith(key):
            return False
        away = osa(w, key)
        if away == 1:
            return letters(w, key) >= SAME_CONSONANTS if len(w) > len(key) else place or len(w) >= NAME_FAR and w[:-1] != key[:-1] or len(w) != len(key) or slipped(w, key)
        return away == 2 and len(w) > NAME_FAR and letters(w, key) >= SAME_CONSONANTS
    near = [name for key, name in NAME_OF.items() if "'" not in name and slip_of(key)]
    return max(near, key=lambda n: typed(w, n)) if near else None


def name_next(text):
    """The next word of `text` is one of the names or a slip of one ("to thrusday")."""
    w = next(iter(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text)), "").lower()
    return len(w) >= NAME_MIN and w.isascii() and any(
        n == w or n[0] == w[0] and not known(w) and osa(w, n) <= 2 and letters(w, n) >= SAME_CONSONANTS for n in NAME_OF)


def plain_slip(w, x):
    """A long word that is a common one but for a letter doubled or left single ("Personaly", "Ussually"), or, longer still, for a vowel or two letters
    the other way round ("Definetely", "Unfortuantely"): no name is that near."""
    single = lambda s: re.sub(r"(.)\1+", r"\1", s)
    unseen = counts().get(w, 0) <= max(CLEAR_COUNT, counts().get(x, 0) / 200)  # "Watters" and "Wallington" are people
    return (len(w) >= PLAIN_LEN and counts().get(x, 0) >= NAME_COUNT and single(w) == single(x) and (unseen or len(w) < len(x))
            or len(w) >= PLAIN_LEN + 2 and unseen and counts().get(x, 0) >= 5 * NAME_COUNT and w[-3:] == x[-3:] and letters(w, x) >= SAME_CONSONANTS)


def rare_use(w, found):
    """True when slips of `found`, the dictionary words in reach, more than explain how often w is seen: e below START_USE. A word the table lacks counts as
    never seen, with the 2M counts standing in for the 200M ones."""
    import math
    near = [c for c in found if " " not in c]
    if w not in uses()["used"] and any(plain_slip(w, c) for c in near):
        return True
    return bool(near) and not any(w in uses()[k] for k in ("used", "starts")) and (
        math.log(4) - max(math.log(100 * max(counts().get(c, 0), 1)) + channel_logp(w, c) for c in near) < START_USE or no_name(w, found))


def channel_pick(word, w, left, right, k, context, opens=False):
    """Flag 13: every lexicon word within 2 edits (3 from LONG_EDITS_AT letters) or a common two-word split, ranked by
    log P(typo | word) + FREQ_WEIGHT log count + CONTEXT_WEIGHT context (+ CONTEXT_PAIRS pair counts); sure when the first wins by
    CHANNEL_MARGIN."""
    import math

    from rapidfuzz import process
    from rapidfuzz.distance import OSA
    uni, pair = counts(), pairs()
    keys = lexicon()
    cut = 2 if len(w) < LONG_EDITS_AT else 3
    near_keys = process.extract(w, lexicon_keys(), scorer=OSA.distance, score_cutoff=cut, limit=None)
    found = {c for key, _, _ in near_keys for c in keys[key]} - {w}
    named = [] if opens else [name for key, name in NAME_OF.items() if osa(w, key) <= cut]
    found = found - {n.lower() for n in named} | set(named)
    if FIRST_LETTER_RULE:
        found -= {w[1:]} if w[0] != w[1:2] else set()
    if FLAGS["affix"]:
        found = {c for c in found if keeps_affix(w, c)}
    if w.endswith("s"):  # "watchs" is "watches", not "watch's"
        found -= {c for c in found if c.endswith("'s") and any(p in found and uni.get(p, 0) > uni.get(c, 0)
                                                               for p in (c[:-2] + "s", c[:-2] + "es", (c[:-3] if c.endswith("y's") else "-") + "ies"))}
    if (s := split(w)) and " " in s and pair.get(s, 0) >= SPLIT_PAIR_MIN:
        found.add(s)
    # "doubtedly" isn't "undoubtedly", and a far word is no fix for one made of a word ("payings", "untasty", "modlist") or for a short one
    found = {x for x in found if not (x.endswith(w) and x[:-len(w)] in ("un", "in", "dis", "non", "mis"))
             and not (typed(w, x) < FAR and (len(w) <= CLEAR_LEN or " " not in x and made_of(w, x)))}
    if not found:
        return None
    if opens and not rare_use(w, found):
        return None
    cased = lambda c: same_case(word, c) if " " not in c else same_case(word, c.split()[0]) + " " + c.split()[1]
    model = context([cased(c) for c in found]) if context is not None else {}
    near = lambda c: math.log(pair.get(f"{left} {c.split()[0]}", 0) + 1) + math.log(pair.get(f"{c.split()[-1]} {right}", 0) + 1)
    rank = {c: channel_logp(w, c) + letters(w, c) + RANK_COUNT * math.log(min(uni.get(p, 0) for p in c.split()) + 1) + RANK_CONTEXT * model.get(cased(c), 0.0)
            + CONTEXT_PAIRS * near(c) for c in found}
    ranked = sorted(found, key=lambda c: (-rank[c], c))

    def common(x):
        """A word is common enough to be meant if it is seen RATIO_MIN times as often as the slip ("barkd" is "barked", however rare that is) ..."""
        return uni.get(x.split()[0], 0) >= (RELAXED_RATIO if FLAGS["ratio"] else RATIO_MIN) * max(uni.get(w, 0), 1) or w.endswith("d") and x == w[:-1] + "ed"

    def clear(x):
        """... or if the slip is no word anybody writes and nothing else is near its letters ("hurreidly": "hurriedly")."""
        return (uni.get(w, 0) <= CLEAR_COUNT and len(w) >= CLEAR_LEN and " " not in x and not x.endswith(w) and typed(w, x) >= CLEAR_TYPED and not risky(w, x)
                and all(y == x or typed(w, x) - typed(w, y) >= (0 if one_stem(x, y) else RARE_LEAD) for y in found))

    nearest = lambda rare: min((x for x in ranked if common(x) != rare), key=lambda x: (-typed(w, x), x), default=None)
    rare, usual = nearest(True), nearest(False)
    if rare is not None:
        if clear(rare):
            ranked = [rare] + [c for c in ranked if c != rare]
        elif len(w) >= CLEAR_LEN and uni.get(w, 0) <= CLEAR_COUNT and usual and typed(w, usual) >= RIVAL_TYPED and typed(w, rare) - typed(w, usual) < RARE_LEAD:
            ranked = [c for c in ranked if common(c)]  # "ghotic" is "gothic", whatever "photic" is

    def decide(ranked, rank):
        if not common(ranked[0]) and not clear(ranked[0]):
            return None
        sure = len(ranked) == 1 or rank[ranked[0]] - rank[ranked[1]] >= CHANNEL_MARGIN
        if FLAGS["risky"] and risky(w, ranked[0]):  # PF1: a new first letter or 3+ changes must beat a runner-up clearly
            sure = len(ranked) > 1 and rank[ranked[0]] - rank[ranked[1]] >= RISKY_GAP
        shown = [c for c in ranked if uni.get(c.split()[0], 0) >= CHOICE_MIN_COUNT][:k] or ranked[:1]
        return {"words": [cased(c) for c in (ranked[:1] if sure else shown)], "sure": sure}

    where = getattr(context, "where", None)  # (sentence, start, end, last): easy_merge.spelling_edits sets it
    if "keep_rerank" not in BF or not where:
        return decide(ranked, rank)
    before, must_read = decide(ranked, rank), False
    # "tripple": "cripple" is too bold a fix to be sure of, but it doesn't stand in the way of "triple"
    if before and not before["sure"] and len(w) >= CLEAR_LEN and where[3] and w not in listed():
        plain = [c for c in ranked if not risky(w, c) and common(c) and not c.endswith(w)]
        if any(typed(w, c) >= CLEAR_TYPED and all(typed(w, x) - typed(w, c) < LETTERS_GAP for x in ranked) for c in plain):
            ranked, must_read = plain, True
            before = decide(ranked, rank)
    if "rerank_order" in BF and not (before and before["sure"]):  # BF1 retry: the reading picks WHICH word, never WHETHER
        return before
    # two letters typed the other way round, and nothing else near: no reading beats that ("a wrong trun": turn)
    slip_word = next((c for c in ranked if slipped(w, c)), None)
    if slip_word and all(c == slip_word or same_word(c, slip_word) or typed(w, slip_word) - typed(w, c) >= SLIP_LEAD for c in ranked):
        return decide([slip_word] + [c for c in ranked if c != slip_word], rank)
    # the reading picks among words that explain the letters about as well: "brokn" is no "brown", however well that reads
    best = min(ranked, key=lambda c: (-typed(w, c), c))
    ranked = [c for c in ranked if typed(w, best) - typed(w, c) < LETTERS_GAP or one_stem(c, best)]
    # BF1 "keep_rerank": the RERANK_K best are put in the sentence and the main tagger reads each in place; its keep probability
    # (as a clamped logit) is added at RANK_KEEP ("motives denigy the": density 0.54, deny 0.999).
    rank, keeps = dict(rank), {}

    def logit(p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return max(-RERANK_CLAMP, min(RERANK_CLAMP, math.log(p / (1 - p))))
    for c in ranked[:RERANK_K]:
        keeps[c] = keep_prob(where[0][:where[1]] + cased(c) + where[0][where[2]:], where[1], capital=True)
        rank[c] += RANK_KEEP * logit(keeps[c])
    ranked = sorted(ranked[:RERANK_K], key=lambda c: (-rank[c], c)) + ranked[RERANK_K:]
    ranked = keep_ending(w, ranked, rank) if "inflect" in SP else ranked
    x = ranked[0]
    if must_read and keeps.get(x, 0) < PLAIN_KEEP:
        return None
    # how often such a pick is what the writer meant, fitted on real slips: under SURE the word is left alone
    score = (0.99 + 0.16 * typed(w, x) - 0.46 * math.log(uni.get(w, 0) + 1) + 0.44 * (logit(keeps[x]) if x in keeps else 0) + 0.27 * model.get(cased(x), 0.0)
             - 0.57 * (x[0].lower() != w[0]))
    after = decide(ranked, rank)
    if after and after["sure"] and not (w in listed() or score >= SURE or " " in x or len(w) >= CLEAR_LEN and letters(w, x) >= SAME_CONSONANTS):
        after = None
    # a sure word is no less sure for its rivals being gone ("cetchup")
    return before if after and before and before["sure"] and (not after["sure"] or after["words"][0] == before["words"][0]) else after


# The second reading (look_alikes): a word is compared with words this common, this many times commoner than itself, at most this many;
# one replaces it when the tagger is unsure of the word (keep logit below REREAD_LOW) and surer of the other, by REREAD_GAP and by REREAD_SURE.
REREAD_COMMON, REREAD_RATIO, REREAD_K, REREAD_LOW, REREAD_GAP, REREAD_SURE = 200, 5, 6, 3.5, 4.0, 5.9
PAIR_MIN = 3  # a word is seen beside the next one from this count
REREAD_KNOWN = {"on": False}  # dictionary words in mid-sentence too: on for Light, which has no masked-LM check for them


def swapped(a, b):
    """The same letters in another order ("ma", "am")."""
    return sorted(a) == sorted(b)


def lexicon_near(w, cut):
    """The lexicon's words within `cut` edits of w."""
    from rapidfuzz import process
    from rapidfuzz.distance import OSA
    return [x for key, _, _ in process.extract(w, lexicon_keys(), scorer=OSA.distance, score_cutoff=cut, limit=None) for x in lexicon()[key]]


def look_alikes(word, opens, right=""):
    """The far commoner words one letter away from `word` that the tagger should compare it with in place ("how are you dong": "doing"),
    at most REREAD_K. Only words the layer above leaves alone: dictionary words, short ones and the ones it takes for the writer's."""
    from rapidfuzz import process
    from rapidfuzz.distance import OSA
    w, uni = word.lower(), counts()
    capital = word != w
    left = capital or known(word) or len(w) < 4 or sp_leave(word) or uni.get(w, 0) >= COMMON_UNKNOWN
    if (not re.fullmatch("[a-z]{2,9}", w) or capital and not (opens and word[1:].islower()) or not left
            or not capital and not REREAD_KNOWN["on"] and known(word)
            or w.endswith("in") and known(w + "g")  # "doin", "goin": the writer's
            or w in INFORMAL_PIECES or w in CHAT or term(w)):
        return []
    own, sure = max(uni.get(w, 0), 1), known(w)
    if w == "its" or not sure and any(w[:i] + "'" + w[i:] in dictionary()[1] for i in range(1, len(w))):
        return []  # "im", "dont", "its": the apostrophe rules' words
    # "add me", "tow truck": a word seen with the next one more than the other word is, for how common each is, is the one meant
    pair = lambda x: pairs().get(f"{x} {right}", 0)
    goes = lambda x: sure and pair(w) >= PAIR_MIN and pair(w) / own >= pair(x) / uni[x]
    near = [x for x in set(lexicon_near(w, 1)) if x != w and len(x) > 1 and re.fullmatch("[a-z]+", x) and uni.get(x, 0) >= max(REREAD_COMMON, REREAD_RATIO * own)
            and not (sure and (same_word(w, x) or one_verb(w, x) or x[0] != w[0] and not swapped(w, x))) and not goes(x)]
    return [same_case(word, x) for x in sorted(near, key=lambda x: (-uni.get(x, 0), x))[:REREAD_K]]


def reread_pick(word, options, p):
    """The look-alike that fits where `word` doesn't, or None: p holds the tagger's keep probability of the word itself, then of each option."""
    import math

    def logit(x):
        x = min(max(x, 1e-6), 1 - 1e-6)
        return math.log(x / (1 - x))
    own = logit(p[0])
    rank = lambda i: logit(p[i + 1]) + 0.5 * math.log(counts()[options[i].lower()]) + channel_logp(word.lower(), options[i].lower())
    best = max(range(len(options)), key=rank)
    return options[best] if own < REREAD_LOW and logit(p[best + 1]) >= REREAD_SURE and logit(p[best + 1]) - own >= REREAD_GAP else None


# G7a "inflect": what is left of two forms of one word once their common beginning is taken off
FORM_ENDINGS = frozenset(("", "s", "es", "d", "ed", "ing", "r", "er", "ly", "y", "ies", "ied", "e", "n", "'s", "al", "ion", "or"))
INFLECT_GAP = 12.0  # how far below the first the other form may rank (tune half: 4, 8, 12, 18)


def one_verb(a, b):
    """Two forms of one irregular verb: "knew" and "know"."""
    from . import rules_new
    return any(a in v and b in v for v in rules_new.irregular_verbs())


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


def near_common(w):
    """One letter from a common English word ("tonigt")."""
    return any(counts().get(x, 0) >= REREAD_COMMON for x in lexicon_near(w, 1))


def foreign(text, minimum=None, share=None):
    """True when FOREIGN_MIN (or minimum) or more of the sentence's lowercase words (links, handles and tags left out) are missing from the
    dictionary and are FOREIGN_SHARE of its words or more; chat words and contractions without their apostrophe ("dont") don't count,
    words with letters outside ASCII do. No spelling fix touches such a sentence."""
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.sub(r"\S*[@#/:]\S*", " ", text))
    # a well-known typo is English: two of them ("i dont konw waht to do") don't make a message foreign
    typo = lambda w: w in misspellings() or w in listed() or slip(w)
    odd = lambda w: not w.isascii() or w.islower() and not known(w) and w not in CHAT and not any(
        known(w[:i] + "'" + w[i:]) for i in range(1, len(w))) and not typo(w)
    enough = lambda n: n >= (FOREIGN_MIN if minimum is None else minimum) and n >= (FOREIGN_SHARE if share is None else share) * len(words)
    others, english = (sum(w.lower() in IN_LIST[k] for w in words) for k in ("other_languages", "english"))
    if others >= 2 and others >= (FOREIGN_SHARE if share is None else share) * len(words):
        return True
    unknown = [w for w in words if odd(w)]
    if enough(len(unknown)) and not others and english > len(unknown):
        return False  # "can we rescedule to thrusday?"
    if enough(len(unknown)) and english:
        # mostly English: a word one letter from a common one is a typo too ("we shoud order pizza tonigt")
        unknown = [w for w in unknown if len(w) < 4 or not w.isascii() or not near_common(w)]
    return enough(len(unknown))


# PF1 flag "risky": a fix that changes the word's first letter or 3+ of its letters is a guess that often changes the meaning
# ("aprodites" -> "parodies", "xans" -> "cans", "websocket" -> "socket"); it is sure only when it beats the runner-up by RISKY_GAP
# (tuned on everyday dev), never alone.
RISKY_GAP = 3.0
SWAP_LEN = 5  # "ehlpful" is "helpful": from this length the first two letters typed the other way round are no new first letter


def risky(w, c):
    from rapidfuzz.distance import OSA
    a, b = w.replace("'", ""), c.replace("'", "").replace(" ", "").lower()
    return a[:1] != b[:1] and not (len(a) >= SWAP_LEN and slipped(a, b)) or OSA.distance(a, b) >= 3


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


KEYS_BY = {"a": "qwsz", "e": "wrsd", "i": "jk", "o": "klp", "u": "hjy"}  # the consonants beside each vowel on the keyboard


def vowel_slip(w, x):
    """`w` is `x` with one vowel typed as the key beside it ("wprk": "work"): no abbreviation, if nobody writes `w`."""
    off = [(a, b) for a, b in zip(w, x) if a != b]
    return len(w) == len(x) >= 4 and len(off) == 1 and off[0][0] in KEYS_BY.get(off[0][1], "") and not counts().get(w) and not term(w)


def sp_same(word, replacement):
    """SP1: the word's letters survive in the replacement (an apostrophe, a space or a capital: "thats" -> "That's", "infront" ->
    "in front"); the parts block respellings only. A negative's agreement fix ("dont" -> "doesn't") and a dropped plural s
    ("informations" -> "information") are fixes too (the meaning guard plan)."""
    w, new = word.lower().replace("'", ""), replacement.lower().replace("’", "'")
    return (w in re.sub(r"[^a-z]", "", new) or vowel_slip(w, new) or w.endswith("nt") and bool(re.search(r"n't\b", new))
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
    if " " in f and f.replace(" ", "") == w and re.sub("[^a-z]", "", m) != w:
        return True  # "fastfood" is "fast food", not "fast"
    if m.rstrip(".,!?").endswith("ing") and not f.endswith("ing") and "in" not in w[-3:] and one_stem(m, f):
        return False  # "without apprecciate": the sentence wants "appreciating"
    if m != f and (f == mined(w) or f == listed_fix(w) and not same_word(m, f) and not one_stem(m, f)):
        return True
    m = m.rstrip(".,!?")
    # the letters say "down" for "donw", whatever the model's "on" makes of the sentence
    if (all(re.fullmatch("[a-z']+", x) for x in (w, m, f)) and m != f and not known(w) and not same_word(m, f) and not one_stem(m, f)
            and typed(w, f) - typed(w, m) >= OWN_LEAD):
        return True
    if not all(x.isascii() and x.isalpha() for x in (w, m, f)) or f not in one_edit(w) or m == w or m in one_edit(w):
        return False
    if f.startswith(m) and len(f) - len(m) > 2:
        return True  # "therrefore" is "therefore", not "there"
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


def opens_sentence(before):
    return bool(not re.search(r"\w", before) or re.search(r"[.!?][\"')\]]*\s+$", before) and not after_title(before))  # "the U.S. millionares"


def keep_prob(sentence, start, capital=False, own=False):
    """The main tagger's probability that the word at start needs no change (from label_probs' pass): the layer's gate (KEEP_GATE).
    capital: a word that only wants its capital is the right word too, where it opens a sentence ("hello there!") and where it is the writer's own ("gmail")."""
    # a sentence left open is read with its full stop: the one the tagger wants there would count against the last word ("i lost my wallet")
    words, first = label_probs(sentence + "." if capital and sentence[-1:].isalnum() else sentence)
    k = next((i for i, (_, a, b) in enumerate(words) if a <= start < b), None)
    label, got = context_model().config.label2id, first.get(k, {})
    return got.get(label["$KEEP"], 0.0) + (got.get(label.get("$TRANSFORM_CASE_CAPITAL"), 0.0) if capital and (own or opens_sentence(sentence[:start])) else 0.0)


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
    return frozenset(line.split("->")[0].strip().lower() for line in text.splitlines() if "->" in line) - IN_LIST["listed_off"]


LISTED_NOT = {"inbetween", "alse"}  # the list says "between" and "else"; writers mean "in between" and "also"


@lru_cache(maxsize=1)
def listed():
    """The misspellings on Wikipedia's list that have one correction, a word we know: {misspelling: correction}."""
    rows = (line.split("->") for line in find("misspellings").read_text(encoding="utf-8").splitlines() if "->" in line)
    return {a.strip().lower(): b.strip() for a, b in rows if "," not in b and b.strip().isalpha() and known(b.strip()) and a.strip().lower() not in LISTED_NOT}


def listed_fix(w):
    """The one word people mean by a listed misspelling ("ommited": "omitted", not "committed"), without the entries that mean something else, or None."""
    return None if w in IN_LIST["listed_off"] else listed().get(w)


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
    for w, model, fix, want in [("frequecies", "frequently", "frequencies", True), ("celcius", "calcium", "celsius", True), ("recieve", "received", "receive", True), ("therrefore", "there", "therefore", True),
                                ("choosed", "chose", "choose", True), ("thier", "there", "their", True), ("crached", "cached", "crashed", False),
                                ("dont", "doesn't", "don't", True), ("parrent", "parents", "parent", True), ("apprecciate", "appreciating", "appreciate", False)]:
        assert own_ending(w, model, fix) is want, w
    SP.update({"closer"})
    for w, model, fix, want in [("belife", "believed", "belief", True), ("workd", "workers", "world", True), ("thier", "there", "their", True), ("swould", "would", "should", False),
                                ("dont", "doesn't", "don't", True)]:
        assert own_ending(w, model, fix) is want, (w, "closer")
    for w, ranked, want in [("senarios", ["scenario", "scenarios"], "scenarios"), ("miror", ["mirrors", "mirror"], "mirror"), 
                            ("drawed", ["drew", "drowned"], "drew"), ("wonderfull", ["wonderful", "wonderfully"], "wonderful")]:
        assert keep_ending(w, ranked, {ranked[0]: 0.0, ranked[1]: -8.0})[0] == want, w
    assert keep_ending("senarios", ["scenario", "scenarios"], {"scenario": 0.0, "scenarios": -13.0})[0] == "scenario"
    assert sp_same("wprk", "work") and sp_same("wlrks", "works") and not sp_same("wnts", "wants") and not sp_same("pfp", "pop")
    assert not risky("ehlpful", "helpful") and risky("hwo", "who") and risky("ehlpful", "shelfful")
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
    assert not foreign("We shoud order pizza tonigt.", 2) and foreign("la persona mas importante es mi madre", 2)
    SP.clear()
    sure = lambda w, **k: (candidates(w, **k) or {}).get("words", [None])[0]
    three = lambda: [sure("submachine"), sp_leave("somthing"), sure("Accordng", start=True)]
    SP.update(SP1 - USE_PARTS)
    assert three() == [None, True, None], three()
    SP.update(USE_PARTS)
    assert three() == [None, False, "According"], three()
    SP.update({"irregular"})
    assert irregular("teached") and irregular("Thinked") and not irregular("costed") and not irregular("walkd")
    assert candidates("teached") is None and candidates("swimmed") is None and sure("recieve") == "receive"
    assert not mined("personel") and sp_leave("contex") == (counts().get("contex", 0) >= SP_COMMON)
    SP.update({"mined"})
    assert sure("personel") == "personnel" and sure("Contex", start=True) == "Context" and not sp_leave("contex") and sure("goin") != "going"
    assert own_ending("personel", "personal", "personnel") and not own_ending("personel", "personnel", "personnel")
    assert sure("diningroom") == "dining room" and sure("theirown") == "their own" and run_together("importand") is None
    assert sure("lecturerof") == "lecturer of" and sure("hisdistrict") == "his district" and sure("forarms") != "for arms"
    assert sure("Personaly", start=True) == "Personally" and sure("Definetely", start=True) == "Definitely" and sure("Watters", start=True) is None
    assert run_together("importand") is None and run_together("nobodys") is None
    assert own_ending("fastfood", "fast", "fast food") and not own_ending("fastfood", "fast food", "fast food")
    assert sure("storebought") == "store bought" and sure("Anthropic", start=True) is None and sure("Accordng") is None
    SP.clear()
    SP.update(SP1)  # back to the default
    line = "$STARTSEPL|||SEPR$KEEP I SEPL|||SEPR$KEEP annouceSEPL|||SEPR$REPLACE_announce aSEPL|||SEPR$KEEP coffeetableSEPL|||SEPR$REPLACE_coffeeSEPL__SEPR$APPEND_table"
    assert relabel(line.replace("I SEPL", "ISEPL")).split(" ")[2:] == ["annouceSEPL|||SEPR$SPELL", "aSEPL|||SEPR$KEEP", "coffeetableSEPL|||SEPR$SPLIT"], relabel(line)
    print("ok")
