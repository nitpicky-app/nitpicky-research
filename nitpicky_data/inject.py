"""Inject realistic errors into clean human sentences. The target stays the original, byte for byte.

The rules are hand-written. The weights and error counts follow totals measured on BEA-2019 dev, and contain none of its text.
CoNLL-2014 stays out of this, as the final check.
"""
import random
import re

COMMON_CONFUSIONS = [("their", "there"), ("your", "you're"), ("its", "it's"), ("then", "than"), ("to", "too"), ("we're", "were")]
RARE_CONFUSIONS = [("affect", "effect"), ("affects", "effects"), ("affected", "effected"), ("lose", "loose"), ("who's", "whose"),
                   ("quite", "quiet"), ("advice", "advise"), ("accept", "except"), ("principal", "principle"),
                   ("compliment", "complement"), ("weather", "whether"), ("past", "passed"), ("peace", "piece"),
                   ("hear", "here"), ("brake", "break"), ("site", "sight"), ("desert", "dessert")]
CONFUSED = {}
for a, b in COMMON_CONFUSIONS + RARE_CONFUSIONS:
    CONFUSED[a], CONFUSED[b] = b, a
RARE_CONFUSED = {w for pair in RARE_CONFUSIONS for w in pair}
CONFUSED_RE = re.compile(r"\b(" + "|".join(map(re.escape, CONFUSED)) + r")\b", re.I)
FINITE_TAGS = {"VBD", "VBZ", "VBP", "MD"}
# Nouns with no plural. "Research" is left out, because "researches" is a real verb.
UNCOUNTABLE = {"information", "advice", "furniture", "equipment", "homework", "knowledge", "luggage", "baggage", "evidence",
               "traffic", "software", "feedback", "scenery", "machinery", "vocabulary"}
# Verbs that take their object directly, with the preposition learners often add ("discussed about the problem").
EXTRA_PREPOSITION = {"discuss": "about", "mention": "about", "describe": "about", "consider": "about", "emphasize": "on",
                     "reach": "to", "contact": "to", "marry": "with", "request": "for", "resemble": "to", "obey": "to", "approach": "to"}
# Word pairs that need this preposition, and what learners write instead. "" means it gets left out.
WRONG_PREPOSITION = {("depend", "on"): "of", ("interested", "in"): "on", ("good", "at"): "in", ("married", "to"): "with",
                     ("afraid", "of"): "from", ("arrive", "at"): "to", ("arrive", "in"): "to", ("listen", "to"): "",
                     ("wait", "for"): "", ("look", "at"): "", ("responsible", "for"): "of", ("capable", "of"): "to",
                     ("consist", "of"): "from", ("agree", "with"): "", ("focus", "on"): "at"}
# Verb and object pairs that go together, and the verb learners use instead.
COLLOCATIONS = {("take", "photo"): "make", ("take", "picture"): "make", ("take", "shower"): "make", ("take", "nap"): "make",
                ("take", "break"): "make", ("make", "decision"): "do", ("make", "mistake"): "do", ("make", "effort"): "do",
                ("make", "progress"): "do", ("make", "noise"): "do", ("make", "money"): "do", ("do", "homework"): "make",
                ("do", "exercise"): "make", ("do", "research"): "make", ("do", "job"): "make", ("pay", "attention"): "give"}
INFLECTED = {"make": {"VB": "make", "VBP": "make", "VBZ": "makes", "VBD": "made", "VBN": "made", "VBG": "making"},
             "do": {"VB": "do", "VBP": "do", "VBZ": "does", "VBD": "did", "VBN": "done", "VBG": "doing"},
             "give": {"VB": "give", "VBP": "give", "VBZ": "gives", "VBD": "gave", "VBN": "given", "VBG": "giving"}}
ADJECTIVE_NOUN = {("heavy", "rain"): "strong", ("heavy", "traffic"): "strong", ("strong", "coffee"): "heavy", ("strong", "tea"): "heavy"}
PREPOSITIONS = ["in", "on", "at", "to", "for", "of", "with", "from", "about", "by"]
CONFUSED_PREPOSITIONS = {"in": ["on", "at"], "on": ["in", "at"], "at": ["in", "on"], "to": ["for", "at"], "for": ["to", "of"],
                         "of": ["for", "from"], "with": ["by", "of"], "from": ["of", "by"], "about": ["of", "on"], "by": ["with", "from"]}
AUX_SWAPS = {"is": "are", "are": "is", "was": "were", "were": "was", "has": "have", "have": "has", "does": "do", "do": "does"}
# "Was" and "is" need their own forms, and spaCy can't make a regular past verb from its base.
TO_PRESENT = {"was": "is", "were": "are", "had": "has", "did": "does"}
TO_PAST = {"is": "was", "are": "were", "has": "had", "have": "had", "do": "did", "does": "did", "can": "could", "will": "would", "may": "might"}
THIRD_PERSON_IRREGULAR = {"have": "has", "do": "does", "go": "goes", "be": "is"}
PAST_TIME = re.compile(r"\b(?:yesterday|ago|last (?:night|week|month|year|summer|winter|spring|fall|time)|in (?:1\d{3}|200\d))\b", re.I)
SUBJECT_TO_OBJECT = {"i": "me", "he": "him", "she": "her", "we": "us", "they": "them"}
OBJECT_TO_SUBJECT = {"me": "I", "him": "he", "us": "we", "them": "they"}
POSSESSIVE_TO_OBJECT = {"my": "me", "his": "him", "our": "us", "their": "them"}
WORD_FORMS = {"different": "difference", "difference": "different", "important": "importance", "importance": "important", "successful": "success",
              "success": "successful", "beautiful": "beauty", "happiness": "happy", "health": "healthy", "healthy": "health", "safety": "safe",
              "difficulty": "difficult", "difficult": "difficulty", "education": "educate", "decision": "decide", "choice": "choose", "life": "live",
              "death": "dead", "knowledge": "know", "friendly": "friend", "easily": "easy", "better": "more good", "worse": "more bad"}
NOT_ADVERB_FORMS = {"family", "reply", "supply", "apply", "early", "daily", "only", "likely"}
FREQUENCY_ADVERBS = {"always", "never", "often", "usually", "sometimes", "rarely", "already", "just", "also"}
SPLIT_WORDS = {"everyone": "every one", "everything": "every thing", "something": "some thing", "someone": "some one", "nowadays": "now a days",
               "maybe": "may be", "cannot": "can not", "today": "to day", "online": "on line", "website": "web site", "anymore": "any more",
               "another": "an other", "without": "with out", "however": "how ever", "because": "be cause", "into": "in to", "already": "all ready"}
KEY_NEIGHBORS = {"a": "qs", "e": "wr", "i": "uo", "o": "ip", "n": "bm", "t": "ry", "s": "ad", "r": "et", "l": "k", "h": "gj"}
# Benchmark sentences with errors have 1 in 40%, 2 in 25%, and 3 or more in the rest, averaging over 2.5. v2's averaged 1.5 and stopped at 3.
ERRORS_PER_SENTENCE = (1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 7)
WORDS_PER_ERROR = 5  # a short sentence can't take many errors and still be recognizable
# Relative frequency of each error family, following each type's share of BEA-2019 dev's errors. Capital and typo are set below their
# share because so many words qualify for them: v3's data ended up with 11.7% and 12.5% against BEA-2019 dev's 4.6% and 5.1%.
WEIGHTS = {"punctuation": 18, "article": 11, "preposition": 10, "tense": 8, "capital": 4, "typo": 4, "verb_form": 6, "extra_article": 5,
           "noun_number": 6, "subject_verb": 4, "pronoun": 3, "morph": 3, "confusable": 3, "apostrophe": 3,
           "preposition_use": 3, "collocation": 3, "word_order": 2, "uncountable": 1, "repeat": 1}
# These need a particular word in the sentence, so they'd hardly ever come up by chance. When one can apply, it usually does.
PREFERRED_CHANCE = 0.7


_stems = {w.rstrip("e") for w in UNCOUNTABLE} | {verb.rstrip("e") for verb, _ in WRONG_PREPOSITION} | {verb.rstrip("e") for verb in EXTRA_PREPOSITION}
_stems |= {noun.rstrip("e") for _, noun in COLLOCATIONS} | {noun for _, noun in ADJECTIVE_NOUN} | RARE_CONFUSED
# Common enough that random sampling already finds plenty, and searching for them would crowd out the rest.
_stems -= {"here", "hear", "past", "passed", "quite", "quiet", "break", "brake", "site", "sight", "piece", "peace"}
# Finds sentences a preferred rule might apply to, cheaply, so the expensive parsing only runs on likely ones.
TARGET_RE = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, _stems), key=len, reverse=True)) + r")\w*\b", re.I)


def match_case(new, old):
    if old.isupper() and len(old) > 1:
        return new.upper()
    return new[0].upper() + new[1:] if old[0].isupper() else new


def third_person(verb):
    if re.search(r"(s|sh|ch|x|z|o)$", verb):
        return verb + "es"
    if re.search(r"[^aeiou]y$", verb):
        return verb[:-1] + "ies"
    return verb + "s"


def subject_verb(doc, rng):
    out = []
    for t in doc:
        if t.tag_ not in ("VBZ", "VBP", "VBD") or not any(c.dep_ == "nsubj" for c in t.children) or "'" in t.text:
            continue
        low = t.lower_
        if low in AUX_SWAPS:
            new = AUX_SWAPS[low]
        elif t.tag_ == "VBZ" and low.endswith("s") and t.lemma_.isalpha():
            new = t.lemma_
        elif t.tag_ == "VBP" and low.isalpha():
            new = third_person(low)
        else:
            continue
        out.append((t.idx, t.idx + len(t), match_case(new, t.text)))
    return out


def verb_form(doc, rng):
    return [(t.idx, t.idx + len(t), match_case(t.lemma_, t.text)) for t in doc
            if t.tag_ in ("VBD", "VBG", "VBN") and t.lemma_.isalpha() and t.lemma_.lower() != t.lower_
            and t.lemma_.lower() != "be"]


def article(doc, rng):
    """Only errors that leave the sentence wrong. Swapping "the" and "a" on a singular noun
    is still valid English, and would teach the model to change correct text."""
    out = []
    # Without a verb it may be a deliberate fragment: "Long day." is fine, so removing "The" would teach the model to fix it.
    complete = any(t.tag_ in FINITE_TAGS for t in doc)
    for t in doc:
        if t.lower_ not in ("a", "an", "the") or t.dep_ != "det" or t.i + 1 >= len(doc):
            continue
        next_word = doc[t.i + 1]
        if t.lower_ == "a":
            out.append((t.idx, t.idx + 1, match_case("an", t.text)))
        elif t.lower_ == "an":
            out.append((t.idx, t.idx + 2, match_case("a", t.text)))
        elif t.head.tag_ == "NNS":  # "a books"
            out.append((t.idx, t.idx + 3, match_case("a", t.text)))
        if t.head.tag_ == "NN" and complete:  # missing article on a singular noun, keeping a sentence-initial capital
            first = next_word.text[0].upper() if t.i == 0 else next_word.text[0]
            out.append((t.idx, next_word.idx + 1, first))
    for t in doc:  # "an information": these nouns never take "a"
        if t.lower_ in UNCOUNTABLE and t.tag_ == "NN" and t.text.islower() and t.i > 0 and not any(c.dep_ in ("det", "poss", "amod", "compound") for c in t.children):
            out.append((t.idx, t.idx, "an " if t.text[0] in "aeiou" else "a "))
    return out


# Nouns that plainly don't take "the" when they stand alone: "we had the lunch at the home".
BARE_NOUNS = {"breakfast", "lunch", "dinner", "home", "football", "soccer", "tennis", "basketball", "baseball", "golf", "chess", "english", "math", "history", "nature", "society", "happiness"}
TIME_NOUNS = {"year", "month", "week", "night", "summer", "winter", "spring", "fall", "time"}


def extra_article(doc, rng):
    """An unnecessary "the", 3.7% of BEA-2019 dev's errors and under 1.2% of v3's. Only where it leaves the sentence wrong, so correct text isn't taught away."""
    out = []
    for t in doc:
        if t.i == 0 or doc[t.i - 1].lower_ in ("the", "a", "an", "this", "that"):
            continue
        bare = not any(c.dep_ in ("det", "poss", "amod", "compound", "nummod") for c in t.children)
        if t.lower_ in BARE_NOUNS and t.tag_ in ("NN", "NNP") and bare and t.dep_ != "compound":  # "the lunch"
            out.append((t.idx, t.idx, "the "))
        elif t.pos_ == "PROPN" and t.text.istitle() and t.is_alpha and t.dep_ in ("pobj", "nsubj", "dobj") and bare and doc[t.i - 1].pos_ != "PROPN" and (t.i + 1 == len(doc) or doc[t.i + 1].pos_ != "PROPN"):  # "the Paris"
            out.append((t.idx, t.idx, "the "))
        elif t.dep_ == "poss" and t.tag_ == "PRP$":  # "the my friend"
            out.append((t.idx, t.idx, "the "))
        elif t.lower_ in ("last", "next") and t.head.lower_ in TIME_NOUNS and not any(c.dep_ == "det" for c in t.head.children):  # "the last week"
            out.append((t.idx, t.idx, "the "))
    return out


def preposition(doc, rng):
    """Swapped for the ones learners mix it up with, or left out after a verb ("go school")."""
    out = []
    for t in doc:
        if t.lower_ in PREPOSITIONS and t.dep_ == "prep":
            new = rng.choice(CONFUSED_PREPOSITIONS[t.lower_])
            out.append((t.idx, t.idx + len(t), match_case(new, t.text)))
            if t.head.pos_ == "VERB" and t.i > 0 and t.i + 1 < len(doc) and t.whitespace_:
                out.append((t.idx, t.idx + len(t) + 1, ""))
    return out


SINGULAR_DET = {"a", "an", "this", "that", "each", "every", "another"}
PLURAL_DET = {"these", "those", "many", "several", "few", "both"}


def noun_number(doc, rng):
    """Only where a neighbouring word makes the change wrong ("every weeks", "these book").
    "The study" and "the studies" are both valid, so a bare swap would not be an error."""
    out = []
    for t in doc:
        if not t.text.isalpha() or not t.text.islower():
            continue
        dets = {c.lower_ for c in t.children if c.dep_ in ("det", "amod", "nummod")}
        if t.tag_ == "NN" and len(t) > 2 and not t.text.endswith("s") and dets & SINGULAR_DET:
            out.append((t.idx, t.idx + len(t), third_person(t.text)))
        elif t.tag_ == "NNS" and t.lemma_ != t.lower_ and t.lemma_.isalpha() and (
                dets & PLURAL_DET or any(c.dep_ == "nummod" and c.lower_ not in ("one", "1") for c in t.children)):
            out.append((t.idx, t.idx + len(t), t.lemma_))
        elif t.tag_ == "NNS" and t.lemma_ != t.lower_ and t.lemma_.isalpha() and not any(c.dep_ in ("det", "poss", "nummod", "amod", "compound") for c in t.children):
            out.append((t.idx, t.idx + len(t), t.lemma_))  # a bare plural needs its ending: "I like dog"
    return out


def present_of(verb):
    """The present form that agrees with the verb's subject, for a past verb."""
    lemma = verb.lemma_
    while verb.dep_ == "conj":  # "she looked up and walked away" shares its subject with the first verb
        verb = verb.head
    subject = next((c for c in verb.children if c.dep_ == "nsubj"), None)
    plural = subject is None or subject.tag_ in ("NNS", "NNPS") or subject.lower_ in ("i", "we", "you", "they")
    return lemma if plural else THIRD_PERSON_IRREGULAR.get(lemma, third_person(lemma))


def tense(doc, rng):
    """Only where the sentence itself shows the tense is wrong: a past time phrase, or another verb in the tense it had.
    With neither, "He walks" is as valid as "He walked", and changing it would teach the model to change correct text."""
    past = [t for t in doc if t.tag_ == "VBD" and t.text.isalpha()]
    present = [t for t in doc if t.tag_ in ("VBZ", "VBP", "MD") and t.lower_ in TO_PAST]
    out = []
    if PAST_TIME.search(doc.text) or len(past) >= 2:
        out += [(t.idx, t.idx + len(t), match_case(TO_PRESENT.get(t.lower_, present_of(t)), t.text)) for t in past if t.lemma_.isalpha()]
    if len(present) >= 2:
        out += [(t.idx, t.idx + len(t), match_case(TO_PAST[t.lower_], t.text)) for t in present]
    return [e for e in out if e[2].lower() != doc.text[e[0]:e[1]].lower()]


def pronoun(doc, rng):
    """The wrong case: "me went", "gave it to he", "them house"."""
    out = []
    for t in doc:
        new = None
        if t.dep_ == "nsubj":
            new = SUBJECT_TO_OBJECT.get(t.lower_)
        elif t.dep_ in ("dobj", "pobj", "dative"):
            new = OBJECT_TO_SUBJECT.get(t.lower_)
        elif t.dep_ == "poss":
            new = POSSESSIVE_TO_OBJECT.get(t.lower_)
        if new:
            new = new if t.i > 0 or new == "I" else new.capitalize()
            out.append((t.idx, t.idx + len(t), new))
    return out


def morph(doc, rng):
    """The right word in the wrong form: "drove careful", "a quickly car", "more big", "the different between"."""
    out = []
    for t in doc:
        if not t.text.isalpha() or not t.text.islower():
            continue
        low = t.lower_
        if low in WORD_FORMS:
            out.append((t.idx, t.idx + len(t), WORD_FORMS[low]))
        elif t.pos_ == "ADV" and low.endswith("ly") and len(low) > 5 and low not in NOT_ADVERB_FORMS and t.dep_ == "advmod" and t.head.pos_ == "VERB":
            base = low[:-3] + "y" if low.endswith("ily") else low[:-2] + "e" if low.endswith("bly") else low[:-2]
            out.append((t.idx, t.idx + len(t), base))
        elif t.dep_ == "amod" and t.tag_ == "JJ" and len(low) > 4 and low[-1] not in "ye" and not low.endswith(("ed", "ing")):
            out.append((t.idx, t.idx + len(t), f"{low}ly"))
        elif t.tag_ in ("JJR", "JJS") and t.lemma_ != low and t.lemma_.isalpha():
            out.append((t.idx, t.idx + len(t), f"{'more' if t.tag_ == 'JJR' else 'most'} {t.lemma_}"))
    return out


def word_order(doc, rng):
    """Two neighbours swapped, the way learners do: "house big", "go always"."""
    out = []
    for t in doc[:-1]:
        after = doc[t.i + 1]
        if not (t.whitespace_ and t.text.isalpha() and after.text.isalpha() and t.text.islower() and after.text.islower()):
            continue
        if (t.dep_ == "amod" and t.head.i == after.i and after.pos_ == "NOUN") or (t.lower_ in FREQUENCY_ADVERBS and after.pos_ == "VERB"):
            out.append((t.idx, after.idx + len(after), f"{after.text} {t.text}"))
    return out


def confusable(doc, rng):
    return [(m.start(), m.end(), match_case(CONFUSED[m.group().lower()], m.group())) for m in CONFUSED_RE.finditer(doc.text)]


def rare_confusable(doc, rng):
    return [e for e in confusable(doc, rng) if doc.text[e[0]:e[1]].lower() in RARE_CONFUSED]


def uncountable(doc, rng):
    """"Informations", and "much information" becoming "many informations"."""
    out = []
    for t in doc:
        if t.lower_ not in UNCOUNTABLE or t.tag_ != "NN" or not t.text.islower():
            continue
        if t.i > 0 and doc[t.i - 1].lower_ == "much":
            before = doc[t.i - 1]
            out.append((before.idx, t.idx + len(t), f"{match_case('many', before.text)} {t.text}s"))
        else:
            out.append((t.idx, t.idx + len(t), f"{t.text}s"))
    return out


def preposition_use(doc, rng):
    out = []
    for t in doc:
        extra = EXTRA_PREPOSITION.get(t.lemma_)
        # Only where the object follows the verb directly, so the new word lands in the right place.
        if extra and t.pos_ == "VERB" and t.i + 1 < len(doc) and doc[t.i + 1].pos_ in ("DET", "NOUN", "PROPN", "PRON", "ADJ", "NUM") \
                and any(c.dep_ == "dobj" for c in t.children):
            out.append((t.idx + len(t), t.idx + len(t), f" {extra}"))
        if t.i + 1 < len(doc):
            after = doc[t.i + 1]
            wrong = WRONG_PREPOSITION.get((t.lemma_, after.lower_))
            if wrong:
                out.append((after.idx, after.idx + len(after), wrong))
            elif wrong == "":
                out.append((t.idx + len(t), after.idx + len(after), ""))
    return out


def collocation(doc, rng):
    """Common phrasings with the verb or adjective learners tend to pick: "made a photo", "strong rain"."""
    out = []
    for t in doc:
        if t.pos_ == "VERB" and t.tag_ in INFLECTED["make"]:
            for c in t.children:
                wrong = COLLOCATIONS.get((t.lemma_, c.lemma_.lower())) if c.dep_ == "dobj" else None
                if wrong:
                    out.append((t.idx, t.idx + len(t), match_case(INFLECTED[wrong][t.tag_], t.text)))
        if t.pos_ == "ADJ" and t.i + 1 < len(doc):
            wrong = ADJECTIVE_NOUN.get((t.lower_, doc[t.i + 1].lemma_.lower()))
            if wrong:
                out.append((t.idx, t.idx + len(t), match_case(wrong, t.text)))
    return out


def joins_clauses(conjunction):
    """"We left, and they stayed" needs its comma. In a list, the comma before "and" is a style choice."""
    return any(c.dep_ == "conj" and any(g.dep_ in ("nsubj", "nsubjpass") for g in c.children) for c in conjunction.head.children)


def punctuation(doc, rng):
    """Commas a careful writer needs, or doesn't. Serial commas are a style choice, and so is a missing
    final period on a short casual line, so removing those would teach the model to impose them."""
    out = []
    for t in doc:
        if t.text == "," and 0 < t.i < len(doc) - 1:
            following = doc[t.i + 1]
            if following.lower_ not in ("and", "or", "nor", "but") or joins_clauses(following):
                out.append((t.idx, t.idx + 1, ""))
        elif t.text == ";" and t.i > 0 and doc[t.i - 1].whitespace_ == "":
            out.append((t.idx, t.idx + 1, ","))
        elif t.lower_ == "that" and t.dep_ == "mark" and t.i > 1 and doc[t.i - 1].is_alpha:  # "He said, that it rained."
            out.append((doc[t.i - 1].idx + len(doc[t.i - 1]), doc[t.i - 1].idx + len(doc[t.i - 1]), ","))
        elif t.dep_ == "nsubj" and t.pos_ == "NOUN" and t.i + 1 < len(doc) and t.head.i == t.i + 1:  # "The young man, went home."
            out.append((t.idx + len(t), t.idx + len(t), ","))
    if len(doc) >= 12 and doc[-1].text == ".":
        out.append((doc[-1].idx, doc[-1].idx + 1, ""))
    if len(doc) >= 5 and doc[-1].text == "?":
        out.append((doc[-1].idx, doc[-1].idx + 1, "."))
    return out


def apostrophe(doc, rng):
    out = []
    for t in doc:
        if t.text in ("'s", "n't", "'re", "'ve", "'ll", "'d", "'m") and t.i > 0 and doc[t.i - 1].whitespace_ == "":
            out.append((t.idx, t.idx + len(t), t.text.replace("'", "")))
    return out


def capital(doc, rng):
    """Capitals and spacing: "paris", "i", "I love Music", "every one", "alot"."""
    text = doc.text
    out = []
    if text and text[0].isupper() and (len(text) == 1 or not text[1].isupper()):
        out.append((0, 1, text[0].lower()))
    for t in doc:
        if t.text == "I" and t.i > 0:
            out.append((t.idx, t.idx + 1, "i"))
        elif t.pos_ == "PROPN" and t.i > 0 and t.text.istitle() and t.is_alpha:
            out.append((t.idx, t.idx + 1, t.text[0].lower()))
        elif t.pos_ == "NOUN" and t.i > 0 and t.is_alpha and t.text.islower() and len(t) > 3 and rng.random() < 0.1:  # every noun qualifies, so it would crowd out the rest
            out.append((t.idx, t.idx + 1, t.text[0].upper()))
        if t.lower_ in SPLIT_WORDS:
            out.append((t.idx, t.idx + len(t), match_case(SPLIT_WORDS[t.lower_], t.text)))
        if t.lower_ == "a" and t.i + 1 < len(doc) and doc[t.i + 1].lower_ == "lot" and t.whitespace_:
            out.append((t.idx, doc[t.i + 1].idx + 3, match_case("alot", t.text)))
        if t.text == "-" and t.i > 0 and doc[t.i - 1].whitespace_ == "" and not t.whitespace_:
            out.append((t.idx, t.idx + 1, " "))  # "well known"
    return out


def typo(doc, rng):
    out = []
    for t in doc:
        word = t.text
        if len(word) < 4 or not word.isalpha() or not word.islower() or t.pos_ == "PROPN":
            continue
        i = rng.randrange(1, len(word) - 1)
        kind = rng.choice(("swap", "drop", "double", "key"))
        if kind == "swap" and word[i] != word[i + 1]:
            new = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        elif kind == "drop":
            new = word[:i] + word[i + 1:]
        elif kind == "double":
            new = word[:i] + word[i] + word[i:]
        elif kind == "key" and word[i] in KEY_NEIGHBORS:
            new = word[:i] + rng.choice(KEY_NEIGHBORS[word[i]]) + word[i + 1:]
        else:
            continue
        out.append((t.idx, t.idx + len(t), new))
    return out


def repeat(doc, rng):
    return [(t.idx, t.idx + len(t), f"{t.text} {t.text}") for t in doc
            if t.is_alpha and t.is_stop and t.lower_ not in ("had", "that")]


FAMILIES = {f.__name__: f for f in (subject_verb, verb_form, article, extra_article, preposition, noun_number, confusable, punctuation, apostrophe, capital,
                                    typo, repeat, uncountable, preposition_use, collocation, tense, pronoun, morph, word_order)}
PREFERRED = {"confusable": rare_confusable, "uncountable": uncountable, "preposition_use": preposition_use, "collocation": collocation}


def inject(doc, rng):
    """Return (corrupted text, error families used), or None if no rule applied.

    Edits are kept apart so each one stays a single, realistic error.
    """
    wanted = min(rng.choice(ERRORS_PER_SENTENCE), max(1, len(doc) // WORDS_PER_ERROR))
    families = list(WEIGHTS)
    weights = [WEIGHTS[f] for f in families]
    chosen, used = [], []
    for family, find in PREFERRED.items():
        candidates = find(doc, rng)
        if candidates and len(chosen) < wanted and rng.random() < PREFERRED_CHANCE:
            edit = rng.choice(candidates)
            if all(edit[1] < c[0] - 1 or edit[0] > c[1] + 1 for c in chosen) and doc.text[edit[0]:edit[1]] != edit[2]:
                chosen.append(edit)
                used.append(family)
    for _ in range(wanted * 8):
        if len(chosen) == wanted:
            break
        family = rng.choices(families, weights)[0]
        candidates = FAMILIES[family](doc, rng)
        if not candidates:
            continue
        edit = rng.choice(candidates)
        if all(edit[1] < c[0] - 1 or edit[0] > c[1] + 1 for c in chosen) and doc.text[edit[0]:edit[1]] != edit[2]:
            chosen.append(edit)
            used.append(family)
    if not chosen:
        return None
    text = doc.text
    for start, end, new in sorted(chosen, reverse=True):
        text = text[:start] + new + text[end:]
    return (text, used) if text != doc.text else None
