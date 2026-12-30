"""New rules, each behind its own switch in RULES (all ten; `only(...)` turns them on one at a time for scoring).

Text rules (last step on a final text, `apply_text`):
  bracket   a space before "(" and after ")" around a bracketed phrase of 2+ words:  "dr johnson(who is x and y)tried" -> "dr johnson (who is x and y) tried"
  title     "dr / mr / mrs / ms" before a name-like word -> "Dr. / Mr. / Mrs. / Ms." (only in text that has capitals; the name's own capital is
            left to the existing models)
  overreg   over-regularized irregular forms ("layed" -> "laid", "runned" -> "ran", "companys" -> "companies"): the word is not in the
            dictionary, the fix is, and the pair is in the closed list shared/irregulars.json (plus the productive y -> ies plural)
Edits made inside easy_merge.merge (semi and split run BEFORE the spelling layer so it can't turn "shoul" into "should"; edits.suggestions
lets such a respelling through its voice filters while they are on, see respelled):
  semi      "That;s" -> "That's": a semicolon typed for the apostrophe of a contraction (no spaces around it; the joined form is a known contraction)
  split     "shoul dn't" -> "shouldn't", "misspel led" -> "misspelled": a word split by a stray space (one piece is not a word, the joined word is)
  contractions_missing_apostrophe (rule id "contractions-missing-apostrophe"): "im" -> "I'm", "dont" -> "don't",
            "thats", "youre", "ive" ... (sure forms), and with context "cant", "wont", "id", "ill" (else silent). A pre edit like semi, so it wins over a model's
            "im" -> "Im"; a capital the model gave the same word stays ("Dont" -> "Don't"); inside a larger model edit the fix goes into that edit
            (fold_contractions). Silent in text with no capital letter anywhere (the writer's style, the lower guard's test). Not well, were, shell, hell, its.
  too       "need too worry" -> "need to worry": "too" for "to" after a verb that takes an infinitive, before a base-form verb that is
            not also an adjective (else silent); a text step on the merged sentence (too_fix), after the other edits
            and "kill of another" -> "kill off another": "of" for "off" after a verb that takes off, before a word off can come before
            (of_off_edits, a pre edit; the meaning guard)
Dup       a doubled closed-class word is dropped ("the the" -> "the"; the list of gate (c); never "had had", "that that", names, line breaks)
  than      "that" -> "than" after a comparative when a number, a name or "before / ever / usual ..." that ends its clause follows ("faster that Grammarly")
Gates on existing edits (cheap checks before acting; easy_merge.merge and easy_merge.cap_starts call them):
  gate_cap     (a) CAP1 adds a capital only to something that reads as a sentence, not a short label or list item
  gate_an      (b) an a <-> an edit is dropped when the next word is said both ways ("a historic") or its sound asks for the other one
  gate_repeat  (c) an edit that drops a repeated word is dropped unless the word is closed-class ("the the", "to to"; never "that that", "had had")
  gate_comma   (d) a comma added after a sentence-initial discourse marker needs a next word that is not an adjective, adverb, preposition,
               conjunction or verb

Credit: the ideas for the over-regularized forms, the sentence test, the a/an sound test with a silent "either" case, the repeated-word
homograph test and the discourse-marker part-of-speech test follow how Harper (Automattic, harper-core, Apache License 2.0,
https://github.com/Automattic/harper) decides in regular_irregulars.rs, sentence_capitalization.rs, an_a.rs, repeated_words.rs and
discourse_markers.rs. The edits semi, split and too fix cases Harper's demo text catches (its split-word and word-pair checks); their conditions are our own.
No Harper code or data is copied: the lists below are written here, and the tests are ours.
"""
import json
import math
import re
import unicodedata
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from nitpicky_model import provenance, spell

# Each passed its own rule, fixed before scoring.
RULES = {"bracket": True, "title": True, "overreg": True, "gate_cap": True, "gate_an": True, "gate_repeat": True, "gate_comma": True,
         "semi": True, "split": True, "too": True,
         "dup": True, "than": True,  
         "phrases": True, "name_capitals": True,  # The table phrases.json
         "contractions_missing_apostrophe": True}  # "im" -> "I'm", "dont" -> "don't" ... (rule id "contractions-missing-apostrophe")
# The spelling-dialect fix (dialect.py) is on by default (it did not pass its pass rule, see
# shared-ux-task-2.md). A writer can turn it off in Customize rules ("spelling-dialect"); it is the last text step.
RULES["spelling_dialect"] = True
# The comma before the last "and" of a list (oxford.py): the writer picks always, never, or neither (as shipped)
RULES["oxford_comma"] = RULES["no_oxford_comma"] = False


def for_scoring():
    """The Python reference's scoring paths (ship, port_compare, rules_new_run, rules_examples) call this: benchmarks are reported with the dialect fix off."""
    RULES["spelling_dialect"] = False
TEXT_RULES = ("title", "bracket", "overreg")  # the order apply_text runs them in


@contextmanager
def only(*names):
    """Exactly these rules on, for the block (tests and scoring); the old switches are put back."""
    assert set(names) <= set(RULES), names
    saved = dict(RULES)
    RULES.update({k: k in names for k in RULES})
    try:
        yield
    finally:
        RULES.update(saved)


def apply_text(src, out, dialect="us", trace=None):
    """The text rules on, over the final text `out` of the writer's text `src`. The spelling-dialect fix (off unless switched on) is the last of them.
    trace: a provenance.Trace of the writer's text; each rule's change is a step of it (rule ids: the rules' own, "spelling-dialect" for the fix)."""
    trace = trace or provenance.NULL
    for name, f in (("title", lambda t: title_abbrev(src, t)), ("bracket", bracket_space), ("overreg", over_regular)):
        if RULES[name]:
            out = f(out)
            trace.step(out, name)
    if RULES["gate_an"] and len(CODE_TOKEN.findall(out)) < 2:
        out = articles(out)
        trace.step(out, "gate-an")
    for name, always in (("oxford_comma", True), ("no_oxford_comma", False)):
        if RULES[name] and len(CODE_TOKEN.findall(out)) < 2:
            from nitpicky_model import oxford
            out = oxford.fix(out, always)
            trace.step(out, name.replace("_", "-"))
    if RULES["spelling_dialect"]:
        from nitpicky_model import dialect as d
        out = d.fix(out, dialect)
        trace.step(out, "spelling-dialect")
    return out


# ---------------------------------------------------------------------------------------------- bracket spacing
LETTER = r"[^\W\d_]"
CODE_TOKEN = re.compile(r"\(\)|(?<![=!<>])=(?![=>])|;[ \t]*$", re.M)  # two of these: the text is code, leave all of it
MASK = re.compile(r"`[^`\n]*`|\S*(?:://|www\.|/|@)\S*")  # inline code, URLs, paths, emails: brackets inside them are theirs
PAIR = re.compile(r"\(([^()\n]*)\)")
GLUED = re.compile(r"[\w.]*\w\Z")  # the word touching "(": "obj.method", "my_func", "foo"
CODE_WORDS = {"foo", "bar", "baz", "print", "println", "printf", "echo"}  # code-looking heads: print("hello world"), foo(bar baz)
QUOTES = "\"'‘’“”"
HEAD_WORD = re.compile(rf"{LETTER}+(?:['’-]{LETTER}+)*")


def bracket_space(text):
    """A space before "(" when a letter comes right before it, and after ")" when a letter follows, for a bracket that holds a phrase of
    2 or more words (at least two of 2+ letters) and closes in the same sentence. Not `word(s)`, `f(x)`, `(s)he`, `:)`, `1)`, URLs,
    inline code, [x] / {x}, nor text with 2 or more code-like tokens."""
    if len(CODE_TOKEN.findall(text)) >= 2 or "(" not in text:
        return text
    masked = MASK.sub(lambda m: "\0" * len(m[0]), text)
    adds = []
    for m in PAIR.finditer(masked):
        inner = m[1]
        words = [w for w in inner.split() if re.search(LETTER, w)]  # "XML-like" is one word
        letters = re.findall(rf"{LETTER}+", inner)
        if (len(words) < 2 or sum(len(w) >= 2 for w in letters) < 2 or re.search(r"[.!?](?:\s|$)", inner)
                or inner[:1].isspace() or inner[-1:].isspace()):  # "( u might know)": spaces inside are the writer's own bracket style
            continue
        s, e = m.start(), m.end()
        glued = GLUED.search(masked[:s])
        if inner[0] in QUOTES or glued and (re.search(r"[._]|[a-z][A-Z]", glued[0]) or glued[0].lower() in CODE_WORDS):  # pasted code: print("a b"), obj.f(a b)
            continue
        before = re.search(r"\S+$", masked[:s])
        if before and HEAD_WORD.fullmatch(before[0]):
            adds.append(s)
        if e < len(masked) and re.match(LETTER, masked[e]):
            adds.append(e)
    for p in sorted(adds, reverse=True):
        text = text[:p] + " " + text[p:]
    return text


# ---------------------------------------------------------------------------------------------- title abbreviations
TITLE = re.compile(r"(?<![\w.'’@#/-])(dr|mr|mrs|ms)(\.?)(?=[ \t]+([^\W\d_][\w'’-]*))")
BEFORE_NOT = {"the", "a", "an", "my", "your", "his", "her", "our", "their", "this", "that", "each", "every", "some", "any", "no", "few", "several",
              "many", "couple", "of", "per", "than"}  # "the dr said", "a few ms longer"
FUNCTION = set("""a an the and or but so if of in on at to for with from by as is are was were be been am do does did have has had will would
can could should may might must not no yes this that these those it its i you he she we they me him her us them my your his our their who
what when where why how which then than there here just also very too more most much many some any all one two three""".split())


MS_PRODUCTS = {"word", "teams", "excel", "powerpoint", "paint", "office", "edge", "outlook", "access", "project", "visio", "onenote", "store", "defender"}


def name_like(w):
    """The word after a title: a capitalized word, or a lowercase one the dictionary knows only as a name or not at all ("johnson")."""
    from nitpicky_eval.easy_merge import verb_bases
    from nitpicky_model.spell import dictionary, known
    if w[:1].isupper():
        return True
    lw = w.lower()
    if not w.isalpha() or lw in FUNCTION or lw in verb_bases():
        return False
    return not known(lw) or w.capitalize() in dictionary()[0]


def title_abbrev(src, text):
    """dr / mr / mrs / ms -> Dr. / Mr. / Mrs. / Ms. before a name-like word, in text where the writer used capitals (src: lower_guard keeps an
    all-lowercase text as it is). Not after "the", "my", "a few", a number; not before a verb or a function word. Ruling: the name's own
    capital is not added here."""
    if not any(c.isupper() for c in src):
        return text

    def fix(m):
        prev = (re.findall(r"\S+", text[:m.start()]) or [""])[-1].strip(".,;:!?\"'()").lower()
        if (prev in BEFORE_NOT or any(c.isdigit() for c in prev) or not name_like(m[3])
                or m[1].lower() == "ms" and m[3].lower() in MS_PRODUCTS):  # "ms Word" is Microsoft Word
            return m[0]
        return m[1].capitalize() + "."
    return TITLE.sub(fix, text)


# ---------------------------------------------------------------------------------------------- over-regularized forms
AUX = {"have", "has", "had", "having", "been", "be", "being", "is", "are", "was", "were", "am", "get", "gets", "got", "'ve", "'d", "ve", "d"}
WORD_BARE = re.compile(r"(?<![\w@#/\\.'’:=<>`$&+~-])([A-Za-z]+)(?![\w'’@/\\-])")


def regular_forms(base):
    """The wrong -ed forms a learner writes for an irregular verb: "layed", "runned", "teached", "taked"."""
    forms = {base + "ed"}
    if base.endswith("e"):
        forms |= {base + "d", base[:-1] + "ed"}
    if re.search(r"[^aeiou]y$", base):
        forms.add(base[:-1] + "ied")
    if re.search(r"[^aeiou][aeiou][^aeiouwxy]$", base):
        forms.add(base + base[-1] + "ed")
    return forms


@lru_cache(maxsize=1)
def irregular_verbs():
    """[[base, past, participle], ...] from irregulars.json."""
    return json.loads((Path(__file__).resolve().parents[1] / "shared" / "irregulars.json").read_text(encoding="utf-8"))["verbs"]


@lru_cache(maxsize=1)
def irregular_table():
    """{wrong form: (right past, right participle, base)} for verbs, {wrong: the right plural three times} for nouns, from irregulars.json."""
    data = json.loads((Path(__file__).resolve().parents[1] / "shared" / "irregulars.json").read_text(encoding="utf-8"))
    table = {}
    for base, past, pp in data["verbs"]:
        if base == "be":
            continue
        for wrong in regular_forms(base):
            table.setdefault(wrong, (past, pp, base))
    for sg, pl in data["nouns"]:
        for wrong in (sg + "s", sg + "es"):
            table.setdefault(wrong, (pl, pl, pl))
    return table


def keep_case(word, right):
    return right.upper() if len(word) > 1 and word.isupper() else right.capitalize() if word[:1].isupper() else right


# The words irregular_form looks past ("have you ever finded") and the ones a base form follows ("did he goed", "will taked")
PASSED = set("never ever already just always not also even only really still often almost all".split())
SUBJECTS = {"i", "you", "he", "she", "it", "we", "they"}
BASE_AFTER = set("do does did don't doesn't didn't dont doesnt didnt can could will would shall should must may might can't won't cannot couldn't wouldn't shouldn't".split())


def irregular_form(before, forms):
    """The form of an irregular verb (past, participle, base) that fits after `before`: the participle after have / be / get, the base form after
    do / did, a modal or "to", else the past."""
    past, pp, base = forms
    clause = re.split(r'[.,;:!?()"\n]', before)[-1].lower().replace("’", "'")
    subject = False
    for w in reversed(re.findall(r"[\w']+", clause)[-4:]):
        tail = w.rsplit("'", 1)[1] if "'" in w else None
        if w in BASE_AFTER or not subject and (w in ("to", "let's") or tail == "ll"):
            return base
        if w in AUX or tail in ("ve", "d", "s", "re", "m"):
            return pp if not subject or w in ("have", "has", "had") else past
        if w in SUBJECTS and not subject:
            subject = True
        elif w not in PASSED:
            break
    return past


def over_regular_word(text, start, w):
    """over_regular for the word w at `start` of text: its right form, or None when it is no over-regularized one."""
    from nitpicky_model.spell import known
    lw, before = w.lower(), text[:start]
    if not (w.islower() or w.istitle()) or known(lw) or before.count("`") % 2:
        return None
    if w.istitle() and re.search(r"[^.!?\"'(\s]\s*$", before):  # a name in mid-sentence ("Sayd")
        return None
    if lw in irregular_table():
        right = irregular_form(before, irregular_table()[lw])
    elif re.fullmatch(r"[a-z]+[^aeiouy]ys", w) and known(lw[:-1]):
        right = lw[:-2] + "ies"
    else:
        return None
    return keep_case(w, right) if known(right) else None


def irregular_edits(masked):
    """The words of the masked sentence in the table of irregular forms, fixed before the models' and the spelling layer's edits
    ("catched" -> "caught", not "cached")."""
    found = ((m, over_regular_word(masked, m.start(), m[1])) for m in WORD_BARE.finditer(masked) if m[1].lower() in irregular_table())
    return [{"start": m.start(), "end": m.end(), "replacement": right, "rule": "overreg"} for m, right in found if right]


def over_regular(text):
    """An over-regularized irregular form -> the right form, only when the word is not in the dictionary and the right form is. Verbs with
    different past and participle: the participle after have / be / get, else the past. Also the productive plural: consonant + "ys" -> "ies"."""
    return verb_forms(WORD_BARE.sub(lambda m: over_regular_word(text, m.start(), m[1]) or m[1], text))


def mend(src, edits):
    """Two slips of the models, mended: "am living" -> "have living" lacks its "been", and "Its realy good" -> "It's was really good" has a verb too many."""
    def next_ing(e):
        after = src[e["end"]:]
        if len(after) - len(after.lstrip(" ")) != 1:
            return False
        words = next((f["replacement"] for f in edits if f["start"] == e["end"] + 1), after[1:]).split()
        return bool(words) and len(words[0]) > 4 and words[0].endswith("ing")

    def fix(e):
        old, new = src[e["start"]:e["end"]].lower(), e["replacement"]
        if old in ("am", "is", "are", "'m", "'re") and new in ("have", "has", "'ve") and next_ing(e):
            new += " been"
        for clitic, verb in (("'s", "was"), ("'s", "is"), ("'re", "are"), ("'re", "were")):
            if verb not in old.split(" "):
                new = new.replace(f"{clitic} {verb} ", f"{clitic} ")
        return {**e, "replacement": new}
    return [fix(e) for e in edits]


# "he/she/it don't" -> "doesn't" (the pronoun right before it; the writer's capitals and
# apostrophe kept: "dont" -> "doesnt"), and "I/you/we/they/he/she seen" -> "saw" unless have, has, had, having or a be form comes before the
# pronoun ("Have you seen", "Was he seen"; "I've seen" has no space before seen); "the man I seen" -> "the man I saw".
DONT = re.compile(r"(?<![\w'’])(?:he|she|it)[ \t]+(don(['’]?)t)(?![\w'’])", re.I)
SEEN = re.compile(r"(?<![\w'’])(?:i|you|we|they|he|she)[ \t]+(seen)(?![\w'’])", re.I)
SEEN_NOT = set("have has had having am is are was were be been being".split())


def verb_forms(text):
    """he/she/it + don't -> doesn't, a subject + seen -> saw (see above); not inside backticks."""
    def swap(t, m, right):  # m matched in t
        return m[0] if t[:m.start()].count("`") % 2 else m[0][:m.start(1) - m.start()] + keep_case(m[1], right)
    out = DONT.sub(lambda m: swap(text, m, f"doesn{m[2]}t"), text)
    prev = lambda m: (re.findall(r"[\w'’]+", out[:m.start()]) or [""])[-1].lower()
    return SEEN.sub(lambda m: m[0] if prev(m) in SEEN_NOT or prev(m)[-3:] in ("'ve", "’ve") or prev(m)[-2:] in ("'d", "’d") else swap(out, m, "saw"), out)


# ---------------------------------------------------------------------------------------------- gate (a): full sentence
LIST_ITEM = re.compile(r"\s*(?:[-*•–]|\d+[.)])\s")


def line_at(text, pos):
    """The line of text that holds position pos."""
    a, b = text.rfind("\n", 0, pos) + 1, text.find("\n", pos)
    return text[a:len(text) if b < 0 else b]


def reads_as_sentence(line):
    """Harper's paragraph test: a line of one sentence in which no comma-separated chunk is longer than 5 words is a label or list item."""
    if LIST_ITEM.match(line):
        return False
    body = line.strip()
    if re.search(r"[.!?][\"')\]]*\s+\S", body):  # more than one sentence
        return True
    return any(len(c.split()) > 5 for c in re.split(r"[,;:–—]|\s-\s", body))


# ---------------------------------------------------------------------------------------------- gate (b): a / an by sound
H_EITHER = ("histor", "hotel", "herb", "homage", "habitual", "heroic", "hysteri", "hereditary")  # pronounced or not
H_SILENT = ("hour", "honest", "honor", "honour", "heir")
YOO = ("uni", "unanim", "use", "usa", "usu", "uti", "ute", "uk", "ubiq", "ura", "uri", "uro", "usi", "uta", "eu", "ew", "one", "once", "uto", "ouij", "oaxa", "usb", "usc", "usd", "usp", "uss", "utc", "ufo", "uhf", "ucl", "url", "uv")  # a "y" or "w" sound
NOT_YOO = ("unin", "unim", "unid", "uniro", "onero", "euler", "ewok")
SPELLED = ("SUV", "HIV", "LED", "SOS", "SEO", "NYC", "MIT", "HOA", "FAA")  # said letter by letter, though they could be words
ONSETS = ("FL", "FR", "RH", "SC", "SH", "SK", "SL", "SM", "SN", "SP", "SQ", "SR", "ST", "SW")


def number_a_an(digits):
    """an 8, an 11, an 18 and an 18,000 ("18" is cut at the comma); 1100 and 1800 are said both ways."""
    if digits[0] == "8" or len(digits) != 4 and len(digits) % 3 == 2 and digits[:2] in ("11", "18"):
        return "an"
    return None if len(digits) == 4 and digits[:2] in ("11", "18") else "a"


def acronym_a_an(t):
    """By the name of the first letter ("an FBI agent", "a US company"); None when the letters could be read as a word ("SAT", "NATO")."""
    if t[0] in "AEIO":
        return None if len(t) > 2 and t.lower().startswith(YOO) else "an"
    if t[0] == "U":
        return "a" if len(t) < 6 else None
    if t[0] not in "FHLMNRSX":
        return "a"
    spelled = len(t) == 1 or t in SPELLED or t != "SQL" and not re.search("[AEIOUY]", t) or t[1] not in "AEIOUY" and not t.startswith(ONSETS)
    return "an" if spelled else None


def a_an(word):
    """"a" or "an" by the first sound of `word` (cut at the first non-alphanumeric character), or None when people say it both ways: "historic",
    "herb", 1800, or letters that may be read as a word ("SAT")."""
    m = re.match(r"[A-Za-z0-9]+", word)
    if not m:
        return None
    tok = m[0]
    if tok[0].isdigit():
        return number_a_an(re.match("[0-9]+", tok)[0])
    if len(tok) == 1 or tok.isupper() or tok[:2].isupper():  # "MRI", "MRIs", "MSc"
        return acronym_a_an(re.match("[A-Z0-9]+", tok.upper() if len(tok) == 1 else tok)[0])
    if tok[0].islower() and re.match("[A-Z0-9]", tok[1]):  # "iPhone", "mRNA", "f1"
        return acronym_a_an(tok[0].upper())
    w = tok.lower()
    if w[0] == "x" and w[1] not in "aeiouy":  # "xbox"
        return "an"
    if w.startswith(H_EITHER) or not re.match("[a-z]*[aeiouy]", w):  # "nth", "mr", "ssDNA"
        return None
    if w.startswith(H_SILENT):
        return "an"
    if w.startswith(YOO) and not w.startswith(NOT_YOO):
        return "a"
    return "an" if w[0] in "aeiou" else "a"


ARTICLE = re.compile(r"(?<![\w'’@#/.*(\[$<&+=–—-])([Aa]n?) [\"“'‘]?([A-Za-z0-9]+)(?=(.?))")
ROMAN = re.compile(r"(?i)[ivx]+[0-9]*$")


@lru_cache(maxsize=None)
def article_words():
    return {k: frozenset(v.split()) for k, v in phrases_json()["a-an"].items()}


def articles(text):
    """"a hour" -> "an hour", "an unique" -> "a unique" in the final text, where the sound is sure. Silent where the "a" may be a letter or a slip for "and"
    ("a and b", "option a", "cats an dogs"), before a word the dictionary lacks, and in a line of another language."""
    out, last, masked = "", 0, MASK.sub(lambda m: "\0" * len(m[0]), text)
    lists = article_words()
    for m in ARTICLE.finditer(masked):
        art, tok, nxt = m[1], m[2], m[3]
        low, before = tok.lower(), masked[:m.start()].rstrip(" ")
        want = a_an(tok)
        if want in (None, art.lower()) or ROMAN.match(tok) or low in lists["either"]:
            continue
        if nxt != "-" and (len(tok) == 1 or low in lists["before"]):
            continue
        prev = re.search(r"[A-Za-z]+$", before)
        if prev and prev[0].lower() in lists["after"] | (lists["slip"] if art == "an" else set()) or art[0] == "A" and (before and before[-1] not in ".!?:\n\"“" or tok[0].isupper() and not tok[-1].isupper()):
            continue
        if tok.isalpha() and tok[1:].islower() and (not spell.known(tok) or low.endswith("s") and len(tok) > 3 and spell.known(low[:-1])):  # a name nobody knows; "an dogs"
            continue
        line = text[text.rfind("\n", 0, m.start()) + 1:].split("\n")[0]
        if spell.foreign(line, None, APOS_FOREIGN_SHARE):
            continue
        out, last = out + text[last:m.start()] + art[0] + want[1:], m.end(1)
    return out + text[last:]


# ---------------------------------------------------------------------------------------------- gate (c): repeated words
CLOSED_CLASS = frozenset("""the a an this these those my your his her our their its to of in on at for with from by as into about than and or but
i you he she it we they""".split())  # determiners, prepositions, coordinating conjunctions, subject pronouns; never "that", "had", "so", "very"
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def repeated_dup(src, start, end):
    """The lowercase word of an adjacent pair of equal words in src that the span [start, end] touches, else None."""
    words = list(WORDS.finditer(src))
    for a, b in zip(words, words[1:]):
        if a[0].lower() == b[0].lower() and a.start() <= end and start <= b.end() and not src[a.end():b.start()].strip():
            return a[0].lower()
    return None


def drops_pair(src, e):
    """Gate (c)'s veto: the edit e removes BOTH copies of a repeated word that gate (c) holds back ("is is" -> ""): the model garbled the sentence."""
    s, t, new = e["start"], e["end"], e["replacement"]
    dup = repeated_dup(src, s, t)
    if not dup or dup in CLOSED_CLASS:
        return False
    low = lambda x: [w.lower() for w in WORDS.findall(x)]
    return low(src[s:t]).count(dup) >= 2 and dup not in low(new)


# ---------------------------------------------------------------------------------------------- gate (d): discourse markers
MARKER_WORDS = """however therefore moreover furthermore nevertheless nonetheless consequently meanwhile otherwise instead indeed additionally
similarly likewise nowadays besides notwithstanding finally firstly secondly thirdly lastly overall accordingly thus hence""".split() + [
    "for example", "for instance", "in addition", "on the other hand", "that said", "in fact", "as a result", "of course", "in conclusion",
    "in contrast", "in short", "in summary", "by contrast", "above all", "after all", "at the same time", "in other words", "to sum up"]
DISCOURSE = re.compile(r"(?:^|[.!?][\"')\]]*\s+)(" + "|".join(m.replace(" ", r"\s+") for m in sorted(MARKER_WORDS, key=len, reverse=True))
                       + r"),(\s*)([A-Za-z']+)?", re.I)
DETERMINERS = {"the", "a", "an", "his", "her", "this", "that", "these", "those", "my", "your", "our", "their", "its", "all", "some", "any", "no",
               "such", "what", "which", "each", "every", "both", "most"}
PREPOSITIONS = set("""in on at of for with by from to into over under about after before between through during without within among against across
since until upon off onto toward towards beside beyond despite per via""".split())
CONJUNCTIONS = {"and", "but", "or", "so", "yet", "nor", "if", "while", "although", "because", "whether"}
ADJ_ADV = set("""hard long big small little good bad well far often soon quickly slowly always never sometimes usually still even just only also
not very too so much many more less few better worse best worst high low old young new great""".split())
FINITE_VERBS = set("""is are was were be been am has have had do does did can could will would should may might must shall seems seem remains
remain becomes become looks look gets get goes go comes come makes make takes take says say""".split())  # a closed list: verb_bases() holds "people", "plan", "dog"
LY_NOUNS = {"family", "july", "italy", "supply", "reply", "assembly", "butterfly", "anomaly", "monopoly", "ally", "belly", "jelly", "bully"}


def comma_bad_after(marker, nxt):
    """Harper's part-of-speech test after a discourse marker: no comma when the next word is an adjective, adverb, adposition, coordinating
    conjunction or verb ("However hard he tried"). "Besides" and "notwithstanding" before a determiner are prepositions."""
    n = (nxt or "").lower()
    if not n:
        return False
    if marker.lower() in ("besides", "notwithstanding") and n in DETERMINERS:
        return True
    if n in DETERMINERS:
        return False
    if " " in marker.strip():  # A multi-word marker ("For example, many people") is a whole phrase: it never modifies the next word
        return n in PREPOSITIONS or n in CONJUNCTIONS or n in FINITE_VERBS
    return (n in PREPOSITIONS or n in CONJUNCTIONS or n in ADJ_ADV or n in FINITE_VERBS
            or n.endswith("ly") and len(n) > 4 and n not in LY_NOUNS)


# ---------------------------------------------------------------------------------------------- the edit gate
def edit_gated(src, e):
    """True when one of the gates (b) (c) (d) says this edit {start, end, replacement} of the sentence src is held back."""
    s, t, new = e["start"], e["end"], e["replacement"]
    old = src[s:t]
    if RULES["gate_an"] and old.strip().lower() in ("a", "an") and new.strip().lower() in ("a", "an") and old.strip().lower() != new.strip().lower():
        nxt = re.match(r"\s*([A-Za-z0-9][^\s]*)", src[t:])
        if nxt and a_an(nxt[1]) != new.strip().lower():
            return True
    if RULES["gate_repeat"] and len(WORDS.findall(new)) < len(WORDS.findall(old)):
        dup = repeated_dup(src, s, t)
        if dup and dup not in CLOSED_CLASS:
            return True
    if RULES["gate_comma"] and new.count(",") > old.count(","):
        full = src[:s] + new + src[t:]
        for m in DISCOURSE.finditer(full):
            pos = m.end(1)
            if s <= pos < s + max(len(new), 1) and comma_bad_after(re.sub(r"\s+", " ", m[1]), m[3]):
                return True
    return False


# ---------------------------------------------------------------------------------------------- semi, split, too (edits inside merge)
CONTRACTION_TAIL = r"(?:s|t|m|re|ve|ll|d)"
SEMI = re.compile(rf"(?<![\w'’@#/.-])([A-Za-z]+);({CONTRACTION_TAIL})(?![\w;'’@/-])", re.I)
SPLIT_WEB_MAX = 5  # web count above which an unknown piece of a split word is taken as a real word
SPLIT_WORD = re.compile(r"(?<![\w'’@#/.-])[A-Za-z]+(?:['’][A-Za-z]+)?(?![\w'’@/-])")


# The engine turned "im" into "Im" (a capitalization edit). The apostrophe is the
# fix, so it is a pre edit (before the spelling layer, over the models' and CAP1's edits of the same word). Sure forms need no context; "cant",
# "wont", "id" and "ill" are also real words, so each needs its context (else silent). Not here: well, were, shell, hell, its (other rules).
SURE_CONTRACTIONS = {"im": "I'm", "ive": "I've", "dont": "don't", "doesnt": "doesn't", "didnt": "didn't", "isnt": "isn't", "wasnt": "wasn't",
                     "arent": "aren't", "werent": "weren't", "couldnt": "couldn't", "shouldnt": "shouldn't", "wouldnt": "wouldn't",
                     "havent": "haven't", "hasnt": "hasn't", "hadnt": "hadn't", "youre": "you're", "theyre": "they're", "thats": "that's",
                     "whats": "what's", "youve": "you've", "weve": "we've", "theyve": "they've",
                     # Misspelled negatives become the negative (Thorough made "dosent" "does")
                     "dosent": "doesn't", "dosnt": "doesn't", "doesent": "doesn't", "didint": "didn't", "dident": "didn't", "havnt": "haven't",
                     "arnt": "aren't", "wernt": "weren't", "dnt": "don't"}
CONTEXT_CONTRACTIONS = {"cant": "can't", "wont": "won't", "id": "I'd", "ill": "I'll"}
APOS_FOREIGN_SHARE = 0.4  # tuned: German 4 of 9 words unknown (silent), casual-real-dev row 2465 "I dont fw his helm" among slang 3 of 11 (fixed)
CONTRACTION_WORD = re.compile(r"(?<![\w@#/\\.'’-])[A-Za-z]+(?![\w'’/\\@-])")  # not a piece of a path (/ or \)
TITLE_BEFORE = re.compile(r"(?<![A-Za-z])(?:Mr|Mrs|Ms|Dr|Prof)\.?[ \t]+$")  # "Mr. Im", "Dr Ive": a name
BE_FORMS = {"is", "was", "are", "were", "be", "been", "being", "am"}
NOT_BEFORE_CANT = DETERMINERS | PREPOSITIONS | BE_FORMS | {"as", "such", "what", "political", "religious", "empty", "pious", "mere", "sheer", "pure", "pompous",
                                                          "hypocritical", "sanctimonious", "moral", "cant", "wont"}  # "the cant of", "his wont", "as is her wont"
CANT_NEXT_EXTRA = {"even", "i", "you", "he", "she", "it", "we", "they"}  # "I cant even", "why cant you"
CLAUSE_BEFORE = set("""and but so because if when then or yet while though although since cause cuz well yeah ok okay oh honestly anyway also now maybe perhaps
think hope guess bet say said sure suppose promise reckon thought""".split())  # "I think ill go", "ok. id rather stay"
NEXT_ID = set("""like love rather better prefer hate appreciate suggest recommend say argue guess imagine bet have be never always probably definitely want need
go think assume expect hope ask""".split())
NEXT_ILL = set("""be go see do have get take try let make tell call send give show find check say come meet just never always probably definitely also still wait
bring need keep think look ask text pay buy answer help stop leave write read remember handle fix pick grab order manage start share add post update miss
lose win sleep""".split())


def is_name_after(before):
    """A Capitalized word that follows `before` is part of a name: `before` ends in a title (Mr, Mrs, Ms, Dr, Prof), or in a Capitalized word (not "I") that
    is mid-sentence ("Anna Ive") or no dictionary word at a sentence start ("Jony Ive"). After a lowercase word ("yeah Im"), a stop or a dictionary word
    at a sentence start ("Thanks Im done", "Hi Im Bob") it is not."""
    from nitpicky_model.spell import known
    if TITLE_BEFORE.search(before):
        return True
    m = re.search(r"([A-Za-z][A-Za-z']*)[ \t]+$", before)
    if not m or not (m[1][:1].isupper() and m[1][1:].islower()):
        return False
    t = before[:m.start()].rstrip().rstrip("\"'“‘(")
    start = not t or "\n" in before[len(before[:m.start()].rstrip()):m.start()] or t[-1] in ".!?"
    return not start or not known(m[1])


def contraction_edits(masked):
    """Edits for the switch contractions_missing_apostrophe over the masked sentence (see above). The first letter keeps its case; "I" is always a capital
    here. pre_edits never calls this for a text with no capital letter anywhere (all-lowercase text is the writer's style: "im sorry" stays)."""
    from nitpicky_eval.easy_merge import verb_bases
    vb = verb_bases()
    out = []
    for m in CONTRACTION_WORD.finditer(masked):
        word = m[0]
        lw = word.lower()
        fix = SURE_CONTRACTIONS.get(lw) or CONTEXT_CONTRACTIONS.get(lw)
        if not fix or word.isupper() and len(word) > 1 or re.match(r"\.[A-Za-z]", masked[m.end():m.end() + 2]):
            continue
        before, after = masked[:m.start()], masked[m.end():]
        nxt = re.match(r"[ \t]+([A-Za-z']+)", after)
        nw = nxt[1] if nxt else ""
        if word[0].isupper() and lw in SURE_CONTRACTIONS and is_name_after(before):  # "Mr. Im", "Jony Ive"; casual "yeah Im" is not
            continue
        if lw == "im" and (re.match(r"\s*[=(\[]", after) or nw[:1].isupper() and nw != "I"):  # "im = Image.open(x)", "Im Wald"
            continue
        if lw in CONTEXT_CONTRACTIONS:
            t = before.rstrip().rstrip("\"'“‘(")
            start = not t or "\n" in before[len(before.rstrip()):] or t[-1] in ".!?"
            prev = "" if start else (re.findall(r"[A-Za-z']+", before) or [""])[-1].lower()
            if word[0].isupper() and not start:  # a name in mid-sentence ("Ill Bethencourt")
                continue
            if lw in ("cant", "wont"):
                ok = (start or prev not in NOT_BEFORE_CANT) and (nw.lower() in vb.get(nw.lower(), ()) or nw.lower() in CANT_NEXT_EXTRA)
            else:
                ok = (start or prev in CLAUSE_BEFORE) and nw.lower() in (NEXT_ID if lw == "id" else NEXT_ILL)
            if not ok:
                continue
        if fix[0] != "I" and word[0].isupper():
            fix = fix[0].upper() + fix[1:]
        out.append({"start": m.start(), "end": m.end(), "replacement": fix, "rule": "contractions-missing-apostrophe"})
    return out


# A misspelled negative ("did'nt", "doens't", "didnot"; edits.misspelled_negative). Models read it as its verb ("did"), so it is a pre edit.
# not the end of a split word ("shoul dn't": the split rule's)
NEGATIVE_WORD = re.compile(r"(?<![\w@#/\\.'’-])(?<![HhCcWw]oul )[A-Za-z]+(?:['’][A-Za-z]+)*['’]?(?![\w'’/\\@-]|\.\w)")
OPEN_QUOTE = re.compile(r"(?<!\w)['‘](?=\w)")
ENDS_NEGATIVE = re.compile(r"(?:n['’]t|\bnot|cannot)$", re.I)
ONE_NEGATIVE = re.compile(r"[A-Za-z]+n['’]t$", re.I)


def negative_edits(masked):
    """Edits for misspelled negatives over the masked sentence. A mark at the word's end is a closing quote when one is open before it. Also in all-lowercase text:
    a slip is no style."""
    from nitpicky_model.edits import misspelled_negative
    out = []
    for m in NEGATIVE_WORD.finditer(masked):
        word = m[0]
        fix = misspelled_negative(word)
        if not fix or word[-1] in "'’" and OPEN_QUOTE.search(masked[:m.start()]):
            continue
        fix = fix.upper() if word.isupper() else fix[0].upper() + fix[1:] if word[0].isupper() else fix
        out.append({"start": m.start(), "end": m.end(), "replacement": fix.replace("'", "’") if "’" in word else fix, "rule": "contractions-missing-apostrophe"})
    return out


# The table phrases.json, {rule: [[wrong, right, conditions]]}; twins in rules-new.js (phraseEdits) and rules_new.rs (phrase_edits). Conditions, each a
# list of words: next / prev (one of them must stand there), not_next / not_prev, never (nowhere in the sentence). A mark between the words stands for
# the neighbour; "^" is the sentence's start, "$" its end.
PHRASE_WORD = re.compile(r"(?<![\w@#/\\.'’-])[A-Za-z0-9]+(?:['’][A-Za-z]+)*(?![\w'’/\\@-]|\.\w)")
SMALL_I = re.compile(r"(?<![\w'’@#/.-])i(?![\w@#/.-])")


@lru_cache(None)
def phrases_json():
    return json.loads((Path(__file__).resolve().parents[1] / "shared" / "phrases.json").read_text(encoding="utf-8"))


@lru_cache(None)
def phrase_table():
    table, lists = {}, phrases_json()
    for rule in ("phrases", "name-capitals"):
        for wrong, right, cond in lists[rule]:
            table.setdefault(wrong.split()[0], []).append((wrong.split(), right, {k: set(v.split()) for k, v in cond.items()}, rule))
    for name in lists["names"].split(", "):
        table.setdefault(name.lower().split()[0], []).append((name.lower().split(), name, {}, "phrases"))
    for name in lists["recase"].split(", "):
        table.setdefault(name.lower(), []).append(([name.lower()], name, {}, "recase"))
    for rows in table.values():
        rows.sort(key=lambda r: -len(r[0]))  # "visual studio code" before "visual studio"
    return table


def phrase_edits(src, caps=True, others=()):
    """Edits {start, end, replacement, rule} for the switches phrases and name_capitals over the sentence src. A phrase keeps its first letter's capital, or takes the one an edit
    of `others` gives the same place. A row that only gives capitals ("new zealand") is for text that uses them (caps) and has no small "i"."""
    if not (RULES["phrases"] or RULES["name_capitals"]) or len(CODE_TOKEN.findall(src)) >= 2:
        return []
    masked = MASK.sub(lambda m: "\0" * len(m[0]), src)
    capitals = caps and not SMALL_I.search(masked)
    words = [(m[0].lower().replace("’", "'"), m.start(), m.end()) for m in PHRASE_WORD.finditer(masked)]
    out, end = [], 0
    for i, (w, s, _) in enumerate(words):
        for wrong, right, cond, rule in phrase_table().get(w, ()) if s >= end else ():
            got = words[i:i + len(wrong)]
            if not RULES["name_capitals" if rule == "name-capitals" else "phrases"] or rule != "recase" and not capitals and right.lower() == " ".join(wrong) or [g[0] for g in got] != wrong or any(
                    masked[a[2]:b[1]].strip(" \t") for a, b in zip(got, got[1:])):
                continue
            e, after = got[-1][2], words[i + len(wrong)] if i + len(wrong) < len(words) else None
            if rule == "name-capitals" and not masked[s:e].islower() or rule != "name-capitals" and e - s > 1 and masked[s:e].isupper() or rule == "recase" and (masked[s:e].islower() or right.isupper() and not masked[s + 1:e].islower()):
                continue
            gap = masked[words[i - 1][2] if i else 0:s].strip()
            prev = gap[-1] if gap else words[i - 1][0] if i else "^"
            gap = masked[e:after[1] if after else len(masked)].strip()
            nxt = gap[0] if gap else after[0] if after else "$"
            if ("next" in cond and nxt not in cond["next"] or "prev" in cond and prev not in cond["prev"] or nxt in cond.get("not_next", ())
                    or prev in cond.get("not_prev", ()) or any(x[0] in cond.get("never", ()) for x in words)):
                continue
            if rule == "phrases" and len(wrong) == 1 and right[0].islower() and (src[s].isupper() and i and not masked[words[i - 1][2]:s].strip() or re.search("[a-z][A-Z]", src[s:e])):
                continue  # a capital after another word or inside it: a name ("a Trane furnace", "inFront")
            if len(wrong) == 2 and right == "".join(wrong) and src[got[1][1]].isupper():
                continue  # "Watch Dogs", "Mail Boxes Etc": a name, not a word in two pieces
            if rule == "recase":  # "Iphone", "Pdf": one capital is there, but not where the name has it
                rule = "phrases"
            elif re.match("[a-z]+[A-Z]", right):
                pass  # "iPhone" and "macOS" stay so at the start of a sentence
            elif src[s].isupper() or any(o["start"] == s and o["replacement"][:1].isupper() for o in others):
                right = right[0].upper() + right[1:]
            elif not caps and right[0] == "I" and wrong[0][0] == "i":  # in all-lowercase text the writer's "i" stays
                right = "i" + right[1:]
            if "’" in src[s:e]:
                right = right.replace("'", "’")
            if right == src[s:e]:
                continue  # "on Hugging Face" has its capitals
            if right.lower() == src[s:e].lower() and any(o["start"] <= s and e <= o["end"] and o["end"] - o["start"] > e - s and right in o["replacement"] for o in others):
                continue  # "contributor of netflix" -> "to Netflix": that edit has the capitals too
            out.append({"start": s, "end": e, "replacement": right, "rule": rule})
            end = e
            break
    return sorted(out + [e for e in pattern_edits(src, masked) if not any(e["start"] < o["end"] and o["start"] < e["end"] for o in out)], key=lambda e: e["start"]) if RULES["phrases"] else out


# phrases.json's "patterns": {"words": {NAME: "a|b"}, "keep": [pattern], "rows": [[pattern, replacement, example, the example fixed]]}. "~" is the edge of a word (letters,
# digits, "'" and "-"), {NAME} one of the lists, $1 a group; case doesn't matter. Twins: patternEdits (rules-new.js), pattern_edits (rules_new.rs).
EDGE = r"(?:(?<![\w'-])(?=[\w'-])|(?<=[\w'-])(?![\w'-]))"


def key_words(pattern):
    """Words of which one stands in every sentence the pattern fits (one of its plain words, or a group of them), the rarest-looking choice; None when it has no such part."""
    best, i, edge = None, 0, False
    cost = lambda ws: sum({1: 40, 2: 40, 3: 12, 4: 4}.get(len(w), 1) for w in ws)
    ends = lambda k: re.match(r"~| (?![?*{])|\(\?= \*\[\.", pattern[k:])  # a word is whole here
    while i < len(pattern):
        look, group, word = (re.compile(p).match(pattern, i) for p in (r"\(\?<?[=!]", r"\((?:\?:)?", r"[A-Za-z0-9'-]+"))
        ws = None
        if group:
            depth, j = 0, i
            while depth or j == i:
                skip = re.compile(r"\[[^\]]*\]").match(pattern, j)
                depth += {"(": 1, ")": -1}.get(pattern[j], 0)
                j = skip.end() if skip else j + 1
            if look:
                edge, i = edge or pattern[i:j] == "(?<=^)", j
                continue
            ws = pattern[group.end():j - 1].split("|")
            ws = ws if all(re.fullmatch(r"[A-Za-z0-9'-]+(?: [A-Za-z0-9' -]+)?", w) for w in ws) else None
        elif word:
            ws, j = [word[0]], word.end()
        elif pattern[i] == "|":
            return None
        elif pattern[i] == "[":
            edge, i = False, pattern.index("]", i) + 1
            continue
        else:
            edge, i = pattern[i] in "~^" or bool(re.match(" (?![?*{])", pattern[i:])), i + 1
            continue
        if ws and edge and ends(j):
            ws = [w.split(" ")[0].lower() for w in ws]
            best = ws if best is None or cost(ws) < cost(best) else best
        edge, i = False, j
    return best


@lru_cache(None)
def pattern_keys():
    """{word: [the rows that need it]}, and the rows without such a word."""
    by, always, table = {}, [], phrases_json()["patterns"]
    for i, (pattern, *_) in enumerate(table["rows"]):
        ws = key_words(re.sub(r"\{([A-Z]+)\}", lambda m: table["words"][m[1]], pattern))
        for w in dict.fromkeys(ws or ()):
            by.setdefault(w, []).append(i)
        if ws is None:
            always.append(i)
    return by, always


@lru_cache(None)
def patterns():
    table = phrases_json()["patterns"]
    full = lambda p: re.sub(r"\{([A-Z]+)\}", lambda m: table["words"][m[1]], p).replace("~", EDGE)
    return [(re.compile(full(p), re.I), right) for p, right, *_ in table["rows"]], [re.compile(full(p), re.I) for p in table["keep"]], re.compile(full(table["be"]), re.I), re.compile(full(table["be-before"]), re.I)


def pattern_edits(src, masked):
    """The table's patterns over the sentence src: each edit without the words it leaves as they are. The first pattern that fits a place has it."""
    out, text = [], masked.replace("’", "'")
    by, always = pattern_keys()
    for i in sorted({*always, *(i for w in set(re.findall(r"[\w'-]+", text.lower())) for i in by.get(w, ()))}):
        pattern, right = patterns()[0][i]
        for m in pattern.finditer(text):
            old = src[m.start():m.end()]
            if "\0" in m[0] or len(old) > 1 and old.isupper():
                continue
            new = re.sub(r"\$(\d)", lambda g: src[m.start(int(g[1])):m.end(int(g[1]))] if m[int(g[1])] else "", right)
            if old[0].isupper():
                new = new[0].upper() + new[1:]
            if "’" in old:
                new = new.replace("'", "’")
            a, b, start = old.split(" "), new.split(" "), m.start()
            while len(a) > 1 and len(b) > 1 and a[0] == b[0]:
                start += len(a.pop(0)) + 1
                b.pop(0)
            while len(a) > 1 and len(b) > 1 and a[-1] == b[-1]:
                a.pop()
                b.pop()
            e = {"start": start, "end": start + len(" ".join(a)), "replacement": " ".join(b), "rule": "phrases"}
            if a != b and not any(e["start"] < o["end"] and o["start"] < e["end"] for o in out):
                out.append(e)
    return out


MARK_JOINED = re.compile(r"(?:^|\S)[.!?]\w")
BE_WORD = re.compile(r"(?:\b(?:is|are|was|were|am|be|been)\b|'(?:s|re|m)\b)", re.I)


def held(src, e):
    """No edit changes what a "keep" pattern finds (its group 1, if it has one): "iff", "effect change". Nor does one join a word to a mark that
    opens the next one: "in .NET" -> "in.NET". Nor does one leave a sentence without its "is": "My feet are cold" -> "My feet cold", nor
    takes the capital from its first word."""
    text, (s, t) = src.replace("’", "'"), (e["start"], e["end"])
    if any(s < m.end(m.re.groups) and m.start(m.re.groups) < t for p in patterns()[1] for m in p.finditer(text)):
        return True
    if s == 0 and src[:1].isupper() and e["replacement"] == src[:t].lower() and t > 1:
        return True
    _, _, be, be_before = patterns()
    if len(e["replacement"].split()) < len(src[s:t].split()) and not BE_WORD.search(e["replacement"].replace("’", "'")) and any(s <= m.start(1) and m.end(1) <= t <= m.end(1) + 1 and not be_before.search(text[:m.start(1)]) for m in be.finditer(text)):
        return True
    after, before = src[t:t + 2], src[s - 1:s] if s else " "
    return bool(re.search(r"\s[.!?]\w", src[s:t] + after) and MARK_JOINED.search(before + e["replacement"] + after))


NEXT_BE = re.compile(r"\s*(?:always|often|never|usually|sometimes|rarely|still|also|really|just|already|both|all) (?:is|are|was|were)\b", re.I)


def echoes(src, e, fixes):
    """A model's edit beside a table fix that only adds the fix's own words ("receipt incase" -> "receipt in" + "in case") or only takes the "has" or
    "is" before it away ("has broke" -> "" + "broken", "is always complain" -> "always" + "complaining"). Nor may it only add an "is" when the next one is
    a word away ("She is always is late"), "a" before the fix's plural ("a high standards"), or "it" before the thing the fix moves there ("like it this song")."""
    words = lambda s: re.findall(r"[a-z']+", s.lower())
    new = words(e["replacement"])
    for w in words(src[e["start"]:e["end"]]):
        if w in new:
            new.remove(w)
    if not e["replacement"].strip() and src[e["start"]:e["end"]].strip().lower() in ("has", "have", "had", "am", "is", "are", "was", "were") and any(
            e["end"] <= f["start"] and len(src[e["end"]:f["start"]].split()) <= 1 for f in fixes):
        return True
    if len(new) == 1 and len(words(e["replacement"])) == len(words(src[e["start"]:e["end"]])) + 1:
        if new[0] in ("is", "are", "was", "were") and NEXT_BE.match(src[e["end"]:]):
            return True
        near = [f for f in fixes if 0 <= f["start"] - e["end"] and len(src[e["end"]:f["start"]].split()) <= 1]
        if new[0] in ("a", "an") and any(f["replacement"].endswith("s") for f in near) or new[0] == "it" and any(f["start"] - e["end"] <= 1 for f in near):
            return True
    return bool(new) and any((0 <= f["start"] - e["end"] <= 1 or 0 <= e["start"] - f["end"] <= 1) and set(new) <= set(words(f["replacement"])) for f in fixes)


def fold_contractions(src, pre, *lists):
    """Before the pre edits win over the models' edits: a contraction fix inside a LARGER edit of a model or the spelling layer ("disappeared thats" ->
    "disappeared. Thats", a stop and a capital) goes into that edit's replacement instead of throwing the edit away. Returns (pre, *lists) with the
    folded pre edits gone from pre. A fix over exactly the same span stays a pre edit (it wins), unless both are negations ("dont" -> "doesn't": the
    model restored the n't and fixed the agreement too, which is better; "ill" -> "you'll" is not, the fix wins); an edit that rewrote the word to something else
    keeps its replacement and the fix is dropped (silent when unsure)."""
    from nitpicky_model.edits import misspelled_negative
    # a model that reads "wouldnot" as no word adds one of its own beside it ("did but wouldnot"): such an edit, touching the slip, goes
    slips = [p for p in pre if p.get("rule") == "contractions-missing-apostrophe" and misspelled_negative(src[p["start"]:p["end"]])]
    beside = lambda e, p: (0 <= p["start"] - e["end"] <= 1 or 0 <= e["start"] - p["end"] <= 1) and len(e["replacement"].split()) > len(src[e["start"]:e["end"]].split())
    lists = [[e for e in x if not any(beside(e, p) for p in slips)] for x in lists]
    keep = []
    for p in pre:
        if p.get("rule") != "contractions-missing-apostrophe":
            keep.append(p)
            continue
        hits = [(x, i) for x in lists for i, e in enumerate(x) if e["start"] < p["end"] and p["start"] < e["end"] or e["start"] == p["start"]]
        same = [x[i] for x, i in hits if x[i]["start"] == p["start"] and x[i]["end"] == p["end"]]
        if same:
            if not (ENDS_NEGATIVE.search(p["replacement"]) and any(ONE_NEGATIVE.match(e["replacement"]) for e in same)):
                keep.append(p)
            continue
        if not hits:
            keep.append(p)
            continue
        if len(hits) > 1 or not all(x[i]["start"] <= p["start"] and p["end"] <= x[i]["end"] for x, i in hits):
            keep.append(p)  # several edits or a partial overlap: the apostrophe edit wins, as for a same-span edit
            continue
        if ENDS_NEGATIVE.search(p["replacement"]) and not re.search(r"n['’]t\b|\b(?:can)?not\b", hits[0][0][hits[0][1]]["replacement"], re.I):
            keep.append(p)  # the meaning guard: the edit dropped the negation the fix restores ("still dosent" -> "still does"), the fix wins
            continue
        x, i = hits[0]
        e = x[i]
        old = src[p["start"]:p["end"]]
        word = lambda w: re.compile(rf"(?<![\w'’]){re.escape(w)}(?![\w'’])", re.I)
        fixed = p["replacement"]
        if len(word(old).findall(src[e["start"]:e["end"]])) == 1 and len(word(old).findall(e["replacement"])) == 1:
            m = word(old).search(e["replacement"])
            right = fixed if fixed[0] == "I" or not m[0][:1].isupper() else fixed[0].upper() + fixed[1:]
            x[i] = {**e, "replacement": e["replacement"][:m.start()] + right + e["replacement"][m.end():]}
        # else: the edit already has the contraction, or rewrote the word: its replacement stays, the fix is dropped
    return (keep, *lists)


def keep_model_capital(src, pre, others):
    """The pre edits of contractions_missing_apostrophe, each taking a capital a model edit (or the spelling layer) of exactly the same word gave it
    ("dont" -> "Dont" at a sentence start gives "Don't"); the apostrophe edit wins, the capital stays."""
    def cap(p):
        old = src[p["start"]:p["end"]]
        if p.get("rule") == "contractions-missing-apostrophe" and p["replacement"][:1].islower() and any(
                o["start"] == p["start"] and o["end"] == p["end"] and o["replacement"][:1].isupper() and o["replacement"].lower() == old.lower() for o in others):
            return {**p, "replacement": p["replacement"][:1].upper() + p["replacement"][1:]}
        return p
    return [cap(p) for p in pre]


def letter_runs(text):
    """The runs of letters (Unicode category L, as rules-new.js's /\\p{L}+/): a number sign or unit (No: 1/2, km squared) ends a word and is not one."""
    return "".join(c if unicodedata.category(c)[0] == "L" else " " for c in text).split()


# "of" for "off" after a verb that takes "off" ("kill of another" -> "kill off another"). A pre edit, so it wins over
# a model that drops the "of". A base form needs a subject, an auxiliary, "to" or "please" before it, or starts the sentence ("Turn of the TV"); a past
# or third-person form only needs no determiner before it ("the call of", "a set of" are nouns); "take" only before a possessive ("take of your shoes",
# never "the photos he took of the kids"); the word after "of" opens a noun phrase.
OFF_BASE = set("kill turn switch pay show call cut shut put kick finish cool doze nod wipe ward fend brush shake rip tear peel seal run get fall jump lay drop "
               "set log take".split())
OFF_INFLECTED = set("kills killed turns turned switches switched pays paid shows showed calls called cuts shuts puts kicks kicked finishes finished cools "
                    "cooled dozes dozed nods nodded wipes wiped wards warded fends fended brushes brushed shakes shook rips ripped tears tore peels peeled "
                    "seals sealed runs ran gets got falls fell jumps jumped lays laid drops dropped sets logs logged".split())
OFF_BEFORE = set("i you he she we they it do does did don't doesn't didn't dont will would can could shall should may might must won't can't couldn't "
                 "wouldn't shouldn't i'll you'll we'll they'll he'll she'll to please and then just never always not".split())
OFF_NEXT = set("the a an my your his her its our their this that these those another some all it them him me us everything everyone".split())
OF_OFF = re.compile(r"(?<![\w'’-])([A-Za-z]+)[ \t]+(of)(?=[ \t]+([A-Za-z]+)(?![\w'’-]))")


def of_off_edits(masked):
    """Edits for "of" -> "off" over the masked sentence (see above)."""
    out = []
    for m in OF_OFF.finditer(masked):
        verb, nxt = m[1].lower(), m[3].lower()
        if nxt not in OFF_NEXT or verb == "take" and nxt not in ("my", "your", "his", "her", "our", "their"):
            continue
        before = masked[:m.start()]
        prev = (re.findall(r"[A-Za-z']+", before) or [""])[-1].lower()
        start = not re.search(r"[A-Za-z0-9]", before) or before.rstrip()[-1:] in (".", "!", "?")
        if verb in OFF_BASE and (start or prev in OFF_BEFORE) or verb in OFF_INFLECTED and not start and prev not in DETERMINERS:
            out.append({"start": m.start(2), "end": m.end(2), "replacement": "off", "rule": "too"})
    return out


# Switch soundalike (merge adds it where nothing else edits): "who's" before a word and a be verb is
# "whose" ("Who's car is this?": "who is car is" is no sentence). Not before a word that follows "who's" itself ("there", "ready", "been", an -ing,
# -ed or -ly word).
WHOSE = re.compile(r"(?<![\w'’])([Ww])ho['’]s[ \t]+([a-z]+)[ \t]+(?:is|was|are|were)(?![\w'’])")
WHOSE_NOT = set("there here next that this it in out up down on off ready right wrong not never also still really just always even only been being "
                "the a an to so very too now then back home first last online inside outside over away around all".split())


def whose_edits(src):
    """Edits for "who's" -> "whose" in src (see above)."""
    return [{"start": m.start(), "end": m.start() + 5, "replacement": m[1] + "hose", "rule": "soundalike"} for m in WHOSE.finditer(src)
            if m[2] not in WHOSE_NOT and not (len(m[2]) > 4 and m[2].endswith(("ing", "ed", "ly")))]


SPACE_TOKEN = re.compile(r"[\w'’@#/.-]+")
# "thats how", "wont he": the apostrophe rules' words
NO_APOSTROPHE = set("thats whats hes shes lets wheres theres whos heres hows dont cant wont didnt doesnt isnt arent wasnt werent havent hasnt hadnt couldnt wouldnt shouldnt aint im ive id youre youve youll youd theyre theyve theyll theyd weve".split())
SPACE_RARE = 20  # web count up to which a dictionary word beside a moved space counts as a slip ("eon", "orts")
SPACE_SLIP = 0.2, 20  # how much oftener two words are seen together for a wrong letter to be likelier than a moved space, after a word and after a lone letter ("i nevery")


def space_edits(m):
    """A space typed one letter early or late ("th eworld", "lookf or", "o fmy"): two words the dictionary has, seen together, where the typed ones aren't."""
    from nitpicky_model.spell import known
    uni, pairs, short = spell.counts(), spell.pairs(), spell.IN_LIST["short_words"]
    count, pair = (lambda w: uni.get(w, 0)), (lambda a, b: pairs.get(f"{a} {b}", 0))
    half = lambda w: known(w) and (len(w) > 2 or w in short)
    toks, out, last = [(t[0], t.start(), t.end()) for t in SPACE_TOKEN.finditer(m)], [], 0
    for k in range(len(toks) - 1):
        (a, start, end), (b, nxt, _) = toks[k], toks[k + 1]
        b = b.rstrip(".")
        b = b.lower() if re.fullmatch("[a-z]I", b) else b  # "an dI"
        if start < last or m[end:nxt] != " " or not re.fullmatch(r"[A-Za-z][a-z]*", a) or not re.fullmatch(r"[a-z]+", b):
            continue
        stop, la = nxt + len(b), a.lower()
        before = toks[k - 1][0].lower() if k and m[toks[k - 1][2]:start] == " " else ""
        after = toks[k + 2][0].lower().rstrip(".") if k + 2 < len(toks) and m[stop:toks[k + 2][1]] == " " else ""
        beside, old = (lambda p, q: math.log(pair(before, p) + 1) + math.log(pair(q, after) + 1)), pair(la, b)
        best = None
        for x, y in ((la[:-1], la[-1] + b), (la + b[0], b[1:])):
            if not x or not y or not half(x) or not half(y):
                continue
            n, context = pair(x, y), beside(x, y) - beside(la, b)
            v = math.log(n + 1) + context
            if best is None or v > best[0]:
                best = v, x, y, n, context
        if not best:
            continue
        _, x, y, n, context = best
        two = (la, b)
        junk, low = [w for w in two if not half(w) or count(w) <= SPACE_RARE], min(count(x), count(y))
        # a commoner word than the two is meant as it stands ("choosen one"), unless they are often seen together
        meant = n < (10 if any(count(w) <= 0 for w in junk) else 30) and any(len(w) > 1 and known(w) and count(w) > low for w in two)
        turned = any(len(w) == 2 and not half(w) and half(other) and w[::-1] in short for w, other in (two, two[::-1]))  # "what time si it": two letters the other way round
        # "Ther are" is "There are", not "The rare": one letter mends the word better
        near = lambda w: [x for x in spell.lexicon_near(w, 1) if x[0] == w[0]]
        slip = known(la) != known(b) and spell.listed_fix(b if known(la) else la) or SPACE_SLIP[len(la) == 1] * n < max([pair(x, b) for x in near(la)] if not known(la) and known(b) else [pair(la, x) for x in near(b)] if known(la) and not known(b) else [], default=0)
        if la == b or meant or turned or slip or NO_APOSTROPHE & set(two):
            continue
        if la == "i":  # "I tought" is no "It ought"
            moved = n >= 200 and old <= 0
        elif la == "a":
            moved = n >= 100 and old <= 0
        elif junk:
            moved = ((n >= 3 or len(junk) == 2 and low >= 20 or low >= 500 and context >= 0)
                     and (n >= 20 or all(len(w) < 3 or count(w) * 20 <= low for w in junk)) and n >= old and (n >= 30 or context >= -3))
        else:
            moved = n >= 100 and old * 50 <= n and context >= 5
        if moved:
            i = lambda w: "I" if w == "i" else w
            out.append({"start": start, "end": stop, "replacement": f"{x[0].upper() + x[1:] if a[0].isupper() else i(x)} {i(y)}", "rule": "split"})
            last = stop
    return out


def pre_edits(src, caps=True):
    """Edits {start, end, replacement} for the switches semi, split and contractions_missing_apostrophe, over the sentence src (merge puts them before the spelling layer).
    caps: the text has a capital letter somewhere (the lower guard's test). The apostrophe rule is silent in all-lowercase text: that is the writer's style (try 2).
    The apostrophe rule is also silent in a sentence that reads as another language (spell.foreign with a share of APOS_FOREIGN_SHARE: stricter than the layers'
    quarter, so slang with a few unknown words, "I dont fw his helm", keeps its fix)."""
    from nitpicky_model.spell import known
    from nitpicky_eval.easy_merge import FIX_CONTRACTIONS  # the older toggle "contractions" (Customize rules) is this rule's parent: off there, off here
    apostrophe = RULES["contractions_missing_apostrophe"] and caps and FIX_CONTRACTIONS
    # another language ("Wir sehen uns im nächsten Jahr"): silent; so is a word with letters outside ASCII that the dictionary lacks ("Ich bin im schönen Garten")
    if apostrophe and (spell.foreign(src, None, APOS_FOREIGN_SHARE) or any(not w.isascii() and not known(w) for w in letter_runs(src))):
        apostrophe = False
    negatives = RULES["contractions_missing_apostrophe"] and FIX_CONTRACTIONS
    if not (RULES["semi"] or RULES["split"] or RULES["too"] or RULES["overreg"] or apostrophe or negatives) or len(CODE_TOKEN.findall(src)) >= 2:
        return []
    masked = MASK.sub(lambda m: "\0" * len(m[0]), src)
    out = []
    if RULES["semi"] and ";" in src:
        for m in SEMI.finditer(masked):
            if known(m[1] + "'" + m[2]):
                out.append({"start": m.start(), "end": m.end(), "replacement": m[1] + "'" + m[2], "rule": "semi"})
    if RULES["split"]:
        if not spell.foreign(src, None, APOS_FOREIGN_SHARE) and all(w.isascii() or known(w) for w in letter_runs(src)):
            out += space_edits(masked)
        toks = list(SPLIT_WORD.finditer(masked))
        for x, y in zip(toks, toks[1:]):  # adjacent words, one plain space apart (pairs overlap: "You shoul dn't")
            if masked[x.end():y.start()] != " ":
                continue
            a, b, start, end = x[0], y[0], x.start(), y.end()
            if known(a) and known(b) or not known((a + b).replace("’", "'")) or b[0].isupper():
                continue
            # tuning: one-letter pieces ("a video" -> "avid"), informal splits ("gon na"), and an unknown piece the web uses ("tik tok",
            # "Ima go") are the writer's own words; only a piece the web almost never writes ("shoul", "tiful") is a typo
            if len(a) < 2 or len(b) < 2 or {a.lower(), b.lower()} & spell.INFORMAL_PIECES or any(
                    not known(w) and spell.counts().get(w.lower(), 0) > SPLIT_WEB_MAX for w in (a, b)):
                continue
            if a[0].isupper() and re.search(r"[^.!?\"'(\s]\s*$", masked[:start]):  # a name mid-sentence ("Mc Donald")
                continue
            if any(o["start"] < end and start < o["end"] for o in out):
                continue
            out.append({"start": start, "end": end, "replacement": (a + b).replace("’", "'"), "rule": "split"})
    if negatives:
        out += [c for c in negative_edits(masked) if not any(o["start"] < c["end"] and c["start"] < o["end"] for o in out)]
    if apostrophe:  # last, so a piece of a split word ("expens ive") is the split's
        out += [c for c in contraction_edits(masked) if not any(o["start"] < c["end"] and c["start"] < o["end"] for o in out)]
    if RULES["too"]:
        out += [c for c in of_off_edits(masked) if not any(o["start"] < c["end"] and c["start"] < o["end"] for o in out)]
    if RULES["overreg"]:
        out += [c for c in irregular_edits(masked) if not any(o["start"] < c["end"] and c["start"] < o["end"] for o in out)]
    return sorted(out, key=lambda e: e["start"])


# "too" for "to": after a word that takes an infinitive, before a base-form verb that cannot be an adjective ("too close", "too fast": silent)
INFINITIVE_AFTER = set("""want wants wanted need needs needed have has had going try tries tried trying like likes liked love loved hate hated wish
wished hope hoped plan planned decide decided begin began start started forget forgot remember able ought how used supposed allowed ready afraid
ask asked tell told wait waiting chance time way""".split())
ADJECTIVE_VERBS = set("""close fast hard late slow cheap free clean clear dry wet open empty safe sure warm cool near right wrong fair thin tight rough
smooth calm quiet sharp mean fine fit pure rare ripe poor rich steep tame still even last back long short bare blind bland blue dull faint firm
flat grey green ill loose mild neat pale plain prime proud tough weak strong light heavy dark bright cold hot sweet sour fresh full ugly pretty
busy easy happy angry crazy lazy lonely odd real fake dear nice kind cute""".split())
TOO = re.compile(r"(?<![\w'’@#/.-])(\w+) (too) ([a-z]+)(?![\w'’@/-])")


def too_fix(out):
    """The switch too: "too" -> "to" in the merged sentence `out` (after the other edits, so "ned too worry" is read as "need too worry")."""
    from nitpicky_eval.easy_merge import verb_bases
    if not RULES["too"] or " too " not in out or len(CODE_TOKEN.findall(out)) >= 2:
        return out
    vb = verb_bases()
    masked = MASK.sub(lambda m: "\0" * len(m[0]), out)
    for m in reversed(list(TOO.finditer(masked))):
        if m[1].lower() in INFINITIVE_AFTER and m[3] in vb.get(m[3], ()) and m[3] not in ADJECTIVE_VERBS:
            out = out[:m.start(2)] + "to" + out[m.end(2):]
    return out


# ---------------------------------------------------------------------------------------------- dup, than (text steps on the merged sentence)
DUP = re.compile(r"(?<![\w'’@#/.-])(\w+)((?: \1)+)(?![\w'’@/-])", re.I)
DUP_SKIP = {"her", "my", "in", "on", "off", "up", "out", "over", "by"}  # "give her her book", "my my!"; particles after a verb: "turn it on on Monday", "logged in in Chrome"
# (not dropped from CLOSED_CLASS: gate (c) still lets the model remove a repeated "on")
DUP_ALSO = set("""how why where which whose whom been are have be would not what was were has can could should will might must does other who if being just because before any get both after through given most since whether without behind while every also during it's each until around against one some them between like make said knows thing people under against another barely hardly nearly almost already maybe perhaps even usually sometimes finally suddenly eventually recently actually probably definitely""".split())  # never doubled on purpose ("see how how many"); not "when" ("say when when ready")
# Before one of these (up to five words back) a doubled "in" or "on" may be right: "turn it on on Monday"
PARTICLE_VERBS = set("""log logs logged logging sign signs signed signing turn turns turned turning switch switches switched switching hand hands handed handing come comes came coming go goes went going look looks looked looking take takes took taken taking stand stands stood standing check checks checked checking fill fills filled filling bring brings brought bringing move moves moved moving get gets got getting gotten let lets letting break breaks broke broken breaking give gives gave given giving call calls called calling stop stops stopped stopping drop drops dropped dropping put puts putting keep keeps kept keeping stay stays stayed staying hold holds held holding hang hangs hung hanging pull pulls pulled pulling plug plugs plugged plugging tune tunes tuned kick kicks kicked kicking set sets setting fit fits fitted sleep sleeps slept sleeping live lives lived living join joins joined joining cash type types typed typing step steps stepped stepping walk walks walked walking run runs ran running drive drives drove driving fly flies flew flying settle settles settled settling zoom zooms zoomed zooming tap taps tapped tapping dive dives dived diving press pressed push pushed lock locks locked locking pass passes passed passing carry carries carried start started creep creeps lay lays laid load loads loaded try tries tried trying build built sit sits sat sitting bed breakfast""".split())


ASKED = set("what whatever how who whoever where why when all which".split())  # "what it is is clear"


def dup_word(w, before, rest):
    """Whether the doubled word w is a slip; before: the text up to it, rest: its copies."""
    if w in ("in", "on"):
        return rest.islower() and not PARTICLE_VERBS & set(re.findall(r"[a-z']+", before.lower())[-5:])
    if w == "is":  # not "What he needs is is", "the way it is is fine", "Is is a word?"
        near = re.findall(r"[a-z']+", re.split(r"[.!?]", before.lower())[-1])
        return rest.islower() and bool(near) and near[-1] not in ("it", "this", "that", "he", "she", "there") and not ASKED & set(near)
    return (w in CLOSED_CLASS or w in DUP_ALSO) and w not in DUP_SKIP and (w == "i" or not any(t[0].isupper() for t in rest.split()))


def dup_fix(out):
    """The switch dup: a doubled closed-class word is dropped ("the the" -> "the"), same CLOSED_CLASS as gate (c). One plain space between the
    two (a line break, a comma or a dash keeps them), the second not capitalized ("The The" is a name), never "had had", "that that"."""
    if not RULES["dup"] or len(CODE_TOKEN.findall(out)) >= 2:
        return out
    masked = MASK.sub(lambda m: "\0" * len(m[0]), out)
    for m in reversed(list(DUP.finditer(masked))):
        if dup_word(m[1].lower(), masked[:m.start()], m[2]) and not (m[1][0].isupper() and m[1] != "I" and re.search(r"[^\s.?!\"'(]\s+\Z", masked[:m.start()])):  # "the Will will", "Doctor Who who"
            out = out[:m.end(1)] + out[m.end():]
    return out


COMPARATIVES = set("""more less fewer greater faster quicker slower bigger smaller larger better worse higher lower longer shorter easier harder stronger weaker
cheaper older younger newer taller deeper wider thinner thicker heavier lighter cleaner safer smarter happier richer poorer louder quieter simpler
cheaper faster nicer finer tighter looser wiser busier closer cooler warmer colder hotter cleverer sooner""".split())
BEFORE_COMPARATIVE = {"the", "one", "once", "no", "any"}  # "the more that I think", "no more that 10": left
NOT_A_NAME = set("""i i'm i'll i've i'd the this that these those he she it we they you there here what when where who why how which if as and but or so then
also just not all my our your his her its their in on at for to of with a an is are was were be do does did can will would should could one some any no""".split())
AFTER_THAN = {"before", "ever", "usual", "expected", "anticipated", "previously", "normal", "ours", "mine", "yours", "hers", "theirs"}
NUMBER = re.compile(r"[$£€]?\d[\d,.]*%?")
THAT = re.compile(r"(?<![\w'’@#/.-])(\w+) (that) (?=\S)")
NEXT_TOKENS = re.compile(r"(\S+)(?: +(\S+))?")


def than_fix(out):
    """The switch than: "that" -> "than" after a comparative when what follows reads as a comparison object: a number ("more that 10"), a name
    ("faster that Grammarly") or one of a few words ("better that before"). The object must end its clause (a stop, a comma, the end, "and" /
    "or" / "but"), so a clause ("faster that Bob left") is left; numbers need no end, except after "better" / "worse"."""
    if not RULES["than"] or " that " not in out or len(CODE_TOKEN.findall(out)) >= 2:
        return out
    masked = MASK.sub(lambda m: "\0" * len(m[0]), out)
    for m in reversed(list(THAT.finditer(masked))):
        comp = m[1].lower()
        if comp not in COMPARATIVES:
            continue
        before = re.findall(r"[\w'’]+", masked[:m.start(1)])
        if before and before[-1].lower() in BEFORE_COMPARATIVE:
            continue
        x, y = NEXT_TOKENS.match(masked, m.end()).groups()
        word = x.rstrip(",.;:!?)\"'”’")
        if not word or x[0] in "\"'“‘([":
            continue
        ends = bool(re.search(r"[,.;:!?]", x[len(word):])) or y is None or y.lower() in ("and", "or", "but", "nor")
        if NUMBER.fullmatch(word):
            ok = ends or comp not in ("better", "worse")
        elif re.fullmatch(r"[A-Z][\w'’-]*", word) and word.lower() not in NOT_A_NAME:
            ok = ends
        else:
            ok = ends and word.lower() in AFTER_THAN
        if ok:
            out = out[:m.start(2)] + "than" + out[m.end(2):]
    return out


def respelled(old, new):
    """The edit only restores the letters of a mangled word ("That;s" -> "That's", "shoul dn't" -> "shouldn't"): the voice filters in
    edits.suggestions leave it alone. Only while semi or split is on; an apostrophe is never lost ("I'm" -> "Im" is not this)."""
    if not (RULES["semi"] or RULES["split"]):
        return False
    letters = lambda t: re.sub(r"[^a-z]", "", t.lower())
    had, has = old.count(" "), new.count(" ")
    joined = RULES["split"] and (had > has or had == has and had > 0 and old.lower() != new.lower())  # or moved ("th eworld"), never a space ADDED ("everyday" -> "every day")
    semi = RULES["semi"] and ";" in old and ";" not in new
    return (joined or semi) and letters(old) == letters(new) and new.count("'") >= old.count("'") and letters(new) != ""
