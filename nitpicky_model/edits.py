"""Turn model output into span edits (original span, replacement, reason) and filter them for voice."""
import re
from difflib import SequenceMatcher

from rapidfuzz.distance import OSA, Levenshtein

from nitpicky_eval.voice import added_tells
from nitpicky_model import provenance, rules
from nitpicky_model.rules_new import respelled
from nitpicky_model.tense import moves_tense

# The two output formats step 5 compares. "edits" lists `old<TAB>new` lines; nothing at all means no change.
PROMPTS = {
    "rewrite": "Fix grammatical errors in this sentence: {}\nCorrected:",
    "edits": "Fix grammatical errors in this sentence: {}\nEdits:\n",
    # Rewrite mode, which is only ever on request.
    "reword": "Rewrite this in plain, natural wording. Keep every fact, number, name and quote: {}\nRewritten:",
    # The RW2b rewriter student, exactly as trained (training/run_state.py REWRITE_PROMPT).
    "voice-rewrite": "Rewrite this text so it reads more clearly, in the writer's own voice: {}\nRewritten:",
}
# Counted in characters, because three typos in six words are not a rewrite. This blocks about 3% of human-corrected
# sentences; a 40% cap on words blocked 5%, and threw away fixes like "I recieved teh letter on monday."
MAX_SHARE = 0.3  # a fix may change this share of a sentence's characters
RESPELLED_TELL = 0.8  # an AI-tell this like a word of the writer's is that word, misspelled
MIN_ALLOWED = 6  # ...but short sentences can always take this many changed characters

_TOKEN = re.compile(r"\s+|\w+(?:['’-]\w+)*|.", re.S)
# ponytail: word lists miss most formalizing, like "get" -> "obtain". Add a learned check if tests show it matters.
_CONTRACTION = re.compile(r"\b\w+(?:n['’]t|['’](?:ll|re|ve|d|m))\b", re.I)
_CASUAL = re.compile(r"\b(?:gonna|wanna|gotta|kinda|sorta|lemme|gimme|yeah|yep|nope|ok|okay|hey|stuff|guys|ur)\b", re.I)
_WORD = re.compile(r"\w+(?:['’-]\w+)*")
SAME_WORD = 0.6  # at least this similar, it's another form or spelling of a word: "go" and "goes", "recieved" and "received"
# Words a grammar fix may freely add, drop or swap: function words, and irregular verbs, whose forms don't look alike.
# ponytail: a word list, so "go" to "buy" gets through. Use a real lemmatizer if that shows up in tests.
GRAMMAR_WORDS = frozenset((
    "a about above across after against all along also although am among an and another any are around as at ate be "
    "because been before began begun behind being below beside between beyond both bought bring brought build built "
    "but buy by came can can't catch caught choose chose chosen come could couldn't did didn't do does doesn't "
    "doing don't done down drank draw drawn drew drink drive driven drove drunk during each eat eaten either every "
    "except fall fallen feel fell felt few find flew flown fly for found from gave get give given go gone got "
    "gotten grew grow grown had hadn't has hasn't have haven't having he hear heard held her here hers herself him "
    "himself his hold how i if in inside into is isn't it it's its itself just keep kept knew know known lead leave "
    "led left less like little lose lost made make many may me meet met might mine more most much must my myself "
    "near neither no nor not of off on once one ones onto or other our ours ourselves out outside over paid past "
    "pay ran run said sang saw say see seen sell send sent shall she should shouldn't since sing sit sleep slept so "
    "sold some speak spend spent spoke spoken stand stood such sung swam swim swum take taken taught teach tell "
    "than that the their theirs them themselves then there these they think this those though thought through "
    "throughout till to told too took toward towards under understand understood unless until up upon us was wasn't "
    "we wear went were weren't what when where whereas whether which while who whom whose why will win with within "
    "without won won't wore would wouldn't write written wrote yet you your yours yourself "
).split())


def reason(old, new):
    o, n = old.strip(), new.strip()
    if o != n and o.lower() == n.lower():  # a space added or dropped by a comma isn't capitalization
        return "Capitalization"
    if re.sub(r"\W", "", o).lower() == re.sub(r"\W", "", n).lower():
        # one word or two ("alot") with no mark in either: spelling
        return "Punctuation" if re.search(r"[^\w\s]", o + n) or len(o.split()) == len(n.split()) else "Spelling or word form"
    ow, nw = o.lower().split(), n.lower().split()
    if len(ow) < len(nw) and (nw[:len(ow)] == ow or nw[len(nw) - len(ow):] == ow):
        return "Missing word"
    if len(nw) < len(ow) and (ow[:len(nw)] == nw or ow[len(ow) - len(nw):] == nw):
        return "Extra word"
    if sorted(ow) == sorted(nw):
        return "Word order"
    if SequenceMatcher(None, o.lower(), n.lower()).ratio() >= 0.6:
        return "Spelling or word form"
    return "Word choice"


def span_edits(src, hyp, keep_spacing=False):
    """Smallest edits that turn src into hyp. Every edit covers some text, so the UI can underline it.
    keep_spacing: a run of whitespace matches any other (a tab, two spaces, an NBSP, a line break), so the writer's spacing is
    never an edit and a fix next to it keeps it; only adding or dropping a space is."""
    a = [m.span() for m in _TOKEN.finditer(src)]
    b = [m.span() for m in _TOKEN.finditer(hyp)]
    a_off = lambda i: a[i][0] if i < len(a) else len(src)
    b_off = lambda j: b[j][0] if j < len(b) else len(hyp)
    key = (lambda t: t if t.strip() else " ") if keep_spacing else (lambda t: t)
    matcher = SequenceMatcher(None, [key(src[s:e]) for s, e in a], [key(hyp[s:e]) for s, e in b], autojunk=False)
    spans = []  # [first token, end token, replacement]
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        new = hyp[b_off(j1):b_off(j2)]
        # Words changed side by side are one suggestion to accept or reject.
        if spans and not src[a_off(spans[-1][1]):a_off(i1)].strip():
            spans[-1][2] += src[a_off(spans[-1][1]):a_off(i1)] + new
            spans[-1][1] = i2
        else:
            spans.append([i1, i2, new])

    edits = []
    for i1, i2, new in spans:
        start, end = a_off(i1), a_off(i2)
        if start == end and a:  # a pure insertion: widen it over the neighboring word
            left = i1 - 1 - (i1 > 0 and not src[a_off(i1 - 1):a_off(i1)].strip())
            if left >= 0:
                new, start = src[a_off(left):start] + new, a_off(left)
            else:
                right = i2 + (i2 + 1 < len(a) and not src[a_off(i2):a_off(i2 + 1)].strip())
                new, end = new + src[start:a_off(right + 1)], a_off(right + 1)
        if edits and start < edits[-1]["end"]:  # widened over the word the edit before was widened over (both copy it): one edit
            last = edits.pop()
            new, start = last["replacement"] + new[last["end"] - start:], last["start"]
        edits.append({"start": start, "end": end, "replacement": new, "reason": reason(src[start:end], new)})
    return edits


def apply_edits(src, edits):
    out, cursor = [], 0
    for e in edits:
        out += [src[cursor:e["start"]], e["replacement"]]
        cursor = e["end"]
    return "".join(out) + src[cursor:]


def edit_lines(src, target):
    """The "edits" training target. Each `old` is widened until searching forward finds the right place."""
    assert "\t" not in src + target and "\n" not in src + target, src
    lines, cursor = [], 0
    for e in span_edits(src, target):
        start = e["start"]
        while src.find(src[start:e["end"]], cursor) != start:
            start = max(cursor, src.rfind(" ", cursor, start - 1) + 1)
        lines.append(f"{src[start:e['end']]}\t{src[start:e['start']]}{e['replacement']}")
        cursor = e["end"]
    return "\n".join(lines)


def parse_edit_lines(src, text):
    """Edits from "edits" output, or None if any line is malformed or doesn't match src."""
    edits, cursor = [], 0
    for line in filter(None, text.split("\n")):
        parts = line.split("\t")
        start = src.find(parts[0], cursor) if len(parts) == 2 and parts[0] else -1
        if start < 0:
            return None
        cursor = start + len(parts[0])
        edits.append({"start": start, "end": cursor, "replacement": parts[1]})
    return edits


def decode(src, output, fmt):
    """The corrected sentence from raw model output. Unusable output means no change: a false fix is worse."""
    if fmt == "edits":
        return apply_edits(src, parse_edit_lines(src, output) or [])
    return output.strip()


# A contraction that is really a misspelled sound-alike ("bring you're umbrella"): fixing it isn't formalizing.
SOUND_ALIKE = {"you're": ("your",), "they're": ("their", "there"), "we're": ("were",)}
AGREE = {"doesn't": "don't", "aren't": "isn't", "weren't": "wasn't", "haven't": "hasn't"}  # a negative's two agreement forms count as one


def formalizes(old, new):
    """True if an edit removes a contraction or casual word; only rewrite mode may do that, on request."""
    if len(_CASUAL.findall(new)) < len(_CASUAL.findall(old)):
        return True
    if "ok" in _WORD.findall(old) and "OK" in _WORD.findall(new):  # the writer's spelling of it
        return True
    # the other form of an agreement pair keeps the contraction ("don't" -> "doesn't"); "don't" -> "didn't" still goes
    norm = lambda c: AGREE.get(c.lower().replace("’", "'"), c.lower().replace("’", "'"))
    gone = [norm(c) for c in _CONTRACTION.findall(old)]
    for c in map(norm, _CONTRACTION.findall(new)):
        if c in gone:
            gone.remove(c)
    words = [w.lower() for w in _WORD.findall(new)]
    return any(not any(s in words for s in SOUND_ALIKE.get(c, ())) for c in gone)


def swaps_words(old, new):
    """True if an edit brings in or takes away a word of its own, which is rewording the writer rather than fixing them."""
    # A compound's hyphen joins the same words, so "pet friendly" to "pet-friendly" isn't a new word.
    a, b = _WORD.findall(old.lower().replace("-", " ")), _WORD.findall(new.lower().replace("-", " "))
    gone, added = [w for w in a if w not in b], [w for w in b if w not in a]
    alone = lambda words, others: any(
        w not in GRAMMAR_WORDS and not any(SequenceMatcher(None, w, o).ratio() >= SAME_WORD or sorted(w) == sorted(o) for o in others) for w in words)
    return alone(gone, added) or alone(added, gone)


# The meaning guard: a fix may not add or drop a negation.
NEGATIONS = frozenset((
    "not no never nobody nothing nowhere none nor neither cannot no-one noone dont doesnt didnt isnt arent wasnt werent cant wont couldnt "
    "wouldnt shouldnt hasnt havent hadnt mustnt neednt aint dosent dosnt doesent didint dident havnt arnt wernt dnt nt"
).split())
# The words n't makes negative ("can't" is ca + n't): a word that only ends in n't, as "mean't", is a misspelling, not a negation.
NT_STEMS = frozenset("do does did is are was were has have had ca wo could would should must might need ai sha may dare ought".split())
# Verbs n't attaches to: a gone one is no respelling of the negative ("does" -> "doesn't" adds a negation).
VERBS = frozenset((
    "do does did don't doesn't didn't dont doesnt didnt will would can could shall should may might must won't wouldn't can't couldn't "
    "shouldn't mustn't cannot to not never am is are was were be been being have has had having"
).split())


# Misspelled negatives (G3a): the letters people type -> the word they mean. rules_new fixes
# them, the guard counts them. From real corrections; twins in llm-engine.js and edits.rs.
NEGATIVE_SLIPS = {slip: fix for fix, slips in {
    "doesn't": "doenst doent donest donst doesnnt doesntt doestn deosnt", "don't": "dontt donnt dotn dnot", "didn't": "didnnt ddint dindt didtn dinnt",
    "isn't": "isint isnnt isntt", "wasn't": "wasent wasnnt wansnt wasntt", "wouldn't": "woudnt woudlnt wouldent woulnt woulndt wouldnnt wudnt wuldnt wouldt woudent",
    "couldn't": "coudnt coudlnt couldent coulnt coulndt couldnnt cudnt culdnt couldt coudent", "shouldn't": "shoudnt shoudlnt shouldent shoulnt shoulndt shouldnnt shudnt shuldnt shouldt shoudent", "haven't": "havennt havet",
    "hasn't": "hasent hasnnt", "aren't": "arennt", "can't": "cannt", "cannot": "canot cannnot cannont cannott",
    "do not": "donot donnot", "does not": "doesnot dosenot", "did not": "didnot", "is not": "isnot", "are not": "arenot", "was not": "wasnot", "were not": "werenot",
    "could not": "couldnot", "would not": "wouldnot", "should not": "shouldnot", "must not": "mustnot", "has not": "hasnot", "have not": "havenot", "had not": "hadnot",
}.items() for slip in slips.split()}
# only with an apostrophe in them: without it they are words or names, or the apostrophe rule's own ("dont")
APOSTROPHE_SLIPS = {"inst": "isn't", "dint": "didn't", "cantt": "can't", "wontt": "won't", "dosent": "doesn't", "dosnt": "doesn't", "doesent": "doesn't", "didint": "didn't",
                    "dident": "didn't", "havnt": "haven't", "arnt": "aren't", "wernt": "weren't", "dnt": "don't",
                    **{s + "nt": s + "n't" for s in NT_STEMS}}


def misspelled_negative(word):
    """"did'nt", "dont'" -> "didn't", "don't"; "doens't" -> "doesn't"; "didnot" -> "did not"; None if `word` is no misspelled negative."""
    w = word.lower().replace("’", "'")
    letters = w.replace("'", "")
    if "'" not in w:
        return NEGATIVE_SLIPS.get(w)
    fix = NEGATIVE_SLIPS.get(letters) or APOSTROPHE_SLIPS.get(letters)
    return None if fix is None or w.strip("'") == fix or w.startswith("'") else fix


def negations(text):
    """How many negation words `text` has (n't counts, and the negative contractions written without the apostrophe or misspelled)."""
    words = [w.lower().replace("’", "'") for w in _WORD.findall(text)]
    return sum(w in NEGATIONS or w.endswith("n't") and w[:-3] in NT_STEMS or misspelled_negative(w) is not None for w in words)


def _respelled_negatives(a, b):
    """How many of the negations b adds respell a word of a that is no verb on its own ("dotn" -> "don't", "wasent" -> "wasn't"): a negative
    contraction whose letters are all in the gone words ("shoul dn't" too). "does" -> "doesn't" is no respelling: the gone word is a verb that n't
    makes negative."""
    letters = set("".join(w for w in a if w not in b and w not in VERBS))
    gone = [w for w in a if w not in b]
    return sum(set(w) - {"'"} <= letters if w.endswith("n't") or w == "cannot" else any(near_negative(x, w) for x in gone) for w in b if w not in a and negations(w))


def near_negative(x, word):
    """"nobdy" is a slip of "nobody", "nevr" of "never", "nto" of "not": the same n, one letter off (two swapped count as one). Not "ever", nor "now" -> "no"."""
    return x[0] == word[0] == "n" and (sorted(x) == sorted(word) or min(len(x), len(word)) >= 4 and OSA.distance(x, word) == 1)


STAY = frozenset("stay stays stayed staying".split())


def keeps_meaning(src, start, old, new):
    """The meaning guard on one edit of `src` (old = src[start:end] -> new): no negation added or taken away. Kept: a respelled negative
    ("dosent" -> "doesn't"), an edit that only moves spaces or marks ("nolonger" -> "no longer"), no -> know, "than never before" -> "than ever
    before", and a repeated negation word that goes ("no severe no consequences")."""
    if re.sub(r"[\W_]", "", old).lower() == re.sub(r"[\W_]", "", new).lower():
        return True
    a, b = [w.lower().replace("’", "'") for w in _WORD.findall(old)], [w.lower().replace("’", "'") for w in _WORD.findall(new)]
    before = [w.lower().replace("’", "'") for w in _WORD.findall(src[:start])]
    # "stayed late" -> "stayed up late" says something else (other particles are fixes: "pick me from" -> "pick me up from")
    if "up" in b and "up" not in a and STAY.intersection((before[-3:] + b[:b.index("up")])[-3:]):
        return False
    lost = negations(old) - negations(new)
    return not lost or (lost < 0 and -lost == _respelled_negatives(a, b) or "no" in a and "know" in b and lost == a.count("no") - b.count("no")
                        or lost == 1 and "never" in a and "ever" in b and (before + a[:a.index("never")])[-1:] == ["than"]
                        # "didn't do nothing" -> "didn't do anything"
                        or lost == 1 and "nothing" in a and "anything" in b and any(negations(w) for w in (before + a)[-5:-1])
                        or lost > 0 and not b and all(w in before[-3:] for w in a if negations(w)))


TABLE_RULES = ("phrases", "name-capitals", "contractions-missing-apostrophe", "overreg", "dup")  # rules_new's closed tables of fixes: no word of them is the model's own idea


RESPELLS = ("spelling", "dialect", "overreg", "phrases")  # layers that only respell a word: no tense ("rendere" -> "rendered", "teached" -> "taught")


def without_hyphen_joins(src, hyp):
    """hyp with every edit dropped whose only change turns the spaces inside the original span into hyphens ("wood pigeon" ->
    "wood-pigeon"). The 12B model's second filter, after suggestions(): it hyphenates open compounds that are the
    writer's style, especially in older fiction. Returns the text with the other edits applied, whitespace normalized."""
    join = lambda old, new: " " in old.strip() and old.replace(" ", "-") == new
    return " ".join(apply_edits(src, [e for e in span_edits(src, hyp) if not join(src[e["start"]:e["end"]], e["replacement"])]).split())


def suggestions(src, hyp, owners=None):
    """Span edits that pass the voice filters. An edit that changes too much is dropped entirely.
    Each carries "rule", the rules.json id of the layer that made it: owners is provenance.Trace.owners() of the steps from src to hyp
    (hyp as the trace ended it); without it every edit is the grammar model's."""
    from nitpicky_model import rules_new
    hyp = hyp.strip()
    # Counted as keep_spacing sees it: a run of whitespace is one space, so a tab-separated row's tabs aren't changes.
    s, h = re.sub(r"\s+", " ", src), re.sub(r"\s+", " ", hyp)
    # too much of the sentence changed: only the table's own fixes stand ("explain me this")
    too_much = rules.ON["change-limit"] and Levenshtein.distance(s, h) > max(MIN_ALLOWED, MAX_SHARE * len(s))
    if too_much and not any(o[2] == "phrases" for o in owners or ()):
        return []
    on = rules.ON  # rule toggles: each voice filter can be switched off alone
    # "crutial" -> "crucial", "faciliate" -> "facilitate": the writer's own word, spelled right
    respelled_tell = lambda old, tell: any(SequenceMatcher(None, w.lower(), tell).ratio() >= RESPELLED_TELL for w in _WORD.findall(old))
    # the spelling layer's "diningroom" -> "dining room" swaps nothing
    run_apart = lambda old, new, rule: rule in ("spelling", "spell-first") and new.replace(" ", "").lower() == old.lower()
    keep = lambda old, new, rule: not (on["ai-words"] and any(not respelled_tell(old, t) for t in added_tells(old, new))) and (
        rule in TABLE_RULES or respelled(old, new) or not (on["formal-tone"] and formalizes(old, new)) and not (on["word-swaps"] and swaps_words(old, new) and not run_apart(old, new, rule)))
    # the meaning guard holds every edit, whatever the switches (a meaning change is never the writer's style)
    ruled = lambda e: {**e, "rule": provenance.rule_of(owners, e["start"], e["end"])}
    passes = lambda e: ((not too_much or e["rule"] == "phrases") and not rules_new.held(src, e) and keep(src[e["start"]:e["end"]], e["replacement"], e["rule"])
                        and (e["rule"] == "phrases" or keeps_meaning(src, e["start"], src[e["start"]:e["end"]], e["replacement"]))  # the table's "duznt" is "doesn't"
                        and (e["rule"] in RESPELLS or not moves_tense(src, e["start"], e["end"], e["replacement"], timed=True)))
    edits = joined(src, map(ruled, span_edits(src, hyp, keep_spacing=True)), moved)
    # side-by-side fixes that don't pass together are judged one by one: one risky word doesn't cost the typos beside it their fixes
    return joined(src, [x for e in edits for x in ([e] if passes(e) else filter(passes, map(ruled, word_by_word(src, e))))], swapped)


def words_apart(src, edits, known):
    """An edit of several words, as many as before, with a word that only gets a capital or one the dictionary doesn't have (`known`), in parts: each such
    word alone, so the spelling layer has its say on it ("i cnat" -> "I could", "raning outsid" -> "running outside")."""
    out = []
    for e in edits:
        a, b = src[e["start"]:e["end"]].split(" "), e["replacement"].split(" ")
        same = lambda i: a[i].lower() == b[i].lower() or re.fullmatch("[a-z]*", a[i]) and not known(a[i])
        if len(a) != len(b) or len(a) < 2 or not all(a + b) or not any(same(i) for i in range(len(a))):
            out.append(e)
            continue
        at, i = e["start"], 0
        while i < len(a):
            j = i + 1
            while j < len(a) and not same(i) and not same(j):
                j += 1
            old, new = " ".join(a[i:j]), " ".join(b[i:j])
            if old != new:
                out.append({**e, "start": at, "end": at + len(old), "replacement": new})
            at, i = at + len(old) + 1, j
    return out


SUBJECT = {"me": "i", "him": "he", "her": "she", "us": "we", "them": "they"}


def moved(src, last, e):
    """A word the table moved ("explain me this" -> "explain this to me") is one fix, not one half that takes it away and one that puts it back."""
    has = lambda e, words: f" {words.lower()} " in f" {e['replacement'].lower()} "
    gone = lambda e: src[e["start"]:e["end"]].strip() if not e["replacement"].strip() and e["end"] > e["start"] else None
    return last["rule"] == e["rule"] == "phrases" and (gone(e) is not None and has(last, gone(e)) or gone(last) is not None and has(e, gone(last)))


def swapped(src, last, e):
    """So are two words that changed places ("Me and Priya" -> "Priya and I", "where is he" -> "where he is"): either half alone says one of them twice."""
    words = lambda text: {SUBJECT.get(w, w) for w in text.lower().split()}
    old = lambda e: words(src[e["start"]:e["end"]])
    crossed = lambda a, b: words(a["replacement"]) & (old(b) - words(b["replacement"])) - old(a)
    return "soundalike" not in (last["rule"], e["rule"]) and len(src[last["end"]:e["start"]].split()) <= 2 and bool(crossed(last, e) or crossed(e, last))


def joined(src, edits, together):
    """`edits` with each one that is `together` with the one before it made one edit."""
    out = []
    for e in edits:
        if not (out and together(src, out[-1], e)):
            out.append(e)
            continue
        last = out[-1]
        new, end = last["replacement"] + src[last["end"]:e["start"]] + e["replacement"], e["end"]
        if new.endswith(" ") and src[end - 1:end] == " ":
            new, end = new[:-1], end - 1
        out[-1] = {**last, "end": end, "replacement": new, "reason": reason(src[last["start"]:end], new)}
    return out


def paired(a, b):
    """The words of an edit beside their replacements ("recieves everyday" -> "receives every day": a word may split in two, or two may join); none if they don't pair up."""
    def joins(two, one):
        return len(two) == 2 and "".join(two).lower() == one.lower()
    i, j, out = 0, 0, []
    while i < len(a) and j < len(b):
        m, n = (1, 2) if joins(b[j:j + 2], a[i]) else (2, 1) if joins(a[i:i + 2], b[j]) else (1, 1)
        out.append((" ".join(a[i:i + m]), " ".join(b[j:j + n])))
        i, j = i + m, j + n
    return out if i == len(a) and j == len(b) else []


def word_by_word(src, e):
    """An edit of several words as one edit per changed word; none if the words don't pair up."""
    a, b = src[e["start"]:e["end"]].split(" "), e["replacement"].split(" ")
    if len(a) < 2 or not all(a + b) or any(w.lower().replace("’", "'") == "dn't" for w in a):  # "shoul dn't" is one word
        return []
    out, at = [], e["start"]
    for x, y in paired(a, b):
        if x != y:
            out.append({**e, "start": at, "end": at + len(x), "replacement": y, "reason": reason(x, y)})
        at += len(x) + 1
    return out
