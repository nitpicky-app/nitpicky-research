"""Does an edit move a verb to another tense? No fix may (the edit checker's extra fixes). Copies: llm-engine.js
movesTense and desktop/engine/src/tense.rs, held equal by fixtures/meaning_guard_cases.json and test_parity.
Built from the whole-app tense rule that was dropped, stricter: no excuse from the
other verbs of the sentence, and will/would and the present perfect count too. A form after do, a modal, to, be or have is no tense, nor is agreement."""
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

_WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
BE = frozenset("am is are was were be been being".split())
_FINITE = {"am": ("be", "p"), "is": ("be", "p"), "are": ("be", "p"), "was": ("be", "d"), "were": ("be", "d"), "have": ("have", "p"),
           "has": ("have", "p"), "had": ("have", "d"), "do": ("do", "p"), "does": ("do", "p"), "did": ("do", "d"), "will": ("will", "p"),
           "would": ("will", "d"), "can": ("can", "p"), "could": ("can", "d"), "shall": ("shall", "p"), "should": ("shall", "d"),
           "may": ("may", "p"), "might": ("may", "d")}
FUTURE = frozenset("will shall would".split())
FORM_BEFORE = BE | frozenset("do does did will would can could shall should may might must cannot to not never have has had having dont doesnt didnt".split())
ADVERBS = frozenset("not never now then totally finally also just already ever always often still only even usually sometimes".split())
SUBJECTS = frozenset("i you he she it we they there".split())
ADJECTIVE_BEFORE = frozenset("the a an my your his its our their".split())
MODALS = frozenset("will would can could shall should may might must".split())
BARE_BEFORE = frozenset("help helps helped helping let lets letting make makes made making".split())
NOT_PAST = frozenset("hundred sacred naked".split())
PAST_TIME = re.compile(r"\b(?:yesterday|ago|last\s+(?:night|week|weekend|month|year|summer|winter|spring|autumn|fall|time|monday|tuesday|wednesday"
                       r"|thursday|friday|saturday|sunday)|in\s+the\s+past|ancient|(?:at|during)\s+th(?:at|ose)\s+times?|back\s+then|in\s+those\s+days)\b", re.I)
PRESENT_TIME = re.compile(r"\b(?:tomorrow|next|nowadays|currently)\b", re.I)
_VERBS = json.loads((Path(__file__).resolve().parents[1] / "shared" / "irregulars.json").read_text(encoding="utf-8"))["verbs"]
JOINS = frozenset("and but so then or".split())
WISHES = frozenset("want wants need needs hope hopes wish wishes".split())  # still true after a past verb: "I received the wrong size and want to exchange it"
PARTICIPLES = {p for _, _, p in _VERBS}


def _third(base):
    if base.endswith("y") and base[-2:-1] not in ("a", "e", "i", "o", "u"):
        return base[:-1] + "ies"
    return base + ("es" if base.endswith(("s", "sh", "ch", "x", "z", "o")) else "s")


_FORMS = {w: {v} for w, v in _FINITE.items()}
for _base, _past, _ in _VERBS:
    if _past != _base and _base != "be":
        for _w, _t in ((_base, "p"), (_third(_base), "p"), (_past, "d")):
            _FORMS.setdefault(_w, set()).add((_base, _t))


def _regular_pair(a, b):
    """a is a present form (base or third person) and b its regular -ed past."""
    if not b.endswith("ed") or len(b) < 4 or {t for _, t in _FORMS.get(a, ())} == {"d"}:
        return False
    stems = {b[:-2], b[:-1]} | ({b[:-3]} if b[-3] == b[-4] else set()) | ({b[:-3] + "y"} if b.endswith("ied") else set())
    return any(a in (s, _third(s)) for s in stems if len(s) > 1)


def tense_shift(o, n):
    """The tense ("p" present, "d" past) o -> n moves a verb to when that is all it changes (is -> was, go -> went, walk -> walked), else None."""
    if o == n:
        return None
    for verb, t in _FORMS.get(n, ()):
        if any(v == verb and u != t for v, u in _FORMS.get(o, ())):
            return t
    return "d" if _regular_pair(o, n) else "p" if _regular_pair(n, o) else None


def _words(text):
    """Lower-case words, contractions opened: "doesn't" -> does not, "it's" -> it is, "they'd" -> they would."""
    raw, out = _WORDS.findall(text.lower().replace("’", "'")), []
    for i, w in enumerate(raw):
        following = raw[i + 1] if i + 1 < len(raw) else ""
        stem, _, end = w.partition("'")
        if w.endswith("n't"):
            out += [{"ca": "can", "wo": "will", "sha": "shall"}.get(w[:-3], w[:-3]), "not"]
        elif end in ("re", "ve", "ll", "m"):
            out += [stem, {"re": "are", "ve": "have", "ll": "will", "m": "am"}[end]]
        elif end == "s" and stem in SUBJECTS | {"that", "what", "who", "here", "where"}:
            out += [stem, "has" if following in ("been", "got") else "is"]
        elif end == "d" and stem in SUBJECTS:
            out += [stem, "had" if following in PARTICIPLES or following == "better" else "would"]
        else:
            out.append(w)
    return out


def _back(ctx):
    """The last words of ctx that are no adverb, nearest last."""
    return [w for w in ctx if w not in ADVERBS and not w.endswith("ly")][-2:] or [""]


def _is_form(ctx, after, shift=None):
    """The verb after the words ctx is a form they ask for (or an adjective), so it says no tense of its own."""
    back, prev = _back(ctx), ctx[-1] if ctx else ""
    return (prev in FORM_BEFORE or back[-1] in FORM_BEFORE or back[-1] in SUBJECTS and len(back) > 1 and back[0] in FORM_BEFORE - {"to"}
            or prev in ADJECTIVE_BEFORE or prev.endswith("'s") or shift == "p" and bool(set(ctx[-2:]) & BARE_BEFORE) or shift != "p" and after[:1] == ["by"])


def _past(w):
    return any(t == "d" for _, t in _FORMS.get(w, ())) or len(w) > 4 and w.endswith("ed") and not w.endswith("eed") and w not in NOT_PAST


def _tenses(before, words, after):
    """The tenses the finite verbs among `words` are in, as far as their form says it."""
    out = set()
    for i, w in enumerate(words):
        if not _is_form(before + words[:i], words[i + 1:] + after):
            out |= {t for _, t in _FORMS.get(w, ())} or ({"d"} if _past(w) else set())
    return out


def _perfects(words):
    """How many have/has + participle."""
    n = 0
    for i, w in enumerate(words):
        if w in ("have", "has"):
            rest = [x for x in words[i + 1:i + 5] if x not in ADVERBS and x not in SUBJECTS and not x.endswith("ly")]
            n += bool(rest) and (rest[0] in PARTICIPLES or rest[0] == "been" or len(rest[0]) > 4 and rest[0].endswith("ed"))
    return n


def _heard_have(before, a, b, after):
    """The "have" that b adds stands after a modal which already had "of" (a misheard have) or a past form after it: "could of asked", "could asked"."""
    at = b.index("have") if "have" in b else len(b)
    had = [w for w in a[at:] + after if w not in ADVERBS and not w.endswith("ly")]
    return at < len(b) and _back(before + a[:at])[-1] in MODALS and bool(had) and (had[0] == "of" or _past(had[0]))


def _joined(o, n, shift, before, after):
    """The verb o after the words `before` is joined to another one ("survived and grow") and every other verb of the sentence is in the tense it
    moves to. Never be, have, do or a modal ("We stayed, but the walls are thin")."""
    near = [w for w in before if w not in ADVERBS and not w.endswith("ly")][-3:]
    return o not in _FINITE and o not in WISHES and n not in _FINITE and not JOINS.isdisjoint(near) and _tenses([], before, []) | _tenses(before + [o], after, []) == {shift}


def moves_tense(src, start, end, new, timed=False):
    """src[start:end] -> new moves a verb between present, past, future and present perfect. timed: a change to the tense that the sentence itself
    asks for, by a time word ("I go there yesterday") or a verb it is joined to ("She got up and look around"), is let through."""
    old = src[start:end]
    if re.sub(r"[\W_]", "", old).lower() == re.sub(r"[\W_]", "", new).lower():  # only spaces or marks
        return False
    a, b, before, after = _words(old), _words(new), _words(src[:start]), _words(src[end:])
    gone, added = list((Counter(a) - Counter(b)).elements()), list((Counter(b) - Counter(a)).elements())
    for o in gone:
        for n in added:
            shift = tense_shift(o, n)
            i, j = a.index(o), b.index(n)
            if not shift or _is_form(before + a[:i], a[i + 1:] + after, shift) or _is_form(before + b[:j], b[j + 1:] + after, shift):
                continue
            if o in ("use", "suppose") and (a[i + 1:] + after)[:1] == ["to"]:
                continue
            return not (timed and ((PAST_TIME if shift == "d" else PRESENT_TIME).search(src) or _joined(o, n, shift, before + a[:i], a[i + 1:] + after)))
    # will and would come or go, unless it is only their spelling ("wil" -> "will")
    for mine, others in ((gone, added), (added, gone)):
        for w in mine:
            if w in FUTURE and not any(x in FUTURE or x not in _FORMS and SequenceMatcher(None, w, x).ratio() >= 0.75 for x in others):
                return True
    haves = sum(w in ("have", "has") for w in b) - sum(w in ("have", "has") for w in a)
    perfects = _perfects(before + b + after) - _perfects(before + a + after)
    if haves < 0 and perfects < 0:
        return True
    spelled = any(x not in _FORMS and SequenceMatcher(None, w, x).ratio() >= 0.75 for w in added if w in ("have", "has") for x in gone)  # "hvae" -> "have"
    if haves > 0 and perfects > 0 and not spelled and not _heard_have(before, a, b, after) and (_tenses(before, a, after) or not added[1:] and _past((b[b.index(added[0]) + 1:] + after + [""])[0])):
        return True
    if all(w in BE for w in gone + added):  # a be that comes or goes: "It called football" -> "is called"
        return False
    return {frozenset(_tenses(before, a, after)), frozenset(_tenses(before, b, after))} == {frozenset("p"), frozenset("d")}
