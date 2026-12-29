"""What a rewrite must keep, as far as a machine can tell for certain. It can't see when meaning shifts.

The same checks as humanizeProblems in extension/writing-tools.js; test_parity keeps them in step on English text.
Lives here because the GPU machine only gets the training folder.
"""
import difflib
import re
import unicodedata

MIN_LENGTH, MAX_LENGTH = 0.7, 1.4
NEGATION = re.compile(r"\b(?:not|no|never|none|nobody|nothing|neither|nor|without|cannot)\b|n't\b", re.I)  # "can't" -> "cannot" is no change
# A year the rewrite may state as "the following year" when the year before it stays (only this pattern).
YEAR_PHRASE = re.compile(r"\b(?:the following year|the next year|a year later)\b", re.I)


def negation_changed(original, rewritten):
    """A signal, not proof: "did not" can fairly become "failed to". Separate from problems() so it never blocks a writer's rewrite."""
    return len(NEGATION.findall(original)) != len(NEGATION.findall(rewritten))


def numbers_in(text):
    return re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text))


def names_in(text):
    """Capitalized words after the first in a sentence, which are mostly names."""
    found = re.findall(r"(?<=[a-z\d,;:] )[A-Z](?:[^\W\d_]|['’-])+", text)
    return [re.sub(r"['’]s$", "", name) for name in found]


# A quote opens after a space, a bracket or a dash and closes before anything but a letter or digit, so text that starts halfway through a quote (or
# holds an inch mark) isn't paired up inside out.
QUOTED = re.compile(r'(?<![^\s(\[{—–-])["“]([^\s"“”][^"“”]*[^\s"“”])["”](?![^\W_])')
QUOTE_ALIKE = 0.5  # a rewritten quote is the source's quote in the same place when their letters match at least this much


def quotes_in(text):
    return QUOTED.findall(text)


def restore_quotes(original, rewritten):
    """The rewrite with the writer's own words back inside its quotation marks, when there is no doubt which quote is which: the same number of quotes,
    each most like the source's quote in the same place, with the same closing mark inside. Anything else comes back as it was (problems() still sees it)."""
    inside, now = quotes_in(original), list(QUOTED.finditer(rewritten))
    if not inside or len(inside) != len(now):
        return rewritten
    alike = lambda a, b: difflib.SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()
    end = lambda t: re.search(r"[^\w\s]*$", t)[0]
    out, at = "", 0
    for k, m in enumerate(now):
        scores = [alike(m[1], q) for q in inside]
        if m[1] != inside[k] and (scores[k] < QUOTE_ALIKE or scores[k] < max(scores) or end(m[1]) != end(inside[k])):
            return rewritten
        out += rewritten[at:m.start(1)] + inside[k]
        at = m.end(1)
    return out + rewritten[at:]


def latin_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(unicodedata.name(c, "").startswith("LATIN") for c in letters) / max(len(letters), 1)


def lines(text):
    return len(re.split(r"\n+", text.strip()))


def problems(original, rewritten):
    """The kinds of problem found, so an empty list means it passed."""
    out = rewritten.strip()
    if not out:
        return ["empty"]
    found = []
    after = numbers_in(out)
    lost = []
    for number in numbers_in(original):
        if number in after:
            after.remove(number)
        else:
            lost.append(number)
    if lost:
        kept = numbers_in(out)
        had = numbers_in(original)
        years = [n for n in lost if re.fullmatch(r"\d{4}", n) and str(int(n) - 1) in had and str(int(n) - 1) in kept]
        if years and len(YEAR_PHRASE.findall(out)) >= len(years):  # all or nothing
            lost = [n for n in lost if n not in years]
    if lost:
        found.append("numbers_lost")
    if after:
        found.append("numbers_added")
    if any(name not in out for name in names_in(original)):
        found.append("names_missing")
    if any(quote not in out for quote in quotes_in(original)):
        found.append("quote_changed")
    if not MIN_LENGTH <= len(out) / max(len(original.strip()), 1) <= MAX_LENGTH:
        found.append("length")
    if lines(original) != lines(out):
        found.append("layout")
    if abs(latin_share(original) - latin_share(out)) > 0.05:
        found.append("script")
    return found
