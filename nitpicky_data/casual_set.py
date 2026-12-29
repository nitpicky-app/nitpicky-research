"""Shortlist modern casual sentences for the second style test. None of our models help choose them, so the test can't lean their way.

Every sentence should come back unchanged, so each one was read, and those with errors or too unclear to judge are listed by id in
casual_rejected.txt. The text stays in data/style_sources, because parts of it belong to others: only the ids are in the repo.

uv run python -m nitpicky_data.casual_set
"""
import random
import re
from collections import Counter
from pathlib import Path

from nitpicky_eval.grammar import tokenize

ROOT = Path("data/style_sources")
OUT = ROOT / "shortlist.tsv"
PER_STYLE = 130
PER_GENRE_IN_STYLE = 40  # so no single kind of writing dominates a style
# Casual text only. GUM's news and interview sections overlap training, and the rest of it is formal.
GENRES = {"ewt": {"email", "reviews", "answers", "newsgroup", "weblog"}, "gum": {"conversation", "vlog", "podcast", "letter"}}
CONTRACTION = re.compile(r"\b\w+(?:n't|'(?:ll|re|ve|d|m|s))\b", re.I)
SLANG = re.compile(r"\b(?:gonna|wanna|gotta|kinda|sorta|yeah|yep|nope|okay|ok|hey|guys|stuff|lol|haha|awesome|cool|crazy|pretty much|you know|i mean|anyway|totally|tons of|a bunch of)\b", re.I)
OPENER = re.compile(r"(?:And|But|Or|So|Plus|Also|Yet)\b")
# Deliberate repetition only. "really really good" and "cheap cheap cheap" are a choice, but "the the" and "salad salad" are mistakes a model should fix.
EMPHATIC = re.compile(r"\b(very|really|so|super|big|huge|no|yes|yeah|right|okay|never|always|ever|hello|bye)[ ,]+\1\b|\b(\w{3,}), \2\b|\b(\w{3,}) \3 \3\b", re.I)
DOUBLED = re.compile(r"\b(\w+),? \1\b", re.I)
# Speech that was stumbled over rather than chosen: fillers and cut-off words.
SPOKEN_SLIP = re.compile(r"\b(?:uh|um|er|erm|mm|mhm|hm+|ah)\b|\b\w{1,3}-(?:[\s,]|$)|'nt\b|\s'", re.I)
FUNCTION_WORDS = {"the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "that", "this", "it", "is", "was", "he", "she", "they", "we", "you", "i", "be", "with", "as", "by", "like", "these", "those", "if", "from"}
FINITE = {"VERB", "AUX"}
# Things a person shouldn't have to judge, or that a fix could reasonably touch.
SKIP = re.compile(r"https?:|www\.|@|\d{3}|\s[,.;:!?]|[_*\[\]|<>#&=~]|\.\.|--|\b[A-Z]{3,}\b")


def sentences(path):
    """(id, text, marked error, has a finite verb, spoken filler) for each sentence of a CoNLL-U file."""
    sent, text, flagged, finite = None, None, False, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# sent_id"):
            sent = line.split("=", 1)[1].strip()
        elif line.startswith("# text ="):
            text = line.split("=", 1)[1].strip()
        elif line and not line.startswith("#"):
            fields = line.split("\t")
            flagged |= "Typo=Yes" in fields[5] or "CorrectForm" in fields[9] or "Typo" in fields[9] or fields[1] == "_"
            finite |= fields[3] in FINITE and "VerbForm=Fin" in fields[5]
        elif not line and text is not None:
            yield sent, text, flagged, finite
            sent, text, flagged, finite = None, None, False, False


def genre_of(corpus, sent):
    return sent.split("-")[0] if corpus == "ewt" else sent.split("_")[1] if "_" in sent else sent


def style_of(text, finite):
    """Which casual style a sentence shows, if any. Checked in order of how rare it is."""
    words = text.split()
    if EMPHATIC.search(text):
        return "repetition"
    if not finite and 2 <= len(words) <= 10:
        return "fragment"
    if OPENER.match(text) and len(words) >= 4:
        return "starts_with_conjunction"
    if SLANG.search(text) or CONTRACTION.search(text):
        return "casual"
    if 6 <= len(words) <= 25:
        return "plain"
    return None


def fit(text):
    """A complete-looking line that doesn't lean on context to be judged."""
    words = text.split()
    doubled_by_mistake = any(m[1].lower() in FUNCTION_WORDS or not EMPHATIC.search(text) for m in DOUBLED.finditer(text))
    mostly_names = len(words) >= 2 and sum(w[0].isupper() for w in words) / len(words) > 0.5
    return (2 <= len(words) <= 30 and text.isascii() and text[0].isupper() and text[-1] in ".?!" and not doubled_by_mistake and not mostly_names
            and text.count('"') % 2 == 0 and text.count("(") == text.count(")") and not SKIP.search(text) and not SPOKEN_SLIP.search(text))


def main():
    rng = random.Random(13)
    by_style = {}
    seen = set()
    for corpus, genres in GENRES.items():
        for path in sorted((ROOT / corpus).glob("*.conllu")):
            for sent, text, flagged, finite in sentences(path):
                genre = genre_of(corpus, sent)
                if genre in genres and not flagged and fit(text) and text not in seen:
                    seen.add(text)
                    style = style_of(text, finite)
                    if style:
                        by_style.setdefault(style, {}).setdefault(f"{corpus}/{genre}", []).append((sent, text))
    rows = []
    for style in ("fragment", "starts_with_conjunction", "repetition", "casual", "plain"):
        picks = []
        for genre, found in sorted(by_style.get(style, {}).items()):
            picks += [(genre, *row) for row in rng.sample(found, min(PER_GENRE_IN_STYLE, len(found)))]
        rng.shuffle(picks)
        rows += [(style, *pick) for pick in picks[:PER_STYLE]]
    OUT.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    rejected = set(Path(__file__).with_name("casual_rejected.txt").read_text(encoding="utf-8").split())
    kept = [r for r in rows if r[2] not in rejected]
    raw = [r[3] for r in kept]
    (ROOT / "casual_nochange.raw.txt").write_text("\n".join(raw) + "\n", encoding="utf-8", newline="\n")
    (ROOT / "casual_nochange.m2").write_text("".join(f"S {tokenize(s)}\n\n" for s in raw), encoding="utf-8", newline="\n")
    meta = ["category\tgenre\tid"] + [f"{r[0]}\t{r[1]}\t{r[2]}" for r in kept]
    (ROOT / "casual_nochange.meta.tsv").write_text("\n".join(meta) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} shortlisted, {len(kept)} kept", Counter(r[0] for r in kept), Counter(r[1] for r in kept), sep="\n")


if __name__ == "__main__":
    main()
