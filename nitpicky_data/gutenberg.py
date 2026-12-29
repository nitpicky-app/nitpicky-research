"""Fetch a fixed list of public-domain books and split them into sentences."""
import re
import time
import urllib.request
from pathlib import Path

# Published before 1931 by authors who died by 1955, so public domain in the US and in life+70
# countries. Modern-leaning fiction and essays, with British and American spelling.
BOOKS = {
    308: "Jerome K. Jerome", 2274: "Arnold Bennett", 794: "E. Nesbit", 778: "E. Nesbit",
    2814: "James Joyce", 5670: "Virginia Woolf", 29220: "Virginia Woolf", 1429: "Katherine Mansfield",
    269: "Saki", 130: "G. K. Chesterton", 217: "D. H. Lawrence", 45: "L. M. Montgomery",
    416: "Sherwood Anderson", 805: "F. Scott Fitzgerald", 6695: "F. Scott Fitzgerald",
    1156: "Sinclair Lewis", 543: "Sinclair Lewis", 1583: "O. Henry", 215: "Jack London",
    318: "Jack London", 15408: "Gertrude Stein", 242: "Willa Cather",
}
# Project Gutenberg allows automated access only through its bulk routes, not its main site.
MIRROR = "https://aleph.pglaf.org/cache/epub/{id}/pg{id}.txt"
ARCHAIC = re.compile(r"\b(thou|thee|thy|thine|hath|doth|ye|'tis|'twas|to-day|to-morrow|to-night|shew)\b", re.I)
HEADING = re.compile(r"\b(?:[IVXL]{2,}|\d+)\.?\"?$|\bChapter\b|^[A-Z]+:")
# An apostrophe that isn't a standard contraction or possessive, as in "impert'nence".
DIALECT = re.compile(r"\w'(?!(?:s|t|re|ve|ll|d|m)\b)\w")
# Sentences cut out of single-quoted dialogue arrive with a stray closing quote.
SINGLE_QUOTED = re.compile(r"[,.!?]'(?:\s|$)")


def fetch(dest="data/gutenberg/books"):
    """Download any missing books, waiting between requests as the site's robot rules do."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for book in BOOKS:
        path = dest / f"pg{book}.txt"
        if not path.exists():
            req = urllib.request.Request(MIRROR.format(id=book), headers={"User-Agent": "nitpicky-model"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                path.write_bytes(resp.read())
            time.sleep(2)
    return dest


def paragraphs(text):
    """The book body with the Project Gutenberg header and footer removed, one string per paragraph."""
    match = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", text, re.S)
    if not match:
        raise ValueError("Project Gutenberg start and end markers not found")
    return split_paragraphs(match.group(1))


def split_paragraphs(text):
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if p.strip()]


def usable(sent):
    """Plain modern-looking sentences only, so a model isn't marked down for modernizing old typography."""
    words = sent.split()
    return (2 <= len(words) <= 35 and sent.isascii() and sent.lstrip('"')[:1].isupper()
            and sent[-1] in '.?!"' and sent.count('"') % 2 == 0 and sent.count("(") == sent.count(")")
            and not re.search(r"[_*\[\]|<>#&]|--|\.\.|[A-Z]{3}|\s[,.;:!?]|\d\s(?:st|nd|rd|th)\b", sent) and not ARCHAIC.search(sent)
            and not HEADING.search(sent) and not DIALECT.search(sent) and not SINGLE_QUOTED.search(sent))


def normalize(text):
    return (text.replace("’", "'").replace("‘", "'")
            .replace("“", '"').replace("”", '"'))
