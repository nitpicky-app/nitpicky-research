"""Easy-fix boost: the browser model's edits, plus the easy-mistakes model's edits of two kinds only, sound-alike swaps
and run-on splits, where they don't overlap. Scored from saved outputs (no model run) on every benchmark, and on the easy test.

uv run --extra models python -m nitpicky_eval.easy_merge
"""
import json
import re
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from nitpicky_model import provenance, rules, rules_new
from nitpicky_model.edits import apply_edits, span_edits, swaps_words, words_apart
from nitpicky_model.soundalike import CACHE_TAG, HEAD_DIR

from .__main__ import read_lines
from .baselines import BENCHMARKS
from .grammar import read_m2, score
from .sweep import m2_block

BASE, EASY = "gector-ft-debertabase-g8-e1", "gector-ft-debertabase-g8-easybig-e1"
SOUND = [{"its", "it's"}, {"your", "you're"}, {"their", "there", "they're"}, {"then", "than"}, {"to", "too"}, {"lose", "loose"},
         {"whose", "who's"}, {"lets", "let's"}, {"alot", "a lot"}, {"would of", "would have"}, {"could of", "could have"},
         {"should of", "should have"}, {"must of", "must have"}, {"were", "we're", "where"}]


MODALS = {"could", "would", "should", "must", "might", "may"}
PERFECT = {"have", "has", "had", "'ve", "having"}


def participles():
    """{(past, participle)} from the tagger's verb-form vocabulary ("went_gone:VBD_VBN")."""
    if not PARTICIPLES:
        for line in Path("data/gector/verb-form-vocab.txt").read_text(encoding="utf-8").split():
            pair, _, tags = line.partition(":")
            if tags == "VBD_VBN":
                PARTICIPLES.add(tuple(pair.split("_", 1)))
    return PARTICIPLES


PARTICIPLES = set()


# With an easy model trained on the weak kinds, it may also fix apostrophes, verb number and every sound-alike set of the head.
WEAK_KINDS = {"on": False}


@lru_cache(maxsize=1)
def head_sets():
    head = json.loads(Path("data/soundalike/head/head.json").read_text(encoding="utf-8"))
    return [{" ".join(head["members"][i]) for i in s} for s in head["sets"]]


def weak_kind(old, new):
    o, n = old.lower().strip(), new.lower().strip()
    if o == n or " " in o or " " in n:
        return any(o in s and n in s and o != n for s in head_sets())
    if o.replace("'", "").replace("\u2019", "") == n.replace("'", "").replace("\u2019", ""):
        return True  # an apostrophe added or removed: "dont" -> "don't", "dogs" -> "dog's"
    if verb_bases().get(o, set()) & verb_bases().get(n, set()) and (o.endswith("s") != n.endswith("s") or {o, n} in ({"was", "were"}, {"is", "are"})):
        return True  # verb number: "are" -> "is", "go" -> "goes"
    return any(o in s and n in s for s in head_sets())


# EK1: a run-on split arrives as a lone stop ("problem" -> "problem.", "," -> ".") when the next word is already a capital; keep it too.
# On by default (after EK1 + RT1); off = the old rule (only a replacement that holds ". [A-Z]"), for before/after evals.
SPLIT_STOPS = {"on": True}


def easy_kind(old, new, before="", after=""):
    """A sound-alike swap ("its" -> "it's", "could of" -> "could have"), a past participle after have ("have went" -> "have gone"),
    or a run-on split ("idea we" -> "idea. We"); with WEAK_KINDS on, also weak_kind. before: the word in front of the edit."""
    norm = lambda s: re.sub(r"[^a-z' ]", "", s.lower()).strip()
    if any(norm(old) in group and norm(new) in group and norm(old) != norm(new) for group in SOUND):
        return True
    if WEAK_KINDS["on"] and weak_kind(norm(old), norm(new)):
        return True
    if norm(old) == "of" and norm(new) == "have" and before.lower() in MODALS:
        return True
    if before.lower() in PERFECT and (norm(old), norm(new)) in participles():
        return True
    if SPLIT_STOPS["on"] and lone_stop(old, new, before, after):
        return True
    return bool(re.search(r"[.;!?] [A-Z]", new)) and not re.search(r"[.;!?] [A-Z]", old)


def lone_stop(old, new, before, after):
    """EK1: the edit only adds a . ! ? to a word (or turns the comma after it into one) and a capital word follows: "problem I" -> "problem. I".
    Not an abbreviation ("Mr"), an initial or a small number ("10. Apples"), and not at the end of the text."""
    if new[-1:] not in (".", "!", "?") or new[:-1] != old.rstrip(","):
        return False
    word = (new[:-1] or before).lower()
    return bool(re.match(r"\s[A-Z]", after)) and len(word) > 1 and word not in NOT_ENDS and not word.isdigit()


QUOTES = ("\"", "'", "\u201c", "\u201d", "\u2018", "\u2019")  # flag 15
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")  # all letters, so "Éowyn" stays one word (and is skipped as non-ASCII)


# Contractions written without their apostrophe that are never real words (not in the dictionary), so the fix is sure.
# The spelling layer skips most of them, since its rule "an unknown word common on the web is a real word" (for "merch") holds
# them too ("thats" 524, "whats" 342). Real words (cant, wont, ill, id, well, were, wed, shed, its, lets, shell, hell) stay with
# the models and the sound-alike head. "im" and "ive" are in the dictionary only as IM and IVE: fixed unless written in capitals.
FIX_CONTRACTIONS = True  # evals switch it off for before/after
CONTRACTIONS = {w: w[:-2] + "n't" for w in ("dont", "isnt", "arent", "wasnt", "werent", "doesnt", "didnt", "couldnt", "wouldnt",
                                             "shouldnt", "hasnt", "havent", "hadnt", "mustnt", "neednt", "aint")}
CONTRACTIONS.update({"im": "I'm", "ive": "I've", "youre": "you're", "youve": "you've", "youll": "you'll", "youd": "you'd",
                     "theyre": "they're", "theyve": "they've", "theyll": "they'll", "theyd": "they'd", "weve": "we've", "hes": "he's",
                     "hed": "he'd", "shes": "she's", "itll": "it'll", "itd": "it'd", "thats": "that's", "thatll": "that'll", "whats": "what's",
                     "whatll": "what'll", "whos": "who's", "whod": "who'd", "theres": "there's", "couldve": "could've",
                     "wouldve": "would've", "shouldve": "should've", "mightve": "might've", "mustve": "must've"})


def contraction_edits(src, taken):
    """Sure fixes for CONTRACTIONS on words no other edit touches, in the writer's case ("Thats" -> "That's"); words in capitals
    and words inside handles, tags, paths and links are left alone."""
    out = []
    for m in re.finditer(r"(?<![\w@#/.'’-])[A-Za-z]+(?![\w'’/@-])", src):
        word, fix = m.group(), CONTRACTIONS.get(m.group().lower())
        if not fix or (word.isupper() and len(word) > 1) or any(m.start() < b and a < m.end() for a, b in taken):
            continue
        if fix[0] != "I" and word[0].isupper():
            fix = fix[0].upper() + fix[1:]
        out.append({"start": m.start(), "end": m.end(), "replacement": fix, "rule": "contractions"})
    return out


def contraction_demo():
    from nitpicky_model.edits import apply_edits
    fixed = lambda s: apply_edits(s, contraction_edits(s, []))
    assert fixed("Thats why im late, youre right.") == "That's why I'm late, you're right."
    assert fixed("Im sure. IM me later. I cant go.") == "I'm sure. IM me later. I cant go."
    assert fixed("see @thats or example.com/whats") == "see @thats or example.com/whats"
    assert fixed("Shes here and hes not.") == "She's here and he's not."


def spelling_doc_demo():
    """Document word counts and the repeated-typo guard (cases from BEA dev's essays)."""
    a, b = "I like excercise a lot.", "My excercise is long."
    doc = document([a, b])
    assert spelling_edits(a, []) == [{"start": 7, "end": 16, "replacement": "exercise"}]  # A: one per sentence, fixed (as today)
    assert spelling_edits(a, [], doc=doc) == []  # B: used twice in the document -> taken for a name, left
    assert spelling_edits(a, [], doc=doc, guard=True) == [{"start": 7, "end": 16, "replacement": "exercise"}]  # C: sure and lowercase
    assert len(spelling_edits("I do excercise and more excercise.", [], guard=True)) == 2  # the guard inside one sentence too
    names = document(["We ate at Puerquitour today.", "Puerquitour is great."])
    assert spelling_edits("We ate at Puerquitour today.", [], doc=names, guard=True) == []  # a capitalized name stays
    caps = document(["Excercise is good.", "I like excercise."])
    assert spelling_edits("I like excercise.", [], doc=caps, guard=True) == []  # ever capitalized: the guard holds back
    print("spelling doc: ALL CHECKS PASSED")


def document(texts):
    """A document's word counts and the words it ever capitalizes (lowercase keys), for spelling_edits(doc=...)."""
    words = [m.group() for t in texts for m in WORD.finditer(t)]
    seen = Counter(w.lower() for w in words)
    seen.texts = texts  # SP1: the whole text, for spell.sp_leave's "repeat" and the "foreign_text" check
    return seen, {w.lower() for w in words if not w.islower()}


class Word(str):
    """A word of a text and its place, read like a match of WORD."""
    def __new__(cls, word, at):
        self = super().__new__(cls, word)
        self.at = at
        return self

    group = str.__str__

    def start(self):
        return self.at

    def end(self):
        return self.at + len(self)


def with_edits(src, edits, start=0):
    """src with the edits (start, end, replacement) made, and where the character at `start`, outside them, is then."""
    out, at, to = "", 0, start
    for a, b, new in sorted(((e[0], e[1], e[2] if len(e) > 2 else src[e[0]:e[1]]) for e in edits), key=lambda e: e[0]):
        if a < at:
            continue
        out += src[at:a] + new
        at = b
        if b <= start:
            to = len(out) + start - b
    return out + src[at:], to


def spelling_edits(src, taken, detect=None, gate=0.0, doc=None, guard=False, last=True):
    """The spelling layer's sure fixes (nitpicky_model.spell.candidates) on words no other edit touches; lists of choices are left
    for the writer and not applied. Words inside handles, tags, paths, addresses and links are skipped.
    doc: document(...) of the whole text (E2), so a word repeated anywhere in it counts as repeated; default: this sentence alone.
    guard (E2): a repeated unknown word is still fixed when the fix is sure and the word is never capitalized in the document
    (learners repeat their typos, 'excercise' throughout an essay; names are capitalized).
    last: the models' edits are in `taken`, so the second reading (spell.look_alikes) may add its own."""
    from nitpicky_model import spell
    from nitpicky_model.spell import FLAGS, candidates, context_scores
    words = []  # (word, start, end); in "my freind's" the word is "freind"
    for m in WORD.finditer(src):
        own = m.group().endswith("'s") and m.group().isascii() and not spell.known(m.group())
        words.append(Word(m.group()[:-2] if own else m.group(), m.start()))
    # An unknown word the writer uses more than once is a name or a term, not a typo.
    seen, capitalized = doc if doc is not None else document([src])
    code = [c.span() for c in re.finditer(r"`[^`]*`", src)] if FLAGS["skip"] and rules.ON["inline-code"] else []  # flag 8: inline code is the writer's
    opens = lambda m: spell.opens_sentence(src[:m.start()])
    out, prose = [], []  # prose: the words no rule below leaves to the writer
    for k, m in enumerate(words):
        if any(a <= m.start() < b for a, b in code):
            continue
        if FLAGS["quoted"] and src[m.start() - 1:m.start()] in QUOTES and src[m.end():m.end() + 1] in QUOTES and m.start() > 0:
            continue
        before, after = src[max(0, m.start() - 1):m.start()], src[m.end():m.end() + 2]
        # Flag 14: a lowercase hyphenated compound whose other parts are dictionary words is prose ("non-overidden"), unless it
        # sits in a path, handle or address.
        # The same for two words with a slash between them ("browser/networke"), when the slip is a long one.
        a = m.start() - len(re.search(r"[A-Za-z/-]*\Z", src[:m.start()])[0])
        b = m.end() + len(re.match(r"[A-Za-z/-]*", src[m.end():])[0])
        parts = re.split("[/-]", src[a:b])
        compound = (FLAGS["hyphen"] and len(parts) > 1 and all(parts) and src[a:b].islower() and src[a:b].count("/") <= (len(m.group()) > 5) and all(spell.known(p) for p in parts if p != m.group())
                 and not re.search(r"[\w@#/\\.:]\Z", src[:a]) and not re.match(r"[\w@/]|\.\w", src[b:]))
        # Part of a name, path or identifier ("conda-forge", "yii2", "waf-samba.bbclass", "@user"): not prose, so left alone.
        if compound:
            pass
        elif rules.ON["identifiers"] and (before and (before in "@#/\\.:_-" or before.isdigit()) or after[:1].isdigit() or after[:1] in "_" and after[:1] or (
                after[:1] in "@/.-" and after[1:2].isalnum())):
            continue
        if any(m.start() < b and a < m.end() for a, b, *_ in taken) or not m.group().isascii():
            continue
        w, owns = m.group(), src[m.end() + 1:m.end() + 2] == "s" and not src[m.end() + 2:m.end() + 3].isalnum()  # "my freind's"
        if rules.ON["dropped-g"] and (src[m.end():m.end() + 1] in ("'", "’") and not owns or len(w) > 4 and w.endswith("in") and not spell.known(w)
                                      and spell.known(w + "g") and spell.listed_fix(w.lower()) in (None, w + "g")):
            continue  # dialect: "livin'", "rushin'", "talkin" are the writer's spelling
        if rules.ON["names"] and m.group()[0].isupper() and spell.after_title(src[:m.start()]):  # "Dr. Failey"
            continue
        if meant := spell.two_capitals(w, opens(m)):
            out.append({"start": m.start(), "end": m.end(), "replacement": meant, "rule": "spelling"})
            continue
        repeated = seen[m.group().lower()] > 1
        name = m.group().lower() in capitalized and not ("listed_caps" in spell.SP and m.group().lower() in spell.misspellings())  # SP listed_caps: a listed misspelling is no name
        if repeated and rules.ON["repeated-terms"] and not (guard and not name):
            continue
        prose.append(m)
        # The main tagger reads the whole sentence: "build it with gradle" looks fine to it, "becuase" doesn't.
        if FLAGS["context"] and spell.KEEP_GATE <= 1 and not spell.known(m.group()) and spell.keep_prob(src, m.start()) >= spell.KEEP_GATE:
            continue
        context = (lambda options, m=m: context_scores(src, m.start(), m.end(), options)) if FLAGS["context"] else None
        if context is not None:
            context.where = (src, m.start(), m.end(), last)  # BF1 keep_rerank reads the candidates in place
        found = candidates(m.group(), words[k - 1].group() if k else "", words[k + 1].group() if k + 1 < len(words) else "",
                           start=opens(m), context=context)
        # Context gate (G14): the browser model's error-detection probability at the word must reach `gate`; it reads the whole
        # sentence, so "their merch guy" or "build it with gradle" look fine to it while "becuase" doesn't.
        if found and found["sure"] and detect is not None and detect(src, m.start(), m.end()) < gate:
            continue
        if found and found["sure"] and spell.SP and not spell.sp_same(m.group(), found["words"][0]) and (  # SP1 (off unless spell.SP)
                spell.sp_leave(m.group(), " ".join(getattr(seen, "texts", [src])))
                or "keep" in spell.SP and spell.keep_prob(src, m.start()) >= spell.SP_KEEP):
            continue
        if found and found["sure"]:
            out.append({"start": m.start(), "end": m.end(), "replacement": spell.NAME_OF.get(found["words"][0], found["words"][0]), "rule": "spelling"})  # "febuary": "February"
    if last and FLAGS["context"] and "keep_rerank" in spell.BF:
        for m in prose:
            options = spell.look_alikes(m.group(), opens(m), next((x.group().lower() for x in words if x.start() >= m.end()), ""))
            if not options:
                continue
            read, at = with_edits(src, taken, m.start())  # the sentence with its other fixes made: "hapened to your cra" says little about "cra"
            p = [spell.keep_prob(read[:at] + x + read[at + m.end() - m.start():], at, capital=True, own=x == m.group()) for x in (m.group(), *options)]
            if (best := spell.reread_pick(m.group(), options, p)) and not any(m.start() < e["end"] and e["start"] < m.end() for e in out):
                out.append({"start": m.start(), "end": m.end(), "replacement": best, "rule": "spelling"})
        out.sort(key=lambda e: e["start"])
    return out


COMMA = "gector-ft-debertabase-g8-web3hc-e0"  # plan B's comma model (G7 labels + 9,000 comma pairs, epoch 0)
COMMA_PATH = "data/job-gector/out/debertabase-g8-web3hc-best"


def comma_edits(src, out, comma_out):
    """Comma boost (plan B): the comma model's pure comma insertions, only of the three standard kinds it was taught
    (after an opener like "Again", before but/so/and/yet starting a new clause, after an opening If/When clause), and only where the
    tier left that text as it was. The comma model alone over-edits (web -0.036, fiction 1.6% -> 3.4%); its other commas cost
    benchmarks (web -0.035, BEA -0.043), since annotators leave many out."""
    from nitpicky_data.gector_stage import INTRO, JOINED, OPENER_COMMA

    def standard(t):
        t = t.replace(" ,", ",")
        return len(OPENER_COMMA.findall(t)) + len(JOINED.findall(t)) + len(INTRO.findall(t))
    nc = lambda t: " ".join(t.replace(",", " ").split())
    for e in span_edits(src, comma_out):
        old, new = src[e["start"]:e["end"]], e["replacement"]
        if nc(old) != nc(new) or new.count(",") <= old.count(",") or e["start"] == 0:
            continue
        if re.match(r"(?i)(but|so|and)\W*$", src[:e["end"]].strip()) or out.count(old) != 1 or len(old) <= 3:
            continue
        trial = out.replace(old, new)
        if standard(trial) > standard(out):
            out = trial
    return out


PUNCT = []


def head_comma_cands(name, texts):
    """E0: the punctuation head's comma probability after each word (end offset, p), for a comma boost without the comma model.
    Cached in runs/punct-commas.<name>.json."""
    path = Path(f"runs/punct-commas.{name}.json")
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["texts"] == texts:
            return cached["cands"]
    if not PUNCT:
        from nitpicky_model.punct_head import PunctHead
        PUNCT.append(PunctHead())
    head, cands = PUNCT[0], []
    for t in texts:
        words = head.tagger.words(t)
        probs = head([w for w, _, _ in words]) if words else []
        cands.append([(end, round(p[1], 4)) for (w, _, end), p in zip(words, probs) if w[-1:].isalnum()])
    path.write_text(json.dumps({"texts": texts, "cands": cands}), encoding="utf-8")
    return cands


def head_comma_out(src, cands, t):
    """src with a comma after each word the head gives at least t, where no punctuation follows already: the "comma model output"
    that comma_edits() filters down to the standard kinds."""
    out, last = [], 0
    for end, p in cands:
        nxt = src[end:end + 2].lstrip()[:1]
        if p >= t and nxt and nxt.isalnum():
            out += [src[last:end], ","]
            last = end
    return "".join(out) + src[last:]


TOKENIZED = re.compile(r"(?<=\w) ([.,;:!?])(?=\s|$)")
# a hyphen the model puts after a number stands alone in its tokens: "a five - day trip"
NUMBER_HYPHEN = re.compile(r"(?<![A-Za-z0-9])([0-9]+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty|ninety|hundred) - ([a-z]+)( - (?=old))?", re.I)
def sound_edits(name, texts):
    """The sound-alike head's candidates for texts (G14 step 3): every confusion-set word where it prefers another member, with its
    probability and set; merge() applies those above the set's threshold, and uses the rest to repair the taggers' own fixes."""
    from . import soundalike_eval
    soundalike_eval.head_edits(name, texts)  # fills the cache
    return json.loads(Path(f"runs/soundalike-cands{CACHE_TAG}.{name}.json").read_text(encoding="utf-8"))["cands"]


POSSESSIVE = []  # the head, loaded once
POSSESSIVE_ADOPTED = 0.8  # (everyday dev, with the bundle); None: the head's own (0.9)


def head_possessive_t():
    from nitpicky_model.possessive import HEAD_DIR
    return json.loads((Path(HEAD_DIR) / "head.json").read_text(encoding="utf-8")).get("threshold", 1.01)

POSSESSIVE_T = {}  # {"t": threshold}; evals set it, default from the head's head.json


def possessive_edits(name, texts):
    """The possessive head's edits for texts at POSSESSIVE_T (G18b); raw candidates cached in runs/possessive-cands.<name>.json."""
    from nitpicky_model.possessive import HEAD_DIR, Possessive, edits
    path = Path(f"runs/possessive-cands.{name}.json")
    cands = None
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        cands = cached["cands"] if cached["texts"] == texts else None
    if cands is None:
        if not POSSESSIVE:
            POSSESSIVE.append(Possessive())
        cands = POSSESSIVE[0].candidates(texts)
        path.write_text(json.dumps({"texts": texts, "cands": cands}), encoding="utf-8")
    if "t" not in POSSESSIVE_T:
        POSSESSIVE_T["t"] = POSSESSIVE_ADOPTED if POSSESSIVE_ADOPTED is not None else head_possessive_t()
    return [edits(c, POSSESSIVE_T["t"], text=x) for c, x in zip(cands, texts)]


HEAD_THRESHOLDS = {}


def head_threshold(k):
    if not HEAD_THRESHOLDS:
        HEAD_THRESHOLDS.update({int(a): b for a, b in json.loads((Path(HEAD_DIR) / "head.json").read_text(encoding="utf-8"))["thresholds"].items()})
    return HEAD_THRESHOLDS.get(k, 1.01)


# The tagger writes a contraction as two tokens, so its fix of "your coming" can come out as "you coming" and its fix of "Its going"
# as "It is going". When the head agrees the word is the wrong member, its member replaces the tagger's version (keeps "it's").
EXPANSIONS = {"you're": ("you are", "you"), "it's": ("it is", "it has", "it"), "they're": ("they are", "they"), "we're": ("we are", "we"),
              "who's": ("who is", "who"), "there": (), "their": (), "its": (), "your": (), "were": (), "where": (), "whose": (), "than": (),
              "then": (), "too": (), "to": ()}


def sound_ok(src, e):
    """The head never changes a capitalized word inside a sentence (a name: "Fairy Tail" -> "Tale") or a word joined by a hyphen
    ("cite-template" -> "site"); G18, from its wrong edits on the tuning sets."""
    word = src[e["start"]:e["end"]]
    if src[e["start"] - 1:e["start"]] == "-" or src[e["end"]:e["end"] + 1] == "-":
        return False
    before = src[:e["start"]].rstrip()
    mid_sentence = bool(before) and before[-1] not in ".!?:\"'“‘(" and not before.endswith("...")
    return not (rules.ON["names"] and word[:1].isupper() and mid_sentence)


def sound_ok_demo():
    assert not sound_ok("the spirit of Fairy Tail's master", {"start": 20, "end": 24})
    assert not sound_ok("the 24 cite-template forks", {"start": 7, "end": 11})
    assert sound_ok("There data is lost.", {"start": 0, "end": 5})
    assert sound_ok('He said. "There data"', {"start": 10, "end": 15})
    assert sound_ok("store there data", {"start": 6, "end": 11})


def agree(src, e, cands):
    """e with the head's member put in, if a head candidate (p >= 0.5) sits inside e and e rewrote that word; else e."""
    for c in cands or []:
        if not (e["start"] <= c["start"] and c["end"] <= e["end"]) or c["p"] < 0.5:
            continue
        new, member = e["replacement"], c["replacement"]
        old_word = src[c["start"]:c["end"]]
        # A deletion of a contraction with its space (Thorough's " you're") is a vote too; not a repeated word's, and not a
        # deleted "to" (a word the writer didn't need, not a "too": CoNLL, BEA dev)
        near = re.findall(r"[\w'’]+", src[:c["start"]])[-1:] + re.findall(r"[\w'’]+", src[c["end"]:])[:1]
        if not new and src[e["start"]:e["end"]].strip() == old_word and re.search(r"['’]", old_word) and old_word.lower() not in [w.lower() for w in near]:
            return {**e, "start": c["start"], "end": c["end"], "replacement": member, "rule": "soundalike"}
        if src[e["start"]:e["end"]] == old_word:  # the edit is exactly that word
            from nitpicky_model import spell
            if "agree_case" in spell.BF and e["replacement"].lower() == old_word.lower():  # BF1: a case-only edit isn't a vote
                if c["p"] < head_threshold(c["set"]):
                    return e
                member = member[0].upper() + member[1:] if e["replacement"][:1].isupper() else member
            return {**e, "replacement": member, "rule": "soundalike"}  # the head's repair is the soundalike rule's (provenance.py)
        for form in EXPANSIONS.get(member.lower(), ()):
            m = re.search(rf"\b{re.escape(form)}\b", new, re.I)
            if m and old_word.lower() not in new.lower().split():
                cased = member[0].upper() + member[1:] if m.group()[:1].isupper() else member
                return {**e, "replacement": new[:m.start()] + cased + new[m.end():], "rule": "soundalike"}
    return e


RUNONS = []


def runons():
    """The run-on fixer (nitpicky_model.runons) as the tier uses it, loaded once: sure marks applied, leftover long stretches flagged.
    Its scorer is the punctuation head on the frozen browser model (G14 step 3b): level or better than the separate
    distilroberta model on every set (web +0.002), with no 82 MB second model."""
    if not RUNONS:
        from nitpicky_model.punct_head import PunctHead
        from nitpicky_model.runons import RunOns
        # flag_min 0.6: a leftover 25+ stretch is flagged only where the model sees a likely mark .
        RUNONS.append(RunOns(scorer=PunctHead(), flag_min=0.6))
    return RUNONS[0]


def keeps_be(src, e):
    """"he is lisening" -> "he listening" took a word the sentence needs: after a pronoun, only the -ing word changes."""
    be, _, word = src[e["start"]:e["end"]].partition(" ")
    if (word and " " not in word and be in ("am", "is", "are", "was", "were") and " " not in e["replacement"] and e["replacement"].endswith("ing")
            and src[:e["start"]].lower().split()[-1:] in ([w] for w in ("i", "he", "she", "it", "we", "you", "they"))):
        return {**e, "start": e["start"] + len(be) + 1}
    return e


def unglue(src, e):
    """Saved outputs from before a tagger fix: a deleted comma took the space after it ("remember, that" ->
    "rememberthat"). Such an edit gets its space back."""
    old = src[e["start"]:e["end"]]
    bare = re.sub(r"[,;:]", " ", old)
    if len(bare.split()) > len(e["replacement"].split()) and "".join(bare.split()) == "".join(e["replacement"].split()):
        return {**e, "replacement": " ".join(bare.split()) if not old[:1].isspace() else " " + " ".join(bare.split())}
    return e


def tokenized(src):
    """Text in the benchmarks' tokenized form ("home , then ."): every mark after a word has a space before it. A raw sentence
    with one slip ("apples , pears and plums.") is not."""
    marks = re.findall(r"(\S?)(\s?)[,.;:!?](?=\s|$)", src)
    return len(marks) >= 2 and all(space for _, space in marks)


def spacing(text):
    """Spacing the tagger can't see, since it reads tokens: a missing space after a stop, question mark or comma between words
    ("draft.Can", "neutral,a"), never in numbers, addresses or abbreviations."""
    from nitpicky_model.spell import known

    def fix(m):
        chunk = m.group()  # one run of non-space text, e.g. "draft.Can" or "www.Example.com"
        if re.search(r"[/@\\:_=<>#\d(){}\[\];]|www|\.(?:com|org|net|io|js|py|pdf|txt|html?)\b", chunk, re.I):
            return chunk  # a URL, address, path, file name, code or number
        def joint(j):
            left, mark, right = j.group(1), j.group(2), j.group(3)
            # Both sides ordinary dictionary words, the left one lowercase (so "ASP.NET", "Node.JS", "U.S.A." are left alone) or a sentence's first ("So,they").
            if (left if mark != "," else left[1:]).islower() and known(left.lower()) and (right == "I" or known(right.lower()) and (mark == "," or right[:1].isupper() and right[1:].islower())):
                return f"{left}{mark} "
            return j.group()
        return re.sub(r"([A-Za-z]{2,})([.?!,])(?=([A-Za-z]{2,}|I)(?:[^A-Za-z]|$))", joint, chunk)
    return re.sub(r"\S+", fix, re.sub(r"(?<=[A-Za-z]) ,(?=[A-Za-z]{2,})", ", ", text))  # "apples ,bananas"


def spacing_demo():
    """Spacing is added only between two ordinary words."""
    cases = {"I finished the draft.Can you review it?": "I finished the draft. Can you review it?",
             "a slot for a neutral,a ground": "a slot for a neutral,a ground",  # "a" is one letter: left alone
             "a slot for a neutral,ground and live": "a slot for a neutral, ground and live",
             "So,they left cats,dogs,birds and fish.": "So, they left cats, dogs, birds and fish.",
             "Is it ready?Yes it is.": "Is it ready? Yes it is.",
             "It is cold.I need a coat,I think.": "It is cold. I need a coat, I think.",
             "We sell apples ,bananas and pears.": "We sell apples, bananas and pears."}
    for same in ("We use ASP.NET and Node.JS here.", "He moved to the U.S.A. last year.", "See example.com for details.",
                 "Open report.PDF now.", "Version v2.1 is out.", "Use e.g. or i.e. here.", "Visit www.Example.com today.",
                 "Mail billing@example.com today.", "Run it on localhost:3000 now.", "Get a 3.5-inch drive.",
                 "Call obj.Method() in code.", "Read https://docs.Python.org/3/ first.", "It costs 1,000 dollars."):
        cases[same] = same
    for src, want in cases.items():
        assert spacing(src) == want, (src, spacing(src), want)
    print("spacing self-check passed:", len(cases), "cases")


def quotes(s):
    return sum(s.count(q) for q in '"“”')


# With the sentence cut keeping a lone quote after a sentence's end in that sentence (llm-engine.js sentencesOf), the quote
# guard lets that one quote go: `... she says. "` -> `... she says.` (CWEB's cut-off quotes; the whole-line benchmark path has no guard).
# A quote right against the stop (`says."`) closes a quotation and stays guarded.
QUOTE_TRAIL = {"on": True}  
TRAILING_QUOTE = re.compile(r'(?<=[.!?])\s+["\'‘’“”]+$')


def drops_trailing_quote(src, e):
    """True if the edit alone turns `src` into `src` without its trailing lone quote run (after whitespace after a . ? !)."""
    m = TRAILING_QUOTE.search(src)
    return bool(m) and src[:e["start"]] + e["replacement"] + src[e["end"]:] == src[:m.start()]


@lru_cache(maxsize=1)
def verb_bases():
    """word -> its base forms, from the tagger's verb list (data/gector/verb-form-vocab.txt: "see_saw:VB_VBD")."""
    out = defaultdict(set)
    for line in Path("data/gector/verb-form-vocab.txt").read_text(encoding="utf-8").split():
        pair, tags = line.split(":")
        a, b = pair.split("_")
        for word, tag, other in ((a, tags.split("_")[0], b), (b, tags.split("_")[1], a)):
            if tag == "VB":
                out[word].add(word)
                out[other].add(word)
    for base, forms in (("do", "do does did doing done"), ("be", "be am is are was were been being"), ("have", "have has had having")):
        for w in forms.split():  # the verb list leaves out these three
            out[w].add(base)
    return out


# The thorough mode's voice guard: dialect in fiction ("nobody ever seen her", "an errand doing") is what its
# large model normalizes. Inside quotation marks and in sentences with dialect markers, its verb-form and tense changes are held back.
DIALECT = re.compile(r"\b(?:ain'?t|y'?all|gonna|wanna|gotta|dunno|innit|nothin'|somethin'|'em)(?![\w'])"
                     r"|\b(?:don't|doesn't|didn't|can't|won't|never|nobody|ain't)\b[^.!?]*\b(?:no|nothing|nobody|none|never|nowhere)\b", re.I)


def verb_form_change(old, new):
    o, n = old.lower().split(), new.lower().split()
    return len(o) == len(n) == 1 and o != n and bool(verb_bases().get(o[0], set()) & verb_bases().get(n[0], set()))


def in_quotes(src, pos):
    before = src[:pos]
    return before.count('"') % 2 == 1 or before.rfind("“") > before.rfind("”")


def voice_held(src, e):
    """The voice guard's test for one of the main model's edits."""
    return verb_form_change(src[e["start"]:e["end"]], e["replacement"]) and (in_quotes(src, e["start"]) or bool(DIALECT.search(src)))


def voice_guard_demo():
    src = 'She said, "Well, I\'ll be going and seeing if my mother wants an errand doing."'
    k = src.index("doing")
    assert voice_held(src, {"start": k, "end": k + 5, "replacement": "done"})
    assert not voice_held("He go home.", {"start": 3, "end": 5, "replacement": "goes"})
    assert voice_held("He ain't go home.", {"start": 9, "end": 11, "replacement": "goes"})
    assert not voice_held("He went home.", {"start": 3, "end": 7, "replacement": "walked"})
    assert DIALECT.search("I don't want no trouble") and not DIALECT.search("I don't know.")


NOT_ENDS = {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "no", "fig", "approx", "cf", "al", "esp", "incl", "wrt", "cp", "resp", "ca", "viz"}


def capital_after_new_stop(src, out):
    """A sentence end an edit put in ("twice. he", which fp16 makes when the capital's tag loses on a thin
    margin) starts its next word with a capital. Stops the writer already had, and abbreviations, are left as written."""
    def fix(m):
        word, mark, nxt = m[1], m[2], m[3]
        if word.lower().rstrip(".") in NOT_ENDS or f"{word}{mark} {nxt}" in src:
            return m[0]
        return f"{word}{mark} {nxt[0].upper()}{nxt[1:]}"
    return re.sub(r"(\b[\w.]+)([.!?]) ([a-z]\w*)", fix, out)


TAIL = re.compile(r"[^\w.?!,;:…]*\Z")  # what may follow a text's last word or mark: emoji, closing quotes and brackets, spaces


def no_new_end(src, out, after_stop=False):
    """A sentence that ends without a mark (a chat line, a title, a list item) gets none at its end
    from any edit; a wrong end mark ("it." -> "it?") and stops between sentences are kept. The meaning guard plan (g10): a
    sentence that follows a stop (after_stop: the writer ends the sentence before with one), reads as a sentence, not a label or a list
    item (rules_new.reads_as_sentence), and closes on please or thanks gets a full stop ("...take a look this week please." in a message)."""
    if after_stop and rules_new.reads_as_sentence(src):
        out = no_new_end(src, out)
        t = TAIL.search(out).start()
        return out[:t] + "." + out[t:] if re.search(r"(?i)\b(?:please|thanks|thank you)\Z", out[:t]) else out
    if not re.search(r"\w\Z", src[:TAIL.search(src).start()]):
        return out
    t = TAIL.search(out).start()
    return re.sub(r"(?<=\w)\s?[.?!]+\Z", "", out[:t]) + out[t:]


def no_new_end_demo():
    for src, out, want in [("i love the new version", "i love the new version.", "i love the new version"),
                           ("do u have a cat", "do u have a cat?", "do u have a cat"),
                           ("they never come back 😔", "they never come back. 😔", "they never come back 😔"),
                           ("He said \"hi\"", "He said \"hi.\"", "He said \"hi\""),
                           ("the end", "the end .", "the end"),
                           ("I'm home please call me", "I'm home. Please call me.", "I'm home. Please call me"),
                           ("when I open it.", "when I open it?", "when I open it?"),
                           ("How are you,", "How are you?", "How are you?"),
                           ("today..", "today.", "today.")]:
        assert no_new_end(src, out) == want, (src, no_new_end(src, out))
    please = "Could someone take a look this week please"
    for src, out, after, want in [(please, please + ".", True, please + "."), (please, please + ".", False, please), (please, please, True, please + "."),
                                  (please, please, False, please), ("Let me know if you need anything else thanks 🙂", "Let me know if you need anything else thanks 🙂", True,
                                   "Let me know if you need anything else thanks. 🙂"), ("We should look at it again next week", "We should look at it again next week.", True,
                                   "We should look at it again next week"),
                                  ("ok see you", "ok see you.", True, "ok see you"),
                                  ("- bring the charger and all the cables too", "- bring the charger and all the cables too.", True,
                                   "- bring the charger and all the cables too")]:
        assert no_new_end(src, out, after) == want, (src, after, no_new_end(src, out, after))


LONE_I = re.compile(r"(?<![\w'’@#/.-])(?<!\ba )(?<!\bthe )i(?=['’](?:m|ve|ll|d)\b|[\s,;:!?)]|\.(?:\s|$)|$)")
START = re.compile(r"(^|(\S*?)[.!?]\s+)([\"'(]?)([a-z][a-z'’]*)(?=[\s,;!?)\"]|[.:](?:\s|$)|$)")  # "http://" is no word


def tidy_caps(text):
    """Whether a text otherwise uses capitals: it starts with one, or has a capital "I"."""
    return text.lstrip("\"'“‘([*-_ \t\n")[:1].isupper() or bool(CAP_I.search(text))


def case_rules(out, has_caps, after_stop=False, tidy=True, alien=False):
    """"Everyday mistakes" flags 1 and 9, on a sentence of a text that has capitals somewhere (has_caps) or none.
    9: in text with capitals, a lone lowercase i (and i'm, i've, i'll, i'd) and a lowercase dictionary word after . ? ! get
       capitals: inside the sentence, and at its start when the text has a stop before it (after_stop). A text's first word is
       left (pasted or wrapped text starts mid-sentence: "the branches just as you would..."), and so are words after an
       abbreviation ("e.g. this", "U.S. dollar", "A. Smith", "collab. and"), a sentence in another language ("tots i totes")
       and every sentence start of a text that doesn't otherwise use capitals (tidy: tidy_caps of the whole text).
    1: in text with no capital letter, no edit from any source adds one: all-lowercase chat is the writer's style."""
    from nitpicky_model.spell import CHAT, FLAGS, foreign, known
    if FLAGS["capitals"] and has_caps and not (alien or foreign(out)):
        text = LONE_I.sub(lambda m: "i" if re.match(r"\s+[A-Z]", m.string[m.end():]) else "I", out)  # "Supernatural i Fringe"
        out = START.sub(lambda m: m[0] if not tidy or not m[1] and not after_stop or m[1] and not m[2] or m[2] and (
            m[2].lower() in NOT_ENDS or "." in m[2] or len(m[2]) == 1 or re.fullmatch(r"[a-z]+", m[2]) and m[2] not in CHAT and not known(m[2])) or m[4] in NOT_ENDS or m[4] in CHAT or not known(m[4])
                        else m[1] + m[3] + m[4][0].upper() + m[4][1:], text)
    return out.lower() if FLAGS["lower_guard"] and not has_caps else out


CAP_I = re.compile(r"(?<![\w'’@#/.-])I(?=['’](?:m|ve|ll|d)\b|[\s,;:!?)]|\.(?:\s|$)|$)")
CAP_START = re.compile(r"(?:^|(\S+)[.!?]\s+)([a-z][a-z'’]*)(\S*)")


def cap_starts(src, out, parts=None):
    """The last step on a tier's whole-text output. A lowercase sentence start (the text's first word for
    "i_start", a word after the writer's . ! ? for "stops") gets a capital when src, the writer's text, shows normal capitalization.
    Only a plain lowercase dictionary word, not a chat word, a link, a handle, code or a file name ("iPhone" never matches)."""
    from nitpicky_model.spell import CAP, CHAT, known
    parts = CAP if parts is None else parts
    if not parts:
        return out
    has_i = bool(CAP_I.search(src)) and not LONE_I.search(src)

    def fix(m):
        word, rest = m[2], m[3]
        if not re.fullmatch(r"[,;:!?)\"]*\.?", rest) or not known(word) or word in CHAT:  # "www.site.com", "readme.md", "http://"
            return m[0]
        if rules_new.RULES["gate_cap"] and not rules_new.reads_as_sentence(rules_new.line_at(out, m.start(2))):
            return m[0]  # A short one-sentence line is a label or list item, no capital
        if m[1] is None:
            ok = m.start() == 0 and "i_start" in parts and has_i
        else:
            ok = "stops" in parts and (has_i or src[:1].isupper()) and not (
                m[1].lower().rstrip(".") in NOT_ENDS or "." in m[1] or len(m[1]) == 1)
        return m[0][:m.start(2) - m.start()] + word[0].upper() + word[1:] + rest if ok else m[0]
    out = CAP_START.sub(fix, out)
    if parts & {"proper", "seasons"} and not LONE_I.search(src) and (CAP_I.search(src) or re.match(r"[^A-Za-z]*[A-Z]", src)):
        out = proper_caps(out, parts)
    return out


PROPER = re.compile(r"(?<![\w@#/\\.'’:=<>`$&+~-])([A-Za-z]+)(?=(?:['’]s)?(?:[\s,;!?)\"”]|[.:](?:\s|$)|$))")
QUOTES = "\"'“”‘’`"


def proper_caps(out, parts):
    """CAP2 (spell.CAP parts "proper", "seasons"; cap_starts has checked the writer's capitalization)."""
    from nitpicky_model.spell import CAP_LOWER, proper_words
    names = proper_words()

    def fix(m):
        w, s, e = m[1], m.start(), m.end()
        if out[:s].count("`") % 2 or out[s - 1:s] in QUOTES and out[s - 1:s] and out[e:e + 1] in QUOTES and out[e:e + 1]:
            return w
        prev = (re.findall(r"\S+", out[:s]) or [""])[-1]
        if "proper" in parts and w.islower() and w in names:
            return w if prev in ("north", "south", "east", "west", "new") else names[w]
        if "seasons" in parts and w.istitle() and w.lower() in CAP_LOWER and re.fullmatch(r"[a-z]+,?", prev):
            nxt = re.match(r"(?:['’]s)?\s*(\S?)", out[e:])[1]
            line = out[out.rfind("\n", 0, s) + 1:out.find("\n", e) if "\n" in out[e:] else len(out)]
            long = re.findall(r"[A-Za-z]{4,}", line)
            if not (nxt.isupper() or nxt.isdigit()) and sum(x[0].isupper() for x in long) * 2 <= len(long):
                return w.lower()
        return w
    return PROPER.sub(fix, out)


def quote_demo():
    """The quote guard's one exception (python -m nitpicky_eval.easy_merge quote)."""
    gone = lambda src, new: drops_trailing_quote(src, {"start": new[0], "end": new[1], "replacement": new[2]})
    assert gone('she says. "', (9, 11, ""))                    # the lone quote after the stop goes
    assert gone('she says. "', (8, 11, "."))                   # an edit that spans the stop too
    assert not gone('she says."', (9, 10, ""))                 # a quote against the stop closes a quotation
    assert not gone('she says. "', (0, 3, "He"))               # another edit is not the exception
    assert not gone('He said "go. no', (7, 8, ""))             # a quote inside the sentence
    old = QUOTE_TRAIL["on"]
    try:
        for on in (True, False):
            QUOTE_TRAIL["on"] = on
            kept = merge('she says. "', 'she says.', None, quote_guard=True)
            assert (kept == "she says.") == on, (on, kept)
    finally:
        QUOTE_TRAIL["on"] = old
    print("quote demo ok")


def capital_demo():
    assert capital_after_new_stop("I called him twice he never answered.", "I called him twice. he never answered.") == "I called him twice. He never answered."
    assert capital_after_new_stop("see e.g. this", "see e.g. this") == "see e.g. this"
    assert capital_after_new_stop("it ends. then more", "it ends. then more") == "it ends. then more"  # the writer's own


# Verbs that agree with their subject, the subjects that take the plural one, and "Where you going": merge's misread()
TO_ING = set("forward used close closer committed dedicated addicted opposed accustomed devoted objected object admitted resorted".split())  # their "to" takes an -ing form ("I look forward to seeing you")
MONTHS = set("January February March April May June July August September October November December".split())
DAY = re.compile(r" \S+ (?:the )?[0-9]{1,2}(?:st|nd|rd|th)?\b")  # a month and its day: "febuary 3rd"
AGREES = {"am", "is", "are", "was", "were", "has", "have", "do", "does", "don't"}
PLURAL_SUBJECTS = {"i", "you", "we", "they"}
THIRD_S = re.compile(r" (?:[a-z]+ ){0,2}[a-z]+sss\b", re.I)
ASKS_WHERE = re.compile(r" (?:you|they|we) (?:[a-z]+ing|go|went|live|lived|put|get|got|find|found|work|worked|buy|bought|come|came|eat|ate|stay|stayed|see|saw|keep|kept|park|parked|sleep|slept)\b", re.I)
PLURAL_OF = re.compile(r"\b(?:neither|either|none) of (?:my|the|his|her|our|your|their|these|those) \Z", re.I)


def merge(src, base, easy, spelling=False, runon=False, comma=None, quote_guard=False, sound=None, easy_kinds=None, possessive=None,
          voice_guard=False, doc=None, spell_guard=False, after_stop=False, trace=None):
    """quote_guard: no edit adds or removes a quote mark. In the extension, which edits sentences inside a paragraph, a stray quote at
    a sentence's edge belongs to the next one (blind test #8, #31). Off for benchmark scoring: CWEB's sentences are cut mid-quote and
    both its annotators delete or move the stray mark (on cweb-tune the guard costs 0.032 F0.5 over 10 such sentences).
    sound: the sound-alike head's edits for src (nitpicky_model.soundalike), added where nothing else edits; easy_kinds: a test of
    which easy-model edits to keep (default: sound-alikes and run-on splits), e.g. run-on splits only when the head does sound-alikes.
    voice_guard: the thorough mode's guard (voice_held): such edits of the main model are left out (the extension offers them).
    after_stop: the sentence follows a . ? ! in the text (case_rules).
    trace: a provenance.Trace of src; every step below tells it which rule changed the text (it changes nothing)"""
    trace = trace or provenance.NULL
    # Rule toggles (nitpicky_model.rules.ON): a layer switched off sees no input; a guard switched off is not asked
    on = rules.ON
    quote_guard, voice_guard = quote_guard and on["quote-marks"], voice_guard and on["dialect"]
    base = base if on["grammar-model"] else src
    easy = easy if on["easy-model"] else None
    sound = sound if on["soundalike"] else None
    possessive = possessive if on["possessive"] else None
    same_quotes = lambda e: not quote_guard or quotes(src[e["start"]:e["end"]]) == quotes(e["replacement"]) or (
        QUOTE_TRAIL["on"] and drops_trailing_quote(src, e))
    cands = [c for c in sound or [] if "p" in c]
    from nitpicky_model.spell import FLAGS, foreign, keeps_affix, known
    # PF1: no model edit drops an affix ("affix"); in a sentence in another language, none changes a word the dictionary lacks
    alien = FLAGS["foreign"] and foreign(src)
    from nitpicky_model import spell
    text = " ".join(getattr(doc[0], "texts", [src])) if doc is not None else src
    if "foreign_text" in spell.SP:  # SP1: the whole message in another language ("Me declaro mestiza")
        alien = alien or foreign(text, spell.SP_FOREIGN_MIN)
    same_quotes = lambda e, q=same_quotes: q(e) and (not FLAGS["affix"] or keeps_affix(src[e["start"]:e["end"]], e["replacement"])) and not (
        alien and not all(known(w) for w in WORD.findall(src[e["start"]:e["end"]]))) and not (
        spell.SP and any(spell.sp_leave(w, text) and not spell.sp_same(w, e["replacement"]) for w in WORD.findall(src[e["start"]:e["end"]]))
    ) and not rules_new.edit_gated(src, e)  # Gates (b) a/an by sound, (c) repeated words, (d) discourse markers (all off)
    spelling = spelling and not alien
    spells = spelling and on["spelling"]
    # Flag 10: on a word missing from the dictionary, the spelling layer's sure fix goes first, so a model's guess
    # there ("maner" -> "way", later dropped by a filter) can't block "manner".
    first = spelling_edits(src, [], doc=doc, guard=spell_guard, last=False) if spells and FLAGS["spell_first"] else []
    # SPELL_FIRST "nonword": only where the model's own replacement isn't a word ("dotn" -> "n't"); "all": every clash.
    from nitpicky_model.spell import SPELL_FIRST
    word = lambda w: known(w) and w.lower() not in ("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")  # a clitic alone is no word
    junk = lambda e: SPELL_FIRST == "all" or not all(word(w) for w in re.findall(r"[A-Za-z']+", e["replacement"]) or ["-"])
    over = lambda e, f: e["start"] < f["end"] and f["start"] < e["end"] or e["start"] == f["start"]
    raw = span_edits(src, base)
    if rules_new.RULES["gate_repeat"] and any(rules_new.drops_pair(src, e) for e in raw):
        raw = []  # The model deleted both copies of a repeated word, so its other edits of this sentence are not trusted
    raw = words_apart(src, raw, known)
    main = [agree(src, unglue(src, keeps_be(src, e)), cands) for e in raw if same_quotes(e) and not (voice_guard and voice_held(src, e))]
    # provenance.py: the rule of each edit; a model edit that only passes the quote guard through rule "stray-quote"'s exception is that rule's
    stray = lambda e: quote_guard and QUOTE_TRAIL["on"] and quotes(src[e["start"]:e["end"]]) != quotes(e["replacement"])
    main = [{"rule": "stray-quote" if stray(e) else "grammar-model", **e} for e in main]
    # the layer's fix keeps the typo's ending, or the model has another word for it ("reqquest" -> "ask for")
    kept_ending = lambda e, f: (e["start"], e["end"]) == (f["start"], f["end"]) and (
        spell.own_ending(src[e["start"]:e["end"]], e["replacement"], f["replacement"]) or swaps_words(src[e["start"]:e["end"]], e["replacement"]))
    first = [f for f in first if not any(over(e, f) and not junk(e) and not kept_ending(e, f) for e in main)]  # a model's real word keeps its span
    first = [{**f, "rule": "spell-first" if any(over(e, f) for e in main) else "spelling"} for f in first]  # "spell-first": it took a model's edit's place
    # semi, split and the apostrophe rule: sure fixes, before the spelling layer and over the models; a contraction fix inside a
    # larger model edit goes into that edit instead ("disappeared thats" -> "disappeared. Thats" keeps its stop)
    has_caps = bool(doc[1]) if doc is not None else any(c.isupper() for c in src)  # the lower guard's test (also used at the end)
    pre, main, first = rules_new.fold_contractions(src, rules_new.pre_edits(src, has_caps), main, first)
    pre = rules_new.keep_model_capital(src, pre, main + first)  # The apostrophe fix keeps a capital the model gave the same word
    phrases = rules_new.phrase_edits(src, has_caps, main + first)
    pre = [p for p in pre if not (src[p["start"]:p["end"]].lower() in rules_new.irregular_table() and any(over(p, e) for e in phrases))]  # "a womans hat" is "a woman's hat", not "a women hat"
    table = [e for e in phrases if not any(over(p, e) for p in pre)]  # G3b, G3c: the table's fixes, over the models'
    pre, main = pre + table, [e for e in main if not rules_new.echoes(src, e, table)]
    first = pre + [f for f in first if not any(over(p, f) for p in pre)]

    def misread(e):
        """The model read the misspelled word: its "is" for "are" after "Yuo" agrees with nothing once that is "You". And "Where you going?" asks where, not were."""
        old, new = src[e["start"]:e["end"]].lower(), e["replacement"].lower()
        rest, tail, after = src[e["end"]:], new.rstrip(), e["start"] + len(old.rstrip()) + 1
        adds = lambda a: tail == old.rstrip() + a
        before = src[:e["start"]].lower().split()
        if (new == old + "'s" and rest.lstrip().startswith("ap") and "oint" in rest  # "a dentist appointment" is right as it is
                or old.endswith("s") and new == old[:-1] + "'s" and (rest.startswith(" them")  # "the rules themselves"
                    or PLURAL_OF.search(src[:e["start"]])  # "neither of my brothers like", not "brother's"
                    or any(f["end"] + 1 == e["start"] and f["replacement"].endswith(("these", "those")) for f in first))  # "do these words mean", not "word's"
                or old in ("thats", "whats", "hes", "shes", "theres", "wheres", "whos", "heres") and new == old[:-1]  # "thats fine" is "that's fine", not "that fine"
                or new and any(w in spell.IN_LIST["slang"] and w not in new for w in old.split(" "))
                or (adds(" a") or adds(" an")) and any(f["start"] == after for f in phrases)  # "gave me sum money": no "a" before the table's "some"
                or (adds(" do") or adds(" did")) and any(f["start"] in (e["end"], e["end"] + 1) for f in phrases)  # "I not know": the table adds the "do"
                # "and why did she gave her away": one fix is enough, the table's "give"
                or old.strip() == "did" and not new.strip() and any(e["end"] <= f["start"] <= e["end"] + 8 for f in phrases)
                # "be quite please" and "ask a questions", where the table's fix leaves "please" and "a" right
                or old == "please" and new == "pleased" and any(f["end"] + 1 == e["start"] for f in phrases)
                or not new.strip() and old.strip() in ("a", "an") and any(f["start"] in (e["end"], e["end"] + 1) for f in phrases)
                or old in AGREES and new in AGREES and THIRD_S.match(rest)  # "your addresss" is one address
                or old == "on" and new == "on a" and rest.startswith(" safari")
                or old == "to" and new == "too" and spell.name_next(rest)  # "move it to thrusday": no "too" before a name
                # "in febuary 1998": "on" is for a day
                or old == "in" and new == "on" and any(f["start"] == e["end"] + 1 and f["replacement"] in MONTHS for f in first) and not DAY.match(rest)
                # "I want to go to spaen": no "a Spain"
                or any(adds(a) and any(f["start"] == after and spell.is_name(f["replacement"]) and not (a == " the" and f["replacement"].endswith("s")) for f in first)
                       for a in (" a", " an", " the"))
                # "uncomfortable to leave": "leaving" would take the "to" away too; it only follows "looking forward to" and the like
                or new.endswith("ing") and not old.endswith("ing") and before[-1:] == ["to"] and not set(before[-2:-1]) & TO_ING
                # "He is lisening": nothing is wrong with "is" once the word after it is "listening"
                or not new.strip() and old.strip() in AGREES and any(e["end"] <= f["start"] <= e["end"] + 1 and f["replacement"].endswith("ing") for f in first)):
            return True
        return old == "where" and new == "were" and bool(ASKS_WHERE.match(src[e["end"]:])) or old in AGREES and new in AGREES and any(
            f["end"] + 1 == e["start"] and f["replacement"].lower() in PLURAL_SUBJECTS for f in first)
    # "However their are": the table and the model both add the comma
    main = [e | {"replacement": e["replacement"][1:]} if e["replacement"].startswith(",") and any(f["end"] == e["start"] and f["replacement"].endswith(",") for f in first) else e for e in main]
    kept = rules_new.mend(src, first + [e for e in main if not misread(e) and not any(over(e, f) for f in first)])
    taken = [(e["start"], e["end"]) for e in kept]
    free = lambda e: not any(e["start"] < b and a < e["end"] or e["start"] == a for a, b in taken)
    for e in rules_new.whose_edits(src) if on["soundalike"] else []:  # "Who's car is" -> "Whose car is"
        if not misread(e) and free(e):
            kept.append(e)
            taken.append((e["start"], e["end"]))
    for e in sound or []:
        if not misread(e) and free(e) and sound_ok(src, e) and ("p" not in e or e["p"] >= head_threshold(e["set"])):
            e = {k: e[k] for k in ("start", "end", "replacement")} | {"rule": "soundalike"}
            kept.append(e)
            taken.append((e["start"], e["end"]))
    for e in possessive or []:  # The possessive head's edits (already above its threshold), where nothing else edits
        if free(e) and not misread(e) and src[e["start"] - 1:e["start"]] != "-" and src[e["end"]:e["end"] + 1] != "-":
            e = {k: e[k] for k in ("start", "end", "replacement")} | {"rule": "possessive"}
            kept.append(e)
            taken.append((e["start"], e["end"]))
    before = lambda e: (re.findall(r"[\w']+", src[:e["start"]]) or [""])[-1]
    for e in (agree(src, unglue(src, e), cands) for e in span_edits(src, easy) if same_quotes(e)) if easy is not None else []:
        kind = easy_kinds or easy_kind
        if (kind(src[e["start"]:e["end"]], e["replacement"]) if easy_kinds else kind(src[e["start"]:e["end"]], e["replacement"], before(e), src[e["end"]:])) and not misread(e) and free(e) and not rules_new.echoes(src, e, table):
            if e.get("rule") != "soundalike":  # a run-on split by a lone stop is rule "split-stops", the easy model's other edits "easy-model"
                lone = SPLIT_STOPS["on"] and lone_stop(src[e["start"]:e["end"]], e["replacement"], before(e), src[e["end"]:])
                e = {**e, "rule": "split-stops" if lone else "easy-model"}
            kept.append(e)
            taken.append((e["start"], e["end"]))
    if spelling:
        if on["spelling"]:  # E2: document counts and the typo guard
            # an edit that only gives a word its capital doesn't stop the word's fix ("wat" -> "Wat": "What")
            capital = lambda e, old: re.fullmatch("[A-Za-z]+", old) and old != e["replacement"] and old.lower() == e["replacement"].lower()
            capitals = [e for e in kept if capital(e, src[e["start"]:e["end"]])]
            kept = [e for e in kept if e not in capitals]
            spelled = spelling_edits(src, [(e["start"], e["end"], e["replacement"]) for e in kept], doc=doc, guard=spell_guard)
            for c in capitals:
                f = next((f for f in spelled if c["start"] < f["end"] and f["start"] < c["end"]), None)
                if f:
                    f["replacement"] = f["replacement"][:1].upper() + f["replacement"][1:]
                else:
                    kept.append(c)
            kept += spelled
        if FIX_CONTRACTIONS:
            kept += contraction_edits(src, [(e["start"], e["end"]) for e in kept])
    # "how old is you brother": once "you" is "your", nothing asks for "are"
    old = lambda e: src[e["start"]:e["end"]].lower()
    your = {e["start"] for e in kept if old(e) == "you" and e["replacement"].lower() == "your"}
    kept = [e for e in kept if not (e["end"] + 1 in your and (old(e), e["replacement"].lower()) in (("is", "are"), ("was", "were")))]
    trace.edits(kept)
    out = " ".join(apply_edits(src, sorted(kept, key=lambda e: e["start"])).split())
    trace.step(out)
    if not tokenized(src):  # raw text: a split run-on is "tires. The", not "tires . The" (tokenized benchmarks keep theirs)
        out = TOKENIZED.sub(r"\1", out)
        if " - " not in src:
            out = NUMBER_HYPHEN.sub(lambda m: f"{m[1]}-{m[2]}" + ("-" if m[3] else ""), out)
        trace.step(out)
        if on["spacing"]:
            out = spacing(out)
            trace.step(out, "spacing")
    if ".." not in src:  # the base model's stop and the easy model's split at the same place ("people.. In")
        out = re.sub(r"(?<!\.)\.\.(?!\.)", ".", out)
    out = capital_after_new_stop(src, out)
    trace.step(out)
    if out != src:  # the table again, on the words the other fixes made: "yuor welcome" -> "your welcome" -> "you're welcome"
        out = apply_edits(out, [e for e in rules_new.phrase_edits(out, has_caps, []) if e["rule"] == "phrases"])
        trace.step(out, "phrases")
    if comma is not None:
        out = comma_edits(src, out, comma)
    out = runons().fix(out) if runon else out
    trace.step(out, "run-ons")
    if FLAGS["final_stop"]:
        out = no_new_end(src, out, after_stop)
        trace.step(out, "final-stop")
    for fix, name in ((rules_new.too_fix, "too"), (rules_new.dup_fix, "dup"), (rules_new.than_fix, "than")):  # too -> to, a doubled word, that -> than
        out = fix(out)
        trace.step(out, name)
    has_caps = bool(doc[1]) if doc is not None else any(c.isupper() for c in src)
    out = case_rules(out, has_caps, after_stop, tidy_caps(text), alien)
    trace.step(out, "capitals" if has_caps else "lower-guard")
    return out


def main(base_name=BASE):
    """Tuning sets, CoNLL, BEA, fiction and casual for: the browser model, + easy-fix boost, + spelling layer. Over-editing counts
    changes beyond added standard commas (nitpicky_eval.voice.only_added_commas)."""
    from .voice import only_added_commas
    norm = lambda s: " ".join(s.split())
    names = ("browser", "+ easy boost", "+ spelling", "+ commas", "+ run-ons, head")
    print(f"{'set':<14}" + "".join(f"{n:>14}" for n in names) + "   correct (or all, for fiction/casual) changed beyond commas")
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        inputs = read_lines(Path(f"runs/{base_name}.{bench}.filtered.input.txt"))
        base = read_lines(Path(f"runs/{base_name}.{bench}.filtered.txt"))
        easy = read_lines(Path(f"runs/{EASY}.{bench}.filtered.txt"))
        comma = read_lines(Path(f"runs/{COMMA}.{bench}.filtered.txt"))
        systems = [base, [merge(s, b, e) for s, b, e in zip(inputs, base, easy)], [merge(s, b, e, True) for s, b, e in zip(inputs, base, easy)],
                   [merge(s, b, e, True, False, c) for s, b, e, c in zip(inputs, base, easy, comma)],
                   [merge(s, b, e, True, True, c, sound=h) for s, b, e, c, h in zip(inputs, base, easy, comma, sound_edits(bench, inputs))]]
        beyond = lambda s, o: norm(o) != norm(s) and not only_added_commas(s.split(), o.split())
        if bench in ("voice", "casual"):
            print(f"{bench:<14}" + " " * 70 + "   " + " / ".join(f"{sum(beyond(s, o) for s, o in zip(inputs, outs)) / len(inputs):.1%}" for outs in systems))
            continue
        ref = BENCHMARKS[bench]
        srcs, clean = read_m2(ref)
        memo, f05, touched = {}, [], []
        for outs in systems:
            with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
                f.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
            f05.append(score(f.name, ref)["f0.5"])
            Path(f.name).unlink()
            touched.append(sum(c and beyond(r, o) for c, o, r in zip(clean, outs, inputs)) / max(sum(clean), 1))
        print(f"{bench:<14}" + "".join(f"{x:>14.4f}" for x in f05) + "   " + " / ".join(f"{x:.1%}" for x in touched))


def easy_test(base_path="data/job-gector/out/debertabase-g8-best"):
    """The easy-mistakes test (eval_sets/easy_mistakes.jsonl) for the browser tier: the browser model, + easy-fix boost, + spelling.
    For the spelling layer, a word the writer can fix from a list of choices counts as "offered"."""
    import json
    from collections import defaultdict

    from rapidfuzz.distance import Levenshtein

    from nitpicky_model.tagger import Tagger

    from .switch import outputs
    rows = [json.loads(line) for line in Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    settings = {"keep_confidence": 0.0, "min_error_prob": 0.6}
    base = outputs(Tagger(base_path, "data/gector/verb-form-vocab.txt"), texts, settings)
    easy = outputs(Tagger("data/job-gector/out/debertabase-g8-easybig-best", "data/gector/verb-form-vocab.txt", max_length=128), texts, settings)
    comma = outputs(Tagger(COMMA_PATH, "data/gector/verb-form-vocab.txt"), texts, settings)
    systems = {"browser": base, "+ easy boost": [merge(t, b, e) for t, b, e in zip(texts, base, easy)],
               "+ spelling": [merge(t, b, e, True) for t, b, e in zip(texts, base, easy)],
               "+ commas": [merge(t, b, e, True, False, c) for t, b, e, c in zip(texts, base, easy, comma)],
               "+ run-ons, head": [merge(t, b, e, True, True, c, sound=h) for t, b, e, c, h in zip(texts, base, easy, comma, sound_edits("easy", texts))]}
    norm = lambda s: " ".join(s.split())
    for name, outs in systems.items():
        k = defaultdict(lambda: defaultdict(int))
        for r, w, c in zip(rows, outs[:len(rows)], outs[len(rows):]):
            v = ("fixed" if norm(w) == norm(r["right"]) else
                 "partly" if Levenshtein.distance(norm(w), norm(r["right"])) < Levenshtein.distance(norm(r["wrong"]), norm(r["right"])) else "missed")
            for kind in (r["kind"].split("_")[0], "ALL"):
                k[kind][v] += 1
                k[kind]["alarm"] += norm(c) != norm(r["right"])
                k[kind]["n"] += 1
        parts = ", ".join(f"{kind} {k[kind]['fixed']}/{k[kind]['n']}" for kind in ("sound", "spelling", "runon", "comma"))
        n_long = sum(1 for r, w in zip(rows, outs[:len(rows)]) if r["kind"] == "runon_long" and max(map(len, map(str.split, re.split(r"[,.;:!?]", w)))) >= 25)
        parts += f" | long run-ons left: {n_long}"
        print(f"{name:<14} fixed {k['ALL']['fixed']}/{k['ALL']['n']} (partly {k['ALL']['partly']}), false alarms {k['ALL']['alarm']} | {parts}")


def final():
    """Held-out tests (scored once) for the full browser tier: browser model + easy boost + sound-alike and possessive heads + spelling +
    contractions + run-on marks (quote guard off, as for every benchmark; see merge). The comma model was dropped (it did not help). The easy model
    is gector-easybig (128 pieces). The BEA test file is nitpicky_eval.tier_bea_test."""
    easy_name = "gector-easybig"
    for bench in ("cweb-test", "gmeg-wiki"):
        inputs = read_lines(Path(f"runs/{BASE}.{bench}.filtered.input.txt"))
        merged = [merge(s, b, e, True, True, sound=h, possessive=p)
                  for s, b, e, h, p in zip(inputs, read_lines(Path(f"runs/{BASE}.{bench}.filtered.txt")),
                                           read_lines(Path(f"runs/{easy_name}.{bench}.filtered.txt")), sound_edits(bench, inputs),
                                           possessive_edits(bench, inputs))]
        ref = BENCHMARKS[bench]
        srcs, clean = read_m2(ref)
        out = Path(f"runs/browser-tier.{bench}.filtered.m2")
        out.write_text("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, merged)) + "\n\n", encoding="utf-8", newline="\n")
        Path(f"runs/browser-tier.{bench}.filtered.txt").write_text("\n".join(merged) + "\n", encoding="utf-8", newline="\n")
        Path(f"runs/browser-tier.{bench}.filtered.input.txt").write_text("\n".join(inputs) + "\n", encoding="utf-8", newline="\n")
        s = score(out, ref)
        norm = lambda x: " ".join(x.split())
        touched = sum(c and norm(o) != norm(r) for c, o, r in zip(clean, merged, inputs)) / max(sum(clean), 1)
        print(f"{bench}: F0.5 {s['f0.5']:.4f} (P {s['precision']:.3f} R {s['recall']:.3f}), correct changed {touched:.1%} -> {out}")


if __name__ == "__main__":
    import sys
    {"final": final, "easy": easy_test, "spelldoc": spelling_doc_demo, "pf": no_new_end_demo, "quote": quote_demo}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
