"""Clean-up B, the reference. Raw speech text in, text in the writer's own words out.

Level "a" returns the text as said. Level "b" (and "c", which is b plus the rewriter, done by the caller) does only this:
  1. fillers (um, uh, er, erm, hmm, mm) are dropped;
  2. "scratch that" drops the sentence before it (or, with no sentence mark, the words before it); an "actually", "okay", "ok" or "please" said before it is not such a word.
     It is the command only as its own sentence or opening a sentence or clause, never as the verb of an ordinary clause ("we should scratch that plan", "I'd scratch
     that off the list", "scratch that idea"): see _scratch_command;
  3. a word straight after itself is dropped, for I, the, a, an, to, of, and, it, we only (never that, had, very, no; nor you, is, in: "I told you you were right", "What it is is a mess", "Come in in a minute");
     speech models put a comma between the two ("I, I think"): that is read too, for I, the, a, an, of, and, we only, and "a" in lower case only
     (never to, it, is, you, in: "had to, to keep", "Thank you, you were great", "I like it, it works"), and never before "mean" ("I, I mean, it's fine");
  4. self-corrections "X, no, Y", "X, sorry, Y" and "X, I mean Y": X and Y have the same number of words (1 to 3) and the same kind
     (number, day, month, name, or noun phrase); anything else is left alone ("I said no, Tuesday works", "no, I mean it").
     Speech models also write them without the comma after the marker or with a stop before it; then the rule is stricter:
     Y must end its sentence, and with no comma after "no"/"sorry" the kind must be a day, month, number or name (a noun only after a
     determiner): "Tuesday, no Wednesday." "Monday. Sorry, Wednesday." "the train, no the bus." but not "I like dogs, no cats."; and a bare no/sorry after a stop
     ("Thanks, Anna. Sorry Ben." "The party starts at eight. No one.") is never one;
  5. only when something changed: spaces and commas tidied, and the first letter capitalised (a text with nothing to clean is returned as said);
  6. `grammar(text)`, when given, returns suggestions {start, end, replacement, rule}; only those whose rule is in GRAMMAR_KINDS are applied.
  7. titles ("Mr", "Mrs", "Ms", "Dr", "Prof", "St") get a period or not by the dialect (us, ca: "Mr."; uk, au: "Mr") and never end a sentence, nor do "e.g.", "i.e.", "vs" (or
     "etc." before a lower-case word) or a stop inside a number or address ("3.5", "example.com"): in b and c, not a;
  8. a "scratch that" with nothing before it in the dictation is kept as its own sentence: the command layer below takes it (the previous dictation goes).
The same steps, word for word, are in extension/public/dictation-cleanup.js and desktop/engine/src/dictation.rs; test_dictation_parity.py holds them equal.

Voice commands and email layout (Layer 1), the second phase, run by the apps on the cleaned text with what they know of the field:
  commands(text, prev)         whole-sentence commands on the dictated text: new line, new paragraph, delete that, delete the last word / sentence, delete everything
                               after X, replace X with Y, delete X, change X to Y, undo. `prev` is the previous dictation, passed only while it is still in the field unchanged.
  layout(text, before, on)     a greeting (only when nothing is before the caret) and a sign-off, laid out as an email.
  finish(text, level, ...)     both, and nothing at level "a". dictate(...) is clean then finish.
Results: {text, prev, notes, undo, undone}. `undo`: "undo" said with no command of this dictation to undo (the app reverts its own last one). `undone`: the same
dictation without its last changing command (what Undo puts back), or None.
"""
import re

# The rules.json ids clean-up B accepts from the grammar model: the five error kinds.
#   spelling   -> "spelling"       (the spelling layer)
#   punctuation -> "spacing"       (space and marks around punctuation)
#   capitals   -> "capitals"       (capitals after full stops; never "cap1", the optional capital at the start)
#   agreement  -> "grammar-model"  (the grammar model's own edits: subject and verb, articles)
#   verb form  -> "overreg"        (wrong past tenses and plurals)
# Never: run-ons (run-ons, split-stops, long-sentences), style or tone (formal-tone, ai-words, word-swaps), CAP1, or a rule the writer turned off.
GRAMMAR_KINDS = ("spelling", "spacing", "capitals", "grammar-model", "overreg")

_FUNC = set("""a an the this that these those my your his her its our their to of in on at for with by from about into around after before over
under between through until till since during near off up down out like than and or but so if as because when while what which who where how why is are
was were be been am will would can could should may might must have has had do does did not no yes yeah okay ok well maybe i you he she it we they me
him us them there here then now please thanks also just only really very much more most too again still even all any some let's""".split())
_DISCOURSE = {"okay", "ok", "well", "yes", "yeah", "no"}  # function words a comma may stay after: "Okay, let's go"
_DET = {"the", "a", "an", "my", "your", "his", "her", "our", "their", "this", "that", "these", "those"}
_NUM = set("""zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen
twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million""".split())
_UNITS = {"am", "pm", "o'clock", "percent"}
_DAYS = set("monday tuesday wednesday thursday friday saturday sunday today tomorrow yesterday tonight".split())
_DAYPART = {"morning", "afternoon", "evening", "night"}
_MONTHS = set("january february march april may june july august september october november december".split())
_TOKEN = r"[A-Za-z0-9][A-Za-z0-9'’:\-]*"

_FILL = re.compile(r"(^|[.!?][\"')\]]*\s+)?(,\s*)?\b(um|uh|erm|er|hmm|mm)\b(\s*,)?", re.I)
_LIVE_FILL = re.compile(r"(,\s*)?\b(?:um|uh|erm|er|hmm|mm)\b(\s*,)?", re.I)
_SCRATCH = re.compile(r"\bscratch that\b[\s,.!?]*", re.I)
_LEAD_WORDS = re.compile(r"^[\s\x01]*(?:(?:actually|okay|ok|please|nitpicky)\b[\s,]*)+", re.I)  # said before "scratch that": not words it takes with it
_SEGMENT = re.compile(r"[^.!?]*[.!?]+\s*|[^.!?]+")
_REPEAT = re.compile(r"\b(I|the|a|an|of|and|we)(?:\s+\1\b|,\s+\1\b(?!\s+mean\b))+|\b(to|it)(?:\s+\2\b)+", re.I)
_MARK = re.compile(r"([,.])\s*(?:(no|sorry)\b(,?)|I mean,?)\s+", re.I)
_CLAUSE_END = re.compile(r"\s*(?:[.!?]|$)")


def _first(m):
    if (m.group(1) or "").lower() == "a" and not re.fullmatch(r"a(?:,?\s+a)+", m.group(0)):
        return m.group(0)  # "a" is matched in lower case only: "Plan A, a cheaper one" is the writer's
    return m.group(1) or m.group(2)


def _is_func(w):
    adverb = w[:1].islower() and w.endswith("ly")  # a name like Emily is not one
    w = w.lower()
    return w in _FUNC or adverb or re.search(r"n't$|'(?:ll|re|ve|d|m)$", w) is not None


def _fillers(text):
    def repl(m):
        start, lead = m.group(1), m.group(2)
        if start is not None:
            return start + "\x01"  # the word after it starts a sentence: capitalised in the tidy
        if lead is not None:
            follows = text[m.end():].lstrip()[:1]
            last = re.search(r"([A-Za-z0-9'’]+)$", text[:m.start()])
            if follows and follows not in ".!?,;:" and last and (not _is_func(last.group(1)) or last.group(1).lower() in _DISCOURSE):
                return ","
        return ""
    return _FILL.sub(repl, text)


# A stop that is not the end of a sentence: after a title, e.g. / i.e. / vs, in a number or an address. Kept as \x04 while the text is read, put back after.
_ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof)\.(?=\s+[A-Za-z])|\bSt\.(?=\s+[A-Z])|\be\.g\.|\bi\.e\.|\bvs\.|\betc\.(?=\s+[a-z0-9])|\.(?=[A-Za-z0-9])")
_TITLE = re.compile(r"\b(Mr|Mrs|Ms|Dr|Prof|St)(\.?)(?=\s+[A-Z])")


def _protect(text):
    return _ABBR.sub(lambda m: m.group(0).replace(".", "\x04"), text)


def _titles(text, dialect):
    dot = "." if dialect in ("us", "ca") else ""
    return _TITLE.sub(lambda m: m.group(1) + dot, text)


# A word right before "scratch that" that makes "scratch" the verb of an ordinary clause ("we should scratch that plan", "I'd scratch that off the list").
_VERB_BEFORE = set("to should would will can could must may might shall you i we they he she it not never just also then gonna let's".split())


def _scratch_command(seg, m, prev):
    """Whether this "scratch that" is the command: its own sentence, or opening a sentence or clause. Before it a word that makes it a verb ("to", "should", "I'd") says
    it is not. With a stop or comma (or the end) after it, that is enough; without one it must be followed by what restates the sentence before ("The box is red scratch that
    the box is blue"): the next word is one of that sentence's words ("scratch that idea" is not)."""
    before = _LEAD_WORDS.sub("", seg[:m.start()], count=1)
    after = seg[m.end():]
    start = not re.sub(r"[\s\x01,.;:!?-]", "", before)
    words = re.findall(r"[a-z0-9']+", before.lower())
    if not start and words:
        last = words[-1]
        if last in _VERB_BEFORE or re.search(r"n't$|'(?:d|ll|ve|re)$", last):
            return False
    if re.search(r"[,.!?]", m.group(0)) or not after.strip():
        return True
    nxt = re.match(r"\s*([A-Za-z0-9']+)", after)
    return bool(nxt) and nxt.group(1).lower() in set(words if not start else re.findall(r"[a-z0-9']+", prev.lower()))


def _scratch(text):
    out, queue = [], _SEGMENT.findall(text)[::-1]
    while queue:
        seg = queue.pop()
        m = next((x for x in _SCRATCH.finditer(seg) if _scratch_command(seg, x, out[-1] if out else "")), None)
        if not m:
            out.append(seg)
            continue
        if not re.sub(r"[\s\x01,.;:!?-]", "", _LEAD_WORDS.sub("", seg[:m.start()], count=1)):
            if out:
                out.pop()  # nothing before it in its sentence: the sentence before goes
            else:
                out.append("Scratch that. ")  # nothing before it in the dictation: the command layer removes the previous dictation
        after = seg[m.end():]
        if after.strip():
            queue.append(after)
    return "".join(out)


def _cls(toks, prev_ok):
    """The kind of a 1 to 3 word phrase, or None. prev_ok: a word comes before it in its sentence (a name at the start of a sentence is not one)."""
    t0 = toks[0].lower()
    isnum = lambda w: w.lower() in _NUM or re.fullmatch(r"\d[\d:]*", w) is not None or all(p in _NUM for p in w.lower().split("-"))
    if isnum(toks[0]):
        rest = toks[1:]
        while rest and not (isnum(rest[-1]) or rest[-1].lower() in _UNITS) and rest[-1].islower() and not _is_func(rest[-1]):
            rest = rest[:-1]  # the counted words at the end: "four tickets", "ten minutes late"
        return "number" if all(isnum(w) or w.lower() in _UNITS for w in rest) else None
    if t0 in _DAYS:
        return "day" if all(w.lower() in _DAYPART for w in toks[1:]) else None
    if t0 in _MONTHS:
        return "month" if all(re.fullmatch(r"\d+", w) for w in toks[1:]) else None
    if toks[0][0].isupper():
        ok = all(w[0].isupper() and not _is_func(w) and w.lower() not in _DAYS | _MONTHS | _NUM for w in toks)
        return "name" if ok and prev_ok else None
    words = toks[1:] if t0 in _DET and len(toks) > 1 else toks
    ok = all(w.islower() and not _is_func(w) and w not in _NUM | _DAYS | _MONTHS and not re.search(r"\d", w) for w in words)
    return "noun" if ok else None


def _speech_form_ok(right, y, kind, bare):
    """The stricter forms of a self-correction: Y ends its sentence, and after a bare "no"/"sorry" Y is a day, month, number, name or a noun after a determiner."""
    last = y[-1]
    if not _CLAUSE_END.match(right, last[0] + len(last[1])):
        return False
    return not bare or kind != "noun" or y[0][1].lower() in _DET


def _selfcorrect(text):
    pos = 0
    while True:
        m = _MARK.search(text, pos)
        if not m:
            return text
        left, right = text[:m.start()], text[m.end():]
        loose = m.group(1) == "," and (m.group(2) is None or m.group(3) == ",")  # the spec's own forms; the rest (a stop before, or no comma after no/sorry) are stricter
        bare = m.group(2) is not None and m.group(3) == ""
        if bare and m.group(1) == ".":  # "Thanks, Anna. Sorry Ben." / "at eight. No one.": after a stop a bare no/sorry is a new sentence, not a correction
            pos = m.start() + 1
            continue
        words = [(w.start(), w.group()) for w in re.finditer(r"\S+", left)]
        xs = []
        for s, w in reversed(words[-3:]):
            if not re.fullmatch(_TOKEN, w):
                break
            xs.insert(0, (s, w))
        ys, p = [], 0
        while len(ys) < 3:
            t = re.compile(r"[ \t]*(" + _TOKEN + ")").match(right, p)
            if not t:
                break
            ys.append((t.start(1), t.group(1)))
            p = t.end()
            if p >= len(right) or right[p] not in " \t":
                break
        done = False
        for n in (3, 2, 1):
            if len(xs) < n or len(ys) < n:
                continue
            x, y = xs[-n:], ys[:n]
            i = len(words) - n
            prev_ok = i > 0 and not re.search(r"[.!?]$", words[i - 1][1]) and "\x01" not in words[i - 1][1]
            cx = _cls([w for _, w in x], prev_ok)
            cy = _cls([w for _, w in y], True)
            if cx and cx == cy and (loose or _speech_form_ok(right, y, cy, bare)):
                text, done = left[:x[0][0]] + right[y[0][0]:], True
                break
        pos = 0 if done else m.start() + 1


def _tidy(text):
    text = re.sub(r"\x01\s*([a-z])", lambda m: m.group(1).upper(), text).replace("\x01", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text.strip()


def _grammar(text, grammar):
    keep = sorted((s for s in grammar(text) if s.get("rule") in GRAMMAR_KINDS), key=lambda s: (s["start"], s["end"]))
    end, chosen = 0, []
    for s in keep:
        if s["start"] >= end and s["start"] <= s["end"] <= len(text):  # overlapping or out of range: skipped
            chosen.append(s)
            end = s["end"]
    for s in reversed(chosen):
        text = text[:s["start"]] + s["replacement"] + text[s["end"]:]
    return text


def clean(text, level, grammar=None, dialect="us"):
    if level == "a":
        return text
    base = _protect(_titles(text, dialect))
    t = _fillers(base)
    t = _scratch(t)
    t = _REPEAT.sub(_first, t)
    if t != base:
        t = _tidy(t)
    t = _selfcorrect(t)
    if t != base:
        t = _tidy(t)
        t = re.sub(r"^([^A-Za-z0-9]*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    t = t.replace("\x04", ".")
    return _grammar(t, grammar) if grammar else t


def live_tidy(text):
    """The words typed while speaking ("Type them into the app"): fillers and the listed repeated words only (rule 1 of b), spaces tidied.
    No capital, no self-corrections, no grammar: those wait for the release."""
    t = _LIVE_FILL.sub(lambda m: "," if m.group(1) and m.group(2) else "", text)
    return _tidy(_REPEAT.sub(_first, t))


# ------------------------------------------------------------------------------------------------------------------------ voice commands and email layout (phase 2)

_ALNUM = re.compile(r"[^\W_]", re.U)


def _tokens(s):
    """The words of `s` as (start, end, lower-cased text): letters and digits, with an apostrophe between two of them."""
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i].isalnum():
            j = i + 1
            while j < n and (s[j].isalnum() or (s[j] in "'’" and j + 1 < n and s[j + 1].isalnum())):
                j += 1
            out.append((i, j, s[i:j].lower().replace("’", "'")))
            i = j
        else:
            i += 1
    return out


def _last_match(s, x_tokens):
    """The span (start, end) of the last place the words `x_tokens` stand in `s`, ignoring case and punctuation; None when they don't."""
    toks, n = _tokens(s), len(x_tokens)
    for k in range(len(toks) - n, -1, -1):
        if all(toks[k + i][2] == x_tokens[i] for i in range(n)):
            return toks[k][0], toks[k + n - 1][1]
    return None


def _segments(text):
    """The sentences of `text` (each with the spaces after it), titles and numbers kept whole."""
    out, at = [], 0
    for seg in _SEGMENT.findall(_protect(text)):
        out.append(text[at:at + len(seg)])
        at += len(seg)
    return out


def _clip(s):
    s = s.strip().lstrip(",;: ").rstrip(".!? ")
    return s if len(s) <= 27 else s[:27].rstrip() + "…"


def _cap(s):
    return s[:1].upper() + s[1:] if s[:1] in "abcdefghijklmnopqrstuvwxyz" and s else s


def _starts_sentence(left):
    t = left.rstrip(" \t")
    return t == "" or t[-1] in ".!?\n"


def _cut(s, i, j):
    """`s` without s[i:j]: the spaces closed up, and a capital where a sentence now starts."""
    left, right = s[:i], s[j:]
    if right[:1] in (",", ".", ";", ":", "!", "?"):
        left = left.rstrip(" \t")
    elif left[-1:] in (" ", "\t") and right[:1] in (" ", "\t"):
        right = right.lstrip(" \t")
    if not left.strip(" \t"):
        right = right.lstrip(" \t")
    return left + (_cap(right[:1]) + right[1:] if _starts_sentence(left) else right)


def _drop_last_sentence(s):
    """(s without its last sentence, that sentence), or None when `s` has none."""
    segs = _segments(s)
    while segs and not segs[-1].strip():
        segs.pop()
    if not segs:
        return None
    return s[:len("".join(segs[:-1]))], segs[-1].strip()


_LEAD = re.compile(r"^(?:(?:actually|okay|ok|please|nitpicky)\b[\s,]*)+", re.I)
_TRAIL = re.compile(r"(?:,?\s*please)?[\s.!?,]*$", re.I)
_C_NEW = re.compile(r"new (line|paragraph)", re.I)
_C_UNDO = re.compile(r"undo(?: that)?", re.I)
_C_THAT = re.compile(r"(?:delete|scratch) that", re.I)
_C_LAST = re.compile(r"delete (?:the )?last (word|sentence)", re.I)
_C_AFTER = re.compile(r"delete (?:everything |all |the rest |what i said )?(?:after (.+?)(?:,? and)?(?: onwards?| on)?|from (.+?)(?:,? and)? (?:onwards?|on))", re.I)
_C_REPLACE = re.compile(r"(?:replace|change) (.+?) (?:with|to) (.+)", re.I)
_C_DELETE = re.compile(r"delete (?:the word )?(.+)", re.I)


def _parse(seg):
    """The command a whole sentence is, as (kind, args), or None."""
    s = _TRAIL.sub("", _LEAD.sub("", seg.strip()), count=1).strip()
    if not s:
        return None
    m = _C_NEW.fullmatch(s)
    if m:
        return ("line" if m.group(1).lower() == "line" else "paragraph",)
    if _C_UNDO.fullmatch(s):
        return ("undo",)
    if _C_THAT.fullmatch(s):
        return ("that",)
    m = _C_LAST.fullmatch(s)
    if m:
        return ("last", m.group(1).lower())
    m = _C_AFTER.fullmatch(s)
    if m:
        word = m.group(1) or m.group(2)
        x = [t[2] for t in _tokens(word)]
        return ("after", x, word.strip()) if 1 <= len(x) <= 3 else None
    m = _C_REPLACE.fullmatch(s)
    if m:
        x, y = [t[2] for t in _tokens(m.group(1))], _tokens(m.group(2))
        return ("replace", x, m.group(1).strip(), m.group(2).strip()) if 1 <= len(x) <= 3 and 1 <= len(y) <= 6 else None
    m = _C_DELETE.fullmatch(s)
    if m:
        x = [t[2] for t in _tokens(m.group(1))]
        return ("delete", x, m.group(1).strip()) if 1 <= len(x) <= 3 else None
    return None


def _pad(cur):
    return cur + " " if cur and cur[-1] not in " \t\n" else cur


def _where(cur, prev, x):
    """Which text holds the words: this dictation first, then the previous one. (text name, span) or None."""
    for name, s in (("cur", cur), ("prev", prev)):
        span = _last_match(s, x)
        if span:
            return name, span
    return None


def _do(cmd, cur, prev):
    """Runs one command. (cur, prev, note, changed, plain): `plain`: it was not a command here (its words stay as typed)."""
    kind = cmd[0]
    if kind in ("line", "paragraph"):
        cur = cur.rstrip(" \t") + ("\n" if kind == "line" else "\n\n")
        return cur, prev, "New line" if kind == "line" else "New paragraph", True, False
    if kind == "that" or (kind == "last" and cmd[1] == "sentence"):
        for name in ("cur", "prev"):
            s = cur if name == "cur" else prev
            cut = _drop_last_sentence(s)
            if cut is None:
                continue
            if kind == "that" and name == "prev":
                cut = ("", prev.strip())  # said alone: the whole previous dictation goes
            if name == "cur":
                cur = _pad(cut[0]) if cut[0].strip() else ""
            else:
                prev = cut[0].rstrip(" \t")
            return cur, prev, f"Deleted '{_clip(cut[1])}'", True, False
        return cur, prev, "Nothing to delete", False, False
    if kind == "last":
        for name in ("cur", "prev"):
            s = cur if name == "cur" else prev
            toks = _tokens(s)
            if not toks:
                continue
            i, j, _ = toks[-1]
            new = _cut(s, i, j)
            if name == "cur":
                cur = _pad(new)
            else:
                prev = new.rstrip(" \t")
            return cur, prev, f"Deleted '{_clip(s[i:j])}'", True, False
        return cur, prev, "Nothing to delete", False, False
    where = _where(cur, prev, cmd[1])
    if where is None:
        if kind == "after":
            return cur, prev, f"Couldn't find '{_clip(cmd[2])}'", False, False
        return cur, prev, "", False, True  # "replace", "change" and "delete X" are ordinary sentences when X isn't there
    name, (i, j) = where
    s = cur if name == "cur" else prev
    if kind == "after":
        tail = s[j:]
        term = tail.rstrip()
        mark = term[-1] if term and term[-1] in ".!?" else ""
        if not tail.strip(".!? \t"):
            return cur, prev, "Nothing to delete", False, False
        new = s[:j] + mark
        removed = tail
    elif kind == "delete":
        new, removed = _cut(s, i, j), s[i:j]
    else:
        y = cmd[3]
        if s[i:i + 1].isupper() and _starts_sentence(s[:i]):
            y = _cap(y)
        new, removed = s[:i] + y + s[j:], None
    if name == "cur":
        cur = _pad(new)
    else:
        prev = new.rstrip(" \t")
    note = f"Replaced '{_clip(s[i:j])}' with '{_clip(cmd[3])}'" if kind == "replace" else f"Deleted '{_clip(removed)}'"
    return cur, prev, note, True, False


def _run(items, prev, skip):
    cur, notes, changed = "", [], []
    for i, it in enumerate(items):
        if it[0] == "text":
            seg = it[1]
            cur += _cap(seg[:1]) + seg[1:] if cur.endswith("\n") else seg
            continue
        if i in skip:
            continue
        cur, prev, note, did, plain = _do(it[1], cur, prev)
        if plain:
            cur += it[2]
            continue
        notes.append(note)
        if did:
            changed.append(i)
    return cur.rstrip(" \t"), prev, notes, changed


def commands(text, prev=""):
    items = []
    for seg in _segments(text):
        c = _parse(seg)
        items.append(("cmd", c, seg) if c else ("text", seg))
    if not any(it[0] == "cmd" for it in items):
        return {"text": text, "prev": prev, "notes": [], "undo": False, "undone": None}
    skip, stack, undo = set(), [], False
    for i, it in enumerate(items):
        if it[0] != "cmd":
            continue
        if it[1][0] == "undo":
            skip.add(i)
            if stack:
                skip.add(stack.pop())
            else:
                undo = True
        else:
            stack.append(i)
    out, new_prev, notes, changed = _run(items, prev, skip)
    undone = None
    if changed:
        back, back_prev, _, _ = _run(items, prev, skip | {changed[-1]})
        undone = {"text": back, "prev": back_prev}
    return {"text": out, "prev": new_prev, "notes": notes, "undo": undo, "undone": undone}


_GREET = re.compile(r"(?:Dear|Hi|Hello|Hey|Good (?:morning|afternoon|evening))\s+", re.I)
_SIGN = re.compile(r"(Best regards|Kind regards|Warm wishes|Yours sincerely|Yours truly|All the best|Many thanks|Thank you|Thanks|Regards|Sincerely|Cheers|Best)(?:,?\s+(.+?))?[.!]*", re.I)
_NEEDS_NAME = {"best", "thanks", "thank you", "cheers"}
_NAME_JOIN = {"or", "and", "of"}


def _is_name(w):
    w = w.strip(",.!?;:")
    return bool(w) and w[0].isupper() and not _is_func(w)


def _greeting(text, before):
    m = _GREET.match(text) if not before.strip() else None
    if not m:
        return text
    toks = [(m.end() + t.start(), m.end() + t.end(), t.group()) for t in re.finditer(r"\S+", text[m.end():])][:4]
    group = None
    for k, (_, _, w) in enumerate(toks):
        if w.endswith(","):
            ws = [t[2].strip(",") for t in toks[:k + 1]]
            if k + 1 <= 2 or all(_is_name(w) or w.lower() in _NAME_JOIN for w in ws):
                group = toks[:k + 1]
            break
    if group is None:
        n = 0
        for _, _, w in toks:
            if not _is_name(w):
                break
            n += 1
            if w[-1] in ".!?":
                break
        group = toks[:n] if n else None
    if not group:
        return text
    end = group[-1][1]
    head, rest = text[:end], text[end:].lstrip()
    if head[-1] in ".,":
        head = head[:-1]
    return head + ("" if head[-1] in "!?" else ",") + "\n\n" + _cap(rest)


def _sign_off(text, before):
    segs = _segments(text)
    while segs and not segs[-1].strip():
        segs.pop()
    if not segs:
        return text
    last = segs[-1].strip()
    m = _SIGN.fullmatch(last)
    if not m:
        return text
    phrase, name = m.group(1), (m.group(2) or "").strip().rstrip(",").strip()
    names = name.split()
    if names and not (len(names) <= 3 and all(_is_name(w) for w in names)):
        return text
    if not names and phrase.lower() in _NEEDS_NAME:
        return text
    head = text[:len("".join(segs[:-1]))].rstrip(" \t")
    if not head.strip() and not before.strip():
        return text
    have = len(head) - len(head.rstrip("\n")) if head.strip() else len(before) - len(before.rstrip("\n"))
    canon = phrase[:1].upper() + phrase[1:].lower()
    return head + "\n" * max(0, 2 - have) + canon + ",\n" + " ".join(names)


def layout(text, before="", on=False):
    if not on or not text.strip():
        return {"text": text, "notes": []}
    t = _protect(text)
    t = _sign_off(_greeting(t, before), before)
    t = t.replace("\x04", ".")
    return {"text": t, "notes": ["Laid out as an email"] if t != text else []}


def finish(text, level, prev="", before="", layout_on=False):
    if level == "a":
        return {"text": text, "prev": prev, "notes": [], "undo": False, "undone": None}
    c = commands(text, prev)
    lay = layout(c["text"], before, layout_on)
    out = {"text": lay["text"], "prev": c["prev"], "notes": c["notes"] + lay["notes"], "undo": c["undo"], "undone": None}
    if c["undone"]:
        out["undone"] = {"text": layout(c["undone"]["text"], before, layout_on)["text"], "prev": c["undone"]["prev"]}
    elif lay["notes"]:
        out["undone"] = {"text": c["text"], "prev": c["prev"]}
    return out


def dictate(heard, level, prev="", before="", layout_on=False, dialect="us", grammar=None):
    """Clean-up then the command layer: what an app does with one dictation."""
    return finish(clean(heard, level, grammar, dialect), level, prev, before, layout_on)
