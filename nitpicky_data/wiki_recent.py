"""Blind test v5 from real human fixes: English Wikipedia edits from the last
30 days, after all our training data, whose summary says typo, grammar, spelling or copyedit. Only the changed lines of each diff
are downloaded (action=compare), never whole articles.

An error item is a sentence an editor changed with a small fix (spelling, apostrophe, sound-alike, verb number, punctuation,
capitals, a small function word); British/American spelling swaps, numbers and names are dropped. The editor's version is the
accepted fix. A correct item is a sentence in the same edited paragraph that the editor left alone. At most one of each per page.

Blind: real-examples/data5.json is written and only counts are printed. A separate sample from the same edits,
data/wiki-recent/probe.json, is the one that may be read to check the pipeline. Raw responses go to data/wiki-recent/raw/.

uv run python -m nitpicky_data.wiki_recent          (articles: data5.json)
uv run python -m nitpicky_data.wiki_recent talk     (talk pages: casual discussion and the writers' own fixes, data5-talk.json)
uv run python -m nitpicky_data.wiki_recent articles 6   (fresh test v6: the last 14 days, real-examples/data6.json; readable
                                                       sample data/wiki-recent6/probe.json)
"""
import difflib
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
AGENT = "nitpicky-eval/0.1 (open-source grammar checker; builds a small evaluation set)"
RAW = Path("data/wiki-recent/raw")
OUT, PROBE = Path("real-examples/data5.json"), Path("data/wiki-recent/probe.json")
SUMMARY = re.compile(r"(?i)\b(typos?|grammar|grammatical|spelling|misspel\w*|copy ?edit\w*|\bce\b|punctuation|apostrophe|proofread\w*)\b")
REVERT = re.compile(r"(?i)\b(revert\w*|undid|undo|rv|rvv|vandal\w*)\b")
REVERT_TAGS = {"mw-reverted", "mw-undo", "mw-rollback", "mw-manual-revert", "mw-new-redirect", "mw-blank"}
FUNCTION = {"a", "an", "the", "of", "to", "in", "on", "for", "at", "by", "with", "from", "is", "are", "was", "were", "be", "been", "has",
            "have", "had", "it", "and", "as"}
ENGVAR = [("our", "or"), ("ise", "ize"), ("isation", "ization"), ("yse", "yze"), ("tre", "ter"), ("ll", "l"), ("ogue", "og"), ("ence", "ense"),
          ("ae", "e"), ("oe", "e")]
TARGET = {"error": 180, "correct": 120, "probe": 30, "probe_correct": 30}
# Fresh test v6 ("do a fresh test set"): edits of the 14 days before the build, all after v5's window, in their own
# folder so v5's cached responses are never reused; v5's sentences are excluded; the readable sample (50 errors + 25 untouched) is
# small enough to read by hand.
V6 = {"raw": Path("data/wiki-recent6/raw"), "out": Path("real-examples/data6.json"), "probe": Path("data/wiki-recent6/probe.json"),
      "target": {"error": 400, "correct": 250, "probe": 50, "probe_correct": 25}, "days": 14, "pages_per_day": 16}
# Swaps a grammar fix may make between two small words; tense (has/had) and others are the writer's choice.
SWAPS = {"a", "an", "the", "of", "to", "in", "on", "for", "at", "by", "with", "from", "into", "onto"}
QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})  # as score2.py normalises them
# Footnote-like templates vanish from the prose; any other template ({{convert}}, {{lang}}, {{birth date}}) leaves a hole, so the
# sentence is marked and rejected (C3).
FOOTNOTE = re.compile(r"\{\{\s*(?:sfn|sfnp|efn|refn|cn|citation needed|fact|r|rp|dubious|clarify|when|who|which|by whom)\b[^{}]*\}\}", re.I)


def get(params, name):
    path = RAW / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2", "maxlag": "5"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}?{query}", headers={"User-Agent": AGENT}), timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            if data.get("error", {}).get("code") == "maxlag":
                time.sleep(5)
                continue
            path.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(1.0)  # one request a second, one build at a time (two at once drew 429s)
            return data
        except urllib.error.HTTPError as error:
            if error.code == 429:  # too many requests: wait as long as asked, at least a minute
                wait = max(60, int(error.headers.get("Retry-After") or 0))
                print(f"{name}: 429, waiting {wait} s", flush=True)
                time.sleep(wait)
                continue
            print(f"{name}: HTTP {error.code} (try {attempt + 1}/4)", flush=True)
            time.sleep(3 * (attempt + 1))
        except Exception as error:  # a dropped connection: wait and try again
            print(f"{name}: {str(error)[:80]} (try {attempt + 1}/4)", flush=True)
            time.sleep(3 * (attempt + 1))
    return {}


def candidate_edits(days, pages_per_day, ns="0"):
    """Non-bot edits in namespace ns (0 articles, 1 talk pages) with a typo-like summary, small size change, not a revert,
    sampled over the last `days` days."""
    found, now = [], time.time()
    for d in range(1, days + 1):
        start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - d * 86400))
        cont = {}
        for page in range(pages_per_day):
            data = get({"action": "query", "list": "recentchanges", "rcnamespace": ns, "rctype": "edit", "rcshow": "!bot", "rclimit": "500",
                        "rcprop": "title|ids|sizes|comment|tags|timestamp", "rcstart": start, "rcdir": "older", **cont},
                       f"rc-{d}-{page}" if ns == "0" else f"rc{ns}-{d}-{page}")
            for rc in data.get("query", {}).get("recentchanges", []):
                comment = rc.get("comment", "")
                if SUMMARY.search(comment) and not REVERT.search(comment) and not REVERT_TAGS & set(rc.get("tags", [])) \
                        and abs(rc.get("newlen", 0) - rc.get("oldlen", 0)) <= 30 and rc.get("old_revid"):
                    found.append(rc)
            cont = data.get("continue", {})
            if not cont:
                break
    return found


CELL = re.compile(r'<td class="diff-(deleted|added)line[^"]*"[^>]*>(.*?)</td>', re.S)


def changed_lines(diff_html):
    """(old line, new line) pairs from a MediaWiki diff table: rows holding both a deleted and an added line."""
    pairs = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", diff_html, re.S):
        cells = dict((side, html.unescape(re.sub(r"<[^>]+>", "", body))) for side, body in CELL.findall(row))
        if "deleted" in cells and "added" in cells:
            pairs.append((cells["deleted"], cells["added"]))
    return pairs


def clean(t):
    """Wikitext to plain prose; sentences still holding markup are rejected later."""
    t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    # Talk pages: signatures ("[[User:X|X]] ([[User talk:X|talk]]) 12:00, 1 November 2026 (UTC)") and indentation colons and bullets.
    t = re.sub(r"\[\[User(?: talk)?:[^\]]*\]\].*?\(UTC\)|\d{1,2}:\d{2}, \d{1,2} [A-Z][a-z]+ \d{4} \(UTC\)|~{3,5}", "", t)
    t = re.sub(r"^[:*#]+\s*", "", t.strip())
    t = re.sub(r"\{\{\s*nbsp\s*\}\}", " ", FOOTNOTE.sub("", t), flags=re.I)
    while re.search(r"\{\{[^{}]*\}\}", t):
        t = re.sub(r"\{\{[^{}]*\}\}", "{", t)  # a hole: plain() rejects any sentence holding "{"
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]+)\]", r"\1", t)
    t = re.sub(r"'{2,}|<[^>]+>", "", t)
    return " ".join(t.split())


SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
plain = lambda s: 6 <= len(s.split()) <= 45 and s[:1].isupper() and s[-1:] in ".!?" and not re.search(r"[{}\[\]|=<>*#_~]|https?:|\s{2}", s)


def engvar(o, n):
    """A British/American spelling pair. "ll"/"l" only before -ed, -ing, -er, -or (travelled); "our"/"or" only in words of 5+
    letters, so realy/really and four/for stay spelling fixes."""
    o, n = o.lower(), n.lower()
    for a, b in ENGVAR:
        for x, y in ((o, n), (n, o)):
            if x.replace(a, b) != y:
                continue
            if (a, b) == ("ll", "l") and not re.search(r"ll(ed|ing|er|ers|or|ors)$", x):
                continue
            if (a, b) == ("our", "or") and len(x) < 5:
                continue
            return True
    return False


def kind(o, n, flips, sets, first=False):
    """The kind of one word-level change (o -> n), or None if it isn't a small fix. first: o starts the sentence.
    Tightened on the readable sample only: no name spellings or capitals on names, no comma-only or
    semicolon/comma style edits, no tense swaps, no s' / s's style, spelling fixes change the length by 2 at most."""
    from nitpicky_eval.easy_merge import verb_form_change
    o, n = o.translate(QUOTES), n.translate(QUOTES)
    if o == n:
        return None  # only the quote glyph changed: score2.py sees no change
    lo, ln = o.lower(), n.lower()
    if re.search(r"\d", o + n):
        return None
    if lo == ln:
        # only "i" -> "I"; YouTube-style casing and capitals on names are the writer's
        return "capitalization" if re.sub(r"\W", "", o) == "i" and re.sub(r"\W", "", n) == "I" else None
    if re.sub(r"[,;]", "", o) == re.sub(r"[,;]", "", n):
        return None  # comma style: serial commas, commas around names, semicolon to comma
    if re.sub(r"'s?$", "", lo.rstrip(".,;:!?")) == re.sub(r"'s?$", "", ln.rstrip(".,;:!?")) and lo.endswith(("s'", "s's")) and ln.endswith(("s'", "s's")):
        return None  # Briss' -> Briss's: style
    if re.sub(r"[-\u2013\u2014.]", "", o) == re.sub(r"[-\u2013\u2014.]", "", n):
        return None  # dashes, abbreviation periods, e-mail/email: house style
    bare = lambda s: re.sub(r"[^\w\s]", "", s)
    if bare(o) == bare(n):
        if o.replace("'", "") == n.replace("'", ""):
            return None if "'" in o and "'" in n else "apostrophe"  # dogs' -> dog's: only the writer knows the number
        return "punctuation"
    if re.search(r"[.;!?] [A-Z]", n) and not re.search(r"[.;!?] [A-Z]", o) and bare(lo).split() == bare(ln).split():
        return "run_on"
    wo, wn = bare(lo).strip(), bare(ln).strip()
    so, sn = re.sub(r"[^\w' ]", "", lo).strip(), re.sub(r"[^\w' ]", "", ln).strip()  # apostrophes kept: their -> they're
    if any(so in s and sn in s for s in sets):
        return "sound_alike"
    if flips.get(wo) == wn and not (wo.endswith("ed") or wn.endswith("ed")):
        return "agreement"
    regular = lambda x, y: y in {x + "d", x + "ed", x + "ing", x[:-1] + "ing", x + x[-1:] + "ed", x + x[-1:] + "ing"}
    if verb_form_change(wo, wn) or (wo and wn and (regular(wo, wn) or regular(wn, wo))):
        return None  # a tense or other verb-form change: begin -> began; use -> used, which the verb list lacks
    if not o.strip() or not n.strip():
        return "grammar" if (wo or wn) in FUNCTION else None
    if " " not in o.strip() and " " not in n.strip():
        if engvar(wo, wn):
            return None
        if o[:1].isupper() and not first:
            return None  # a name's spelling: only its writer knows it
        if difflib.SequenceMatcher(None, lo, ln).ratio() >= 0.75 and abs(len(wo) - len(wn)) <= 2:
            return "spelling"
        if {wo, wn} <= SWAPS:
            return "grammar"
    return None


def classify(old, new, flips, sets):
    """The item's category if old -> new is one to three small fixes touching under a third of the words, else None."""
    a, b = old.split(), new.split()
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    if not ops or len(ops) > 3 or sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops) > max(2, len(a) // 3):
        return None
    kinds = []
    for _, i1, i2, j1, j2 in ops:
        if i2 - i1 > 2 or j2 - j1 > 2:
            return None
        k = kind(" ".join(a[i1:i2]), " ".join(b[j1:j2]), flips, sets, first=i1 == 0)
        if k is None:
            return None
        kinds.append(k)
    return kinds[0] if len(set(kinds)) == 1 else "mixed"


def checks(old, new):
    """One regex per change, matching the editor's words in place, for partial credit when only some of several fixes are made."""
    old, new = old.translate(QUOTES), new.translate(QUOTES)  # score2.py matches checks against normalised output
    a, b = old.split(), new.split()
    out = []
    for _, i1, i2, j1, j2 in [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]:
        left = " ".join(b[max(0, j1 - 1):j1])
        span = " ".join(b[j1:j2])
        rx = re.escape(f"{left} {span}".strip() if span else left)
        if rx and not re.search(rx, old) and re.search(rx, new):
            out.append({"regex": rx, "desc": f"editor's fix {len(out) + 1}"})
    return out


def wiked_shingles():
    """8-grams and keys of every WikEd sentence in training: data/wiked-train.jsonl and the distillation pools."""
    from .gector_stage import shingles
    from .open_set import key
    s, keys = set(), set()
    texts = []
    for line in Path("data/wiked-train.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        texts += [r["input"], r["target"]]
    for pool in ("data/job-distill2/pool.jsonl", "data/job-distill3/pool.jsonl"):
        texts += [r["text"] for r in map(json.loads, Path(pool).read_text(encoding="utf-8").splitlines()) if r.get("source") == "wiked"]
    for x in texts:
        s |= shingles(x)
        keys.add(key(x))
    return s, keys


def error_item(old, new, cat):
    return {"type": "error", "category": cat, "difficulty": "medium", "text": old, "accepted": [new], "partial": [],
            "checks": checks(old, new), "forbid": [], "points": {"fix": 2, "miss": 0, "wrong_change": -1}}


def correct_item(text):
    return {"type": "correct", "category": "correct", "difficulty": "medium", "text": text, "also_ok": [], "points": {"keep": 1, "change": -2}}


def load_score2():
    import importlib.util
    spec = importlib.util.spec_from_file_location("score2", "real-examples/score2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def passes(score2, it):
    """score2.py --selfcheck's tests, in process and silent, so the test file never has to be checked where text would print: the source is missed (error) or kept (correct), every accepted fix scores fixed, every check fails on the
    source and matches accepted[0]."""
    if it["type"] == "correct":
        return score2.score(it, it["text"])[0] == "kept"
    return (score2.score(it, it["text"])[0] == "missed" and all(score2.score(it, a)[0] == "fixed" for a in it["accepted"])
            and all(not re.search(c["regex"], score2.norm(it["text"])) and re.search(c["regex"], score2.norm(it["accepted"][0]))
                    for c in it["checks"]))


def v5_demo():
    """Made-up pairs of what kind() must keep and drop, and the template holes."""
    from nitpicky_eval import easy_merge as em

    from .gector_stage import number_flips
    flips, sets = number_flips(), [{m.replace(" '", "'") for m in s} for s in em.head_sets()]
    k = lambda o, n, first=False: kind(o, n, flips, sets, first)
    assert k("begin", "began") is None and k("use", "used") is None and k("uses", "used") is None  # tense
    assert k("Youtube", "YouTube", True) is None and k("i", "I") == "capitalization" and k("I", "i") is None
    assert k("well-known", "well–known") is None and k("U.S.", "US") is None and k("e-mail", "email") is None
    assert k("it’s", "it's") is None and k("dogs'", "dog's") is None
    assert k("realy", "really") == "spelling" and k("untill", "until") == "spelling" and k("colour", "color") is None
    assert k("their", "they're") == "sound_alike" and k("your", "you're") == "sound_alike"
    assert k("go", "goes") == "agreement" and k("didnt", "didn't") == "apostrophe" and k("occured", "occurred") == "spelling"
    assert "{" in clean("He was born on {{birth date|1990|1|1}} in a village.")
    assert clean("A fact.{{cn|date=May 2026}}") == "A fact." and not plain(clean("The tower is {{convert|90|m}} tall today."))
    assert changed_lines('<tr class="x"><td class="diff-deletedline">a b</td><td class="diff-addedline">a c</td></tr>') == [("a b", "a c")]
    s2 = load_score2()
    assert passes(s2, error_item("I think its a glitch here.", "I think it's a glitch here.", "apostrophe"))
    assert not passes(s2, error_item("It’s fine here today.", "It's fine here today.", "apostrophe"))


def main(where="articles", version="5"):
    global RAW, OUT, PROBE, TARGET
    days, per_day = 28, 8
    if version == "6":
        RAW, OUT, PROBE, TARGET, days, per_day = V6["raw"], V6["out"], V6["probe"], V6["target"], V6["days"], V6["pages_per_day"]
    from nitpicky_eval import easy_merge as em

    from .gector_stage import number_flips, shingles
    RAW.mkdir(parents=True, exist_ok=True)
    v5_demo()
    flips, sets = number_flips(), [{m.replace(" '", "'") for m in s} for s in em.head_sets()]  # "it 's" -> "it's"
    ns = "1" if where == "talk" else "0"
    out_path, probe_path, prefix = (OUT, PROBE, f"v{version}") if ns == "0" else (OUT.with_name(f"data{version}-talk.json"), PROBE.with_name("probe-talk.json"), f"v{version}t")
    edits = candidate_edits(days=days, pages_per_day=per_day, ns=ns)
    print(f"{len(edits)} candidate edits with a typo-like summary", flush=True)
    rng = random.Random(55)
    rng.shuffle(edits)
    from .open_set import key
    seen_sh, seen_keys = wiked_shingles()
    trained = lambda s: bool(shingles(s) & seen_sh) or key(s) in seen_keys  # short sentences have no 8-grams: compare keys
    # Sentences and pages from any readable sample, earlier or current, never enter the test: seen-*.json and the
    # probe files as they stand before this build overwrites them.
    seen_files = list(PROBE.parent.glob("seen-*.json")) + [f for f in (PROBE, PROBE.with_name("probe-talk.json")) if f.exists()]
    seen_rows = [r for f in seen_files for r in json.loads(f.read_text(encoding="utf-8"))]
    if version == "6":  # v5's readable samples and its blind items (keys only, never printed)
        old = Path("data/wiki-recent")
        seen_rows += [r for f in list(old.glob("seen-*.json")) + [old / "probe.json", old / "probe-talk.json"] if f.exists()
                      for r in json.loads(f.read_text(encoding="utf-8"))]
        seen_rows += [r for f in (Path("real-examples/data5.json"), Path("real-examples/data5-talk.json")) if f.exists()
                      for r in json.loads(f.read_text(encoding="utf-8"))["items"]]
    seen, seen_pages = {key(r["text"]) for r in seen_rows}, {r.get("page") for r in seen_rows}
    score2 = load_score2()
    dropped = Counter()
    errors, correct, pages, texts = [], [], set(), set()
    for rc in edits:
        if len(errors) >= TARGET["error"] + TARGET["probe"] + TARGET["probe_correct"] and                 len(correct) >= TARGET["correct"] + TARGET["probe"] + TARGET["probe_correct"]:  # spares for the readable pages
            break
        if rc["title"] in pages or rc["title"] in seen_pages:
            continue
        data = get({"action": "compare", "fromrev": rc["old_revid"], "torev": rc["revid"], "prop": "diff"}, f"cmp-{rc['revid']}")
        body = data.get("compare", {}).get("body", "")
        got_error = got_correct = False
        for old_line, new_line in changed_lines(body):
            o_s, n_s = SPLIT.split(clean(old_line)), SPLIT.split(clean(new_line))
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, o_s, n_s, autojunk=False).get_opcodes():
                if tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1 and not got_error:
                    old, new = o_s[i1], n_s[j1]
                    if plain(old) and plain(new) and not trained(old) and not trained(new) and key(old) not in seen | texts:
                        cat = classify(old, new, flips, sets)
                        it = cat and error_item(old, new, cat)
                        if it and passes(score2, it):
                            errors.append({**it, "page": rc["title"]})
                            texts.add(key(old))
                            got_error = True
                        elif it:
                            dropped["selfcheck"] += 1
                elif tag == "equal" and not got_correct:
                    pick = [s for s in o_s[i1:i2] if plain(s) and not trained(s) and key(s) not in seen | texts]
                    if pick:
                        s = rng.choice(pick)
                        it = correct_item(s)
                        if passes(score2, it):
                            correct.append({**it, "page": rc["title"]})
                            texts.add(key(s))
                            got_correct = True
        if got_error or got_correct:
            pages.add(rc["title"])
    # The readable sample: 30 error items and 30 untouched sentences, to judge how often "correct" items
    # really hold errors. Nothing from a readable page enters the test.
    rng.shuffle(errors)
    rng.shuffle(correct)
    probe_err, errors = errors[:TARGET["probe"]], errors[TARGET["probe"]:]
    correct = [c for c in correct if c["page"] not in {e["page"] for e in probe_err}]
    probe_ok, correct = correct[:TARGET["probe_correct"]], correct[TARGET["probe_correct"]:]
    readable = {r["page"] for r in probe_err + probe_ok}
    errors = [e for e in errors if e["page"] not in readable][:TARGET["error"]]
    correct = [c for c in correct if c["page"] not in readable][:TARGET["correct"]]
    probe = probe_err + probe_ok
    print(f"dropped {dropped['selfcheck']} items that would fail score2's selfcheck", flush=True)
    items = [{k: v for k, v in it.items() if k != "page"} for it in errors + correct]
    rng.shuffle(items)
    for k, it in enumerate(items, 1):
        it["id"] = f"{prefix}-{k:03d}"
    out_path.write_text(json.dumps({"source": (f"English Wikipedia {where} edits, last 30 days before 2026-11-14 (CC BY-SA 4.0)" if version == "5" else
                                              f"English Wikipedia {where} edits, {days} days before {time.strftime('%Y-%m-%d', time.gmtime())} (CC BY-SA 4.0)"),
                                    "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    probe_path.write_text(json.dumps(probe, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out_path}: {len(items)} items ({len(errors)} errors, {len(correct)} correct) from {len(pages)} pages; "
          f"categories {dict(Counter(e['category'] for e in errors))}; readable sample {len(probe_err)} errors + {len(probe_ok)} untouched -> {probe_path}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
