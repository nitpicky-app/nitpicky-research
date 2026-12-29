"""Correction pairs from r/WriteStreakEN (a Reddit archive dump, DATASETS/writespeaken*.jsonl). Rules and ERRANT only.

Learners post a short text; other users reply with a corrected repost: ~~struck~~ **bold** (F1 strike+bold, F2 bold only, F3 strike only),
a "> quoted fragment" followed by its fix (F4), or "X -> Y" (F5). The source is always the POST's own sentence; the target is the
corrector's version. A pair is kept only if the comment's sentence matches a post sentence, ERRANT sees <= 4 edits touching <= 30% of tokens,
and nothing but plain English text is left. No names or ids go to the output (only a hash of the post id, for splitting and dedup).

uv run --no-sync python -m nitpicky_data.writestreak            (writes data/writestreak/pairs.jsonl and report.json)
uv run --no-sync python -m nitpicky_data.writestreak --selftest
"""
import argparse
import hashlib
import html
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz

POSTS = Path("DATASETS/writespeaken.jsonl")
COMMENTS = Path("DATASETS/writespeaken_comments.jsonl")
OUT = Path("data/writestreak")
MAX_EDITS, MAX_SHARE = 4, 0.30
QUOTES = str.maketrans("\u201c\u201d\u2018\u2019\u00a0", "\"\"'' ")  # 1:1, so positions survive
CLOSERS = r"(?:\*\*|~~|[\"'\u201d\u2019)\]])*"
BREAK = re.compile(r"[.!?\u2026]+" + CLOSERS + r"\s+(?=(?:\*\*|~~|[\"'\u201c\u2018(\[])*[A-Z0-9])")
LIST = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
ARROW = r"(?:-{1,2}>|\u2192|=>|\u279c|\u2794)"
STOP = set("the a an i is are was to and of in it my you that for with on this but have be not at as".split())


# --- text helpers ------------------------------------------------------------------------------------------------------------------

def unescape(t):
    t = html.unescape(t).replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"\\([*~_>\[\]()#.!+-])", r"\1", t)


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", re.sub(r"[*~_]", "", s).lower())


def sentences(line):
    """Split one line at sentence ends (markup closers stay with their sentence)."""
    out, start = [], 0
    for m in BREAK.finditer(line):
        out.append(line[start:m.end()].strip())
        start = m.end()
    out.append(line[start:].strip())
    return [s for s in out if s]


def tidy(s):
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", s)


def corr(s):
    """The corrector's version of a marked sentence: struck text out, bold kept."""
    return tidy(re.sub(r"[*_]+", "", re.sub(r"~~.*?~~", "", s)))


def orig(s):
    """The original side of a marked sentence: bold out, struck text kept."""
    return tidy(re.sub(r"[*_~]+", "", re.sub(r"\*\*.*?\*\*", "", s)))


def plain(s):
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    return tidy(re.sub(r"[*_~]+", "", s))


def lines_of(text, quotes=True):
    """(is_quote, line) for each non-empty line of a comment/post, list markers removed."""
    out = []
    for ln in text.splitlines():
        q = bool(re.match(r"\s*>", ln))
        ln = LIST.sub("", re.sub(r"^\s*(?:>\s*)+", "", ln)).strip()
        if ln and (quotes or not q):
            out.append((q, ln))
    return out


def post_sentences(selftext):
    """The post's sentences, as cleaned text (no markdown)."""
    out = []
    for _, ln in lines_of(unescape(selftext)):
        out += [p for p in (plain(s) for s in sentences(ln)) if p]
    return out


def english(s):
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 8 or sum(c.isascii() for c in letters) / len(letters) < 0.95:
        return False
    w = re.findall(r"[a-z']+", s.lower())
    return sum(x in STOP for x in w) / max(len(w), 1) >= 0.12


def messy(s):
    return bool(re.search(r"https?:|www\.|[*_~`>\[\]#|<{}\\^�]|&\w+;|\u200b", s))


def best_match(text, psents, thr, used=()):
    """(index, ratio) of the post sentence most like text, or None below thr or when two post sentences are about as good."""
    nt = norm(text)
    scored = sorted(((fuzz.ratio(nt, norm(p)) / 100, i) for i, p in enumerate(psents) if i not in used), reverse=True)
    if not scored or scored[0][0] < thr or (len(scored) > 1 and scored[1][0] > scored[0][0] - 0.03 and scored[1][0] >= thr):
        return None
    return scored[0][1], scored[0][0]


# --- the parsers: each returns [(post sentence index, corrected sentence, format)] and the set of untouched post sentence indexes -----

def parse_repost(body, psents, funnel):
    """F1/F2/F3: the comment reposts the text with markup on the changed words (a quoted repost line counts as marked only)."""
    hits, kept, matched = [], set(), set()
    used = set()
    has_marks = False
    for is_quote, ln in lines_of(body):
        for s in sentences(ln):
            struck, bold = "~~" in s, "**" in s
            if not (struck or bold):
                m = best_match(s, psents, 0.97)
                if m:
                    matched.add(m[0])
                    if not is_quote and len(s.split()) >= 4:
                        kept.add(m[0])
                continue
            has_marks = True
            funnel["marked_sentences"] += 1
            o, c = orig(s), corr(s)
            if struck:
                m = best_match(o, psents, 0.9, used)
                fmt = "strike+bold" if bold else "strike"
            else:
                m = best_match(c, psents, 0.85, used) or best_match(o, psents, 0.85, used)
                fmt = "bold"
            if not m:
                funnel["marked_no_post_match"] += 1
                continue
            used.add(m[0])
            matched.add(m[0])
            if norm(c) == norm(psents[m[0]]):
                continue
            hits.append((m[0], c, fmt))
    cover = len(matched) / max(len(psents), 1)
    full = has_marks and len(psents) >= 3 and cover >= 0.8
    return hits, (kept - {h[0] for h in hits}) if full else set()


def swaps_in(body):
    """F5: [(x, y)] from 'X -> Y' lines and '~~X~~->Y' inline."""
    out = []
    for _, ln in lines_of(body):
        for m in re.finditer(r"~~(.+?)~~\s*" + ARROW + r"\s*\**([^\s*~]+)\**", ln):
            out.append((m[1].strip(), m[2].strip(".,;:!?")))
        if "~~" not in ln and (m := re.fullmatch(r"([^>]{1,80}?)\s*" + ARROW + r"\s*([^>]{1,80})", plain(ln))):
            out.append((m[1].strip(" \"'"), m[2].strip(" \"'")))
    return out


def parse_swaps(body, psents):
    """Replace X by Y where X occurs once in the whole post, as whole words, inside one sentence. Several swaps in a sentence are applied together."""
    per = defaultdict(list)
    ptxt = " ".join(psents).translate(QUOTES)
    for x, y in swaps_in(body):
        x, y = plain(x).translate(QUOTES), plain(y).translate(QUOTES)
        if not x or not y or norm(x) == norm(y) or not re.search(r"\w", x) or len(x.split()) > 8:
            continue
        pat = r"(?<!\w)" + re.escape(x) + r"(?!\w)"
        if len(re.findall(pat, ptxt)) != 1:
            continue
        for i, p in enumerate(psents):
            if re.search(pat, p.translate(QUOTES)):
                per[i].append((x, y))
    hits = []
    for i, sw in per.items():
        s = psents[i].translate(QUOTES)
        for x, y in sw:
            s = re.sub(r"(?<!\w)" + re.escape(x) + r"(?!\w)", lambda _: y, s, count=1)
        hits.append((i, tidy(s), "arrow"))
    return hits


def parse_quote(body, psents):
    """F4: '> quoted fragment' then a plain paragraph that is its corrected form (the fragment lies inside one post sentence)."""
    hits = []
    ls = lines_of(body)
    for k, (is_q, ln) in enumerate(ls[:-1]):
        nq, nl = ls[k + 1]
        if not is_q or nq or "**" in ln or "~~" in ln or "->" in nl or len(nl.split()) > 40:
            continue
        x, y = plain(ln).translate(QUOTES), plain(nl).translate(QUOTES)
        if len(x.split()) < 2 or norm(x) == norm(y) or fuzz.ratio(norm(x), norm(y)) < 60:
            continue
        for i, p in enumerate(psents):
            if x in p.translate(QUOTES) and len(re.findall(re.escape(x), " ".join(psents).translate(QUOTES))) == 1:
                hits.append((i, tidy(p.translate(QUOTES).replace(x, y, 1)), "quote"))
                break
    return hits


# --- ERRANT ----------------------------------------------------------------------------------------------------------------------

def edits_of(a, src, tgt):
    return [e for e in a.annotate(a.parse(src, True), a.parse(tgt, True))]


def small_edit(a, src, tgt):
    """(ok, edit type list). ok: 1..MAX_EDITS edits touching <= MAX_SHARE of the source tokens."""
    ed = edits_of(a, src, tgt)
    n = max(len(src.split()), 1)
    touched = sum(max(e.o_end - e.o_start, len(e.c_str.split())) for e in ed)
    return bool(ed) and len(ed) <= MAX_EDITS and touched / n <= MAX_SHARE and all(e.type != "UNK" for e in ed), [e.type for e in ed]


WHY = Counter()


def clean_pair(src, tgt):
    for why, bad in (("markup_or_url", messy(src) or messy(tgt)), ("not_english", not english(src) or not english(tgt)),
                     ("length", not 4 <= len(src.split()) <= 60 or len(tgt.split()) > 70)):
        if bad:
            WHY[why] += 1
            return False
    if re.search(r"(?<![\w'])i(?![\w'])", tgt) and not re.search(r"(?<![\w'])i(?![\w'])", src):
        WHY["corrector_typo_i"] += 1  # a lower-case "i" the writer did not have
        return False
    if not all(src.translate(QUOTES).count(c) == tgt.translate(QUOTES).count(c) for c in "()\"/"):  # annotations the corrector added
        WHY["bracket_or_quote_added"] += 1
        return False
    return True


# --- the run ---------------------------------------------------------------------------------------------------------------------

def run(limit=None, seed=1203):
    from nitpicky_data.open_set import test_sentences
    from nitpicky_eval.grammar import annotator
    a = annotator()
    held = test_sentences()
    funnel = Counter()
    posts = {}
    for line in POSTS.open(encoding="utf-8"):
        p = json.loads(line)
        if p.get("selftext") and p["selftext"] not in ("[removed]", "[deleted]") and p.get("author") not in ("[deleted]", "AutoModerator"):
            posts[p["id"]] = p
    funnel["posts_with_text"] = len(posts)
    by_sent = defaultdict(lambda: defaultdict(Counter))  # (post, src index) -> {corrected: {corrector n}}
    nochange = defaultdict(Counter)
    meta = {}
    for line in COMMENTS.open(encoding="utf-8"):
        c = json.loads(line)
        funnel["comments"] += 1
        p = posts.get(c["link_id"][3:])
        if (not p or not c["parent_id"].startswith("t3_") or c.get("is_submitter") or c["author"] in ("[deleted]", "AutoModerator", p["author"])
                or "automatically marked" in c["body"] or "~~" not in c["body"] and "**" not in c["body"] and "->" not in c["body"]
                and "\u2192" not in c["body"] and not c["body"].lstrip().startswith(">")):
            continue
        funnel["candidate_comments"] += 1
        psents = post_sentences(p["selftext"])
        body = unescape(c["body"])
        hits, kept = parse_repost(body, psents, funnel)
        hits += parse_swaps(body, psents) + parse_quote(body, psents)
        if hits:
            funnel["comments_with_a_parse"] += 1
        for i, t, fmt in hits:
            by_sent[(p["id"], i)][t][c["author"]] += 1
            meta[(p["id"], i)] = p
            meta[(p["id"], i, t)] = fmt
        for i in kept:
            nochange[(p["id"], i)][c["author"]] += 1
            meta[(p["id"], i)] = p
        if limit and funnel["comments"] >= limit:
            break

    rows, rejected, seen = [], Counter(), set()
    for (pid, i), variants in by_sent.items():
        funnel["post_sentences_with_a_fix"] += 1
        p = meta[(pid, i)]
        src = post_sentences(p["selftext"])[i]
        n_corr = len({u for v in variants.values() for u in v})
        ranked = sorted(variants.items(), key=lambda kv: -len(kv[1]))
        if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
            rejected["correctors_disagree"] += 1
            continue
        tgt, who = ranked[0]
        if not clean_pair(src, tgt):
            rejected["not_clean_or_not_english"] += 1
            continue
        if norm(src) in held or norm(tgt) in held:
            rejected["in_test_sets"] += 1
            continue
        ok, types = small_edit(a, src, tgt)
        if not ok:
            rejected["edit_too_big_or_none"] += 1
            continue
        if (norm(src), norm(tgt)) in seen:
            rejected["duplicate"] += 1
            continue
        seen.add((norm(src), norm(tgt)))
        rows.append({"src": src, "tgt": tgt, "kind": "edit", "format": meta[(pid, i, tgt)], "n_edits": len(types), "types": types,
                     "n_correctors": n_corr, "n_agree": len(who), "post": hashlib.sha256(pid.encode()).hexdigest()[:12],
                     "year": time.gmtime(p["created_utc"]).tm_year})
    fixed = {k for k in by_sent}
    for (pid, i), who in nochange.items():
        if (pid, i) in fixed:
            continue
        p = meta[(pid, i)]
        src = post_sentences(p["selftext"])[i]
        if not clean_pair(src, src) or norm(src) in held or ("n", norm(src)) in seen:
            continue
        seen.add(("n", norm(src)))
        rows.append({"src": src, "tgt": src, "kind": "nochange" if len(who) > 1 else "nochange_single", "format": "repost-untouched", "n_edits": 0, "types": [], "n_correctors": len(who),
                     "n_agree": len(who), "post": hashlib.sha256(pid.encode()).hexdigest()[:12],
                     "year": time.gmtime(p["created_utc"]).tm_year})

    # One corrector leaving a sentence alone is weak evidence (a sample showed visible errors in some), so those go to their own file;
    # "nochange" rows in pairs.jsonl were left alone by two or more correctors who each reposted the whole text.
    singles = [r for r in rows if r["kind"] == "nochange_single"]
    rows = [r for r in rows if r["kind"] != "nochange_single"]
    OUT.mkdir(parents=True, exist_ok=True)
    dump = lambda name, rs: (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
    dump("pairs.jsonl", rows)
    dump("nochange_single.jsonl", singles)
    edits = [r for r in rows if r["kind"] == "edit"]
    tc = Counter(t for r in edits for t in r["types"])
    report = {
        "funnel": dict(funnel), "rejected_at_final_filters": dict(rejected), "unclean_reasons_edit_and_nochange": dict(WHY),
        "pairs_edit": len(edits), "pairs_nochange_2plus_correctors": len(rows) - len(edits), "nochange_single_corrector_file": len(singles),
        "by_format": dict(Counter(r["format"] for r in rows)),
        "one_edit_share": round(sum(r["n_edits"] == 1 for r in edits) / max(len(edits), 1), 3),
        "edits_per_pair": dict(sorted(Counter(r["n_edits"] for r in edits).items())),
        "multi_corrector_pairs": sum(r["n_correctors"] > 1 for r in edits),
        "per_year": dict(sorted(Counter(r["year"] for r in rows).items())),
        "errant_types": dict(tc.most_common()),
        "watch": {k: sum(v for t, v in tc.items() if re.fullmatch(k, t)) for k in
                  ("M:DET", "R:DET", "U:DET", "M:PREP", "R:PREP", "U:PREP", r"[MRU]:VERB.*", "R:SPELL", "R:VERB:SVA", "R:ORTH", r"[MRU]:PUNCT", "R:NOUN:NUM", "R:MORPH", "R:OTHER")},
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    sample = random.Random(seed).sample(edits, min(25, len(edits)))
    return report, sample


# --- self-check --------------------------------------------------------------------------------------------------------------------

def selftest():
    f = Counter()
    ps = ["I have went to the park yesterday.", "It was a nice day.", "We played a game and ate lunch.", "Then I come home."]
    h, kept = parse_repost("I have ~~went~~ **been** to the park yesterday.\nIt was a nice day.\nWe played a game and ate **some** lunch.\nThen I ~~come~~ **came** home.", ps, f)
    assert [(i, t, fm) for i, t, fm in h] == [(0, "I have been to the park yesterday.", "strike+bold"), (2, "We played a game and ate some lunch.", "bold"),
                                               (3, "Then I came home.", "strike+bold")], h
    assert kept == {1}, kept  # a full repost: the unmarked sentence the corrector left alone
    h, kept = parse_repost("Hello! Check this.\n> It was a nice day.\n> It was a nice day.\n> It was a nice day.", ps, f)
    assert not h and not kept  # quoted lines are never "left untouched"; no marks, no repost
    h, _ = parse_repost("Something ~~else~~ entirely different here.", ps, f)
    assert not h  # does not match the post
    h, _ = parse_repost("It was a nice ~~day~~.", ps, f)
    assert h[0][1] == "It was a nice." and h[0][2] == "strike"
    assert parse_swaps("~~went~~->gone is wrong here.\nTHen -> Then", ps) == [(0, "I have gone to the park yesterday.", "arrow")]
    assert parse_swaps("park -> parks", ps) == [(0, "I have went to the parks yesterday.", "arrow")]
    assert parse_swaps("a -> an", ps) == []  # "a" is not unique in the post
    assert parse_quote("> Then I come home.\n\nThen I came home.\n\nGood luck!", ps) == [(3, "Then I came home.", "quote")]
    assert parse_quote("> I have went\n\nI have gone\n\nok", ps) == [(0, "I have gone to the park yesterday.", "quote")]
    assert unescape(r"\*\*the\*\* \~\~x\~\~") == "**the** ~~x~~"
    assert sentences("One is here. **Two** is there! Three?") == ["One is here.", "**Two** is there!", "Three?"]
    assert english("I went to the park and it was a very nice day.") and not english("Ich gehe heute in den Park und das ist gut.")
    print("writestreak selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    report, sample = run(args.limit)
    print(json.dumps(report, indent=1))
    print("\n25 random pairs (seed 1203):")
    for r in sample:
        print(f"- [{r['format']}, {r['types']}] {r['src']}\n    -> {r['tgt']}")


if __name__ == "__main__":
    main()
