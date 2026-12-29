"""A sealed test set nobody has seen (design: our notes, option B).

Pools (all under data/fresh/pool/, gitignored; downloads are untrusted data, so run isolated, as everyday does):
  se        Stack Exchange edits made after 2024-03-31 (the 2025-06-30 dump, CC BY-SA; english, ell, writers, workplace, interpersonal,
            parenting, travel). A pair counts only if neither sentence is in any body of its post dated before the cutoff.
  github    GitHub Typo Corpus prose fixes (test-only corpus) in repos no earlier set used; a pair kinds-set builders could have cut
            (a missing small word or a run-on split in a repo not held back by everyday) is dropped, since kinds-test cannot be read.
  wiki      English Wikipedia edits, typo-like summaries.
  casual    Reddit (todayilearned shard 1), Twitter (shard 5), Discord (server 1133950551571316799): shards never opened before; users
            of the shards held earlier (and so of casual-real) are out, as are @mentions. Names are kept only as hashes.
  fiction   12 Project Gutenberg novels no earlier set used (US public domain).
  passages  300 rewriter passages (fiction + new Stack Exchange posts), unlabelled.
Kinds: spelling, missing, realword, punctuation, runon, capital: everyday.kind's rules (+ punctuation), confirmed by ERRANT's edit types.
Every pair has an unchanged correct twin (the fixed text), as everyday does.

Nothing here scores anything. data/fresh/test.jsonl is opened only through nitpicky_eval.sealed.open_sealed, once, at release.

uv run --extra models python -I -c "import sys,runpy; sys.path.insert(0,'.'); runpy.run_module('nitpicky_eval.ft1',run_name='__main__')" <step>
steps: selftest | exclude | se [site] | github | wiki [seconds] | casual | fiction | passages | type | build
"""
import calendar
import csv
import glob
import hashlib
import json
import random
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

FRESH = Path("data/fresh")
POOL = FRESH / "pool"
CUTOFF = "2024-04-01"                  # the 2024-03-31 dump is what every earlier build read
WIKI_FROM, WIKI_TO = "2026-11-29T00:00:00Z", "2026-12-03T14:00:00Z"  # blind v6's window ended 2026-11-28
PAGES_PER_DAY, MAX_COMPARES = 30, 1500
SE_SITES = ("english", "ell", "writers", "workplace", "interpersonal", "parenting", "travel")
BOOKS = (26316, 66871, 68524, 56036, 12208, 39644, 39994, 47113, 23176, 3605, 59874, 66229)
KINDS = ("spelling", "missing", "realword", "punctuation", "runon", "capital")
TEST_N = {"spelling": 700, "missing": 700, "realword": 700, "punctuation": 700, "runon": 400, "capital": 400}
PROBE_PER_KIND, OWNER_PER_KIND = 6, 20
OWNER_EXTRA = {"missing": 3, "punctuation": 2, "capital": 2}  # tops the hand-labelled sample up to 300 once run-ons are in (FT1b)
CASUAL_N, FICTION_N, PASSAGE_N = 1500, 1500, 300
EXCLUDE = ["data/everyday/dev.jsonl", "data/kinds/dev.jsonl", "data/casual_real/dev.jsonl", "data/github-typo/prose.jsonl", "data/fresh-test.jsonl",
           "data/mc9/*.jsonl", "data/mc2/*.jsonl", "data/stack-edits.jsonl", "data/stackexchange-more/*.jsonl", "data/nt1/*.jsonl",
           "data/se2/*.jsonl", "data/splice/*", "data/style_sources/*.txt", "data/style_sources/*.tsv", "eval_sets/*", "data/rv/dev.jsonl",
           "data/rv/reconstruction*.jsonl", "data/rv/revisions*.jsonl", "data/rv/prefs*.jsonl", "data/wiked-train.jsonl", "data/train/*.jsonl",
           "data/job-*/*.jsonl", "data/job-*/*/*.jsonl", "data/heads-se2/*.jsonl", "data/weak/*.jsonl"]
# training sources added later: ErAConD (train + test dialogs), the WriteStreakEN pairs and the whole r/WriteStreakEN dump
# (learner posts and correctors' replies). Their test.jsonl is allowed past NEVER below: it is ErAConD's own split, hashed in-process, never printed.
MORE = ["data/eracond/*.jsonl", "data/writestreak/*.jsonl", "DATASETS/writespeaken*.jsonl"]
EXCLUDE += MORE
ALLOWED = ("data/eracond/",)
# files whose text must never be read here (hard rules); a glob above may not reach them, this is a second lock
NEVER = ("test.jsonl", "data5", "data6", "blind-", "hardtest-", "wiki-recent")
SENTENCE_BREAK = re.compile(r'(?<=[.?!"])\s+(?=["A-Z])')
key = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())  # nitpicky_data.open_set.key
sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
h16 = lambda s: sha(s)[:16]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def funnel(name, counts):
    path = POOL / "funnel.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = dict(counts)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(name, dict(counts), flush=True)


# --- exclusion: every sentence any earlier training, dev or readable test build holds --------------------------------------------------

def excluded(patterns=None):
    """(keys, repos): sentence keys (letters and digits only) of earlier sets, never printed. Existing TEST files are not read: their
    sources are kept out by time (Stack Exchange, Wikipedia), by user (casual), by book (fiction) and by a superset rule (GitHub)."""
    keys, skipped, n_files = set(), [], 0

    def add(s):
        if len(s) >= 20:
            keys.add(h16(key(s)))
            keys.update(h16(k) for k in map(key, SENTENCE_BREAK.split(s)) if len(k) >= 15)

    def walk(o, d=0):
        if isinstance(o, str):
            add(o)
        elif d < 3 and isinstance(o, dict):
            for v in o.values():
                walk(v, d + 1)
        elif d < 3 and isinstance(o, list):
            for v in o:
                walk(v, d + 1)

    for pattern in patterns or EXCLUDE:
        for p in sorted(glob.glob(pattern)):
            path = Path(p)
            if not path.is_file() or (any(bad in p for bad in NEVER) and not p.replace("\\", "/").startswith(ALLOWED)) or path.suffix not in (".jsonl", ".json", ".txt", ".tsv", ".raw"):
                continue
            if path.stat().st_size > 600e6:
                skipped.append(p)
                continue
            n_files += 1
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if path.suffix == ".jsonl":
                    try:
                        walk(json.loads(line))
                    except ValueError:
                        pass
                else:
                    for cell in line.split("\t"):
                        add(cell)
    held = json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))
    keys |= {h16(k) for k in held["keys"]}
    repos = set(held["repos"]) | {r["repo"] for r in read_jsonl("data/github-typo/prose.jsonl")}
    print(f"{len(keys)} key hashes from {n_files} files; skipped (over 600 MB): {skipped}; {len(repos)} repos used", flush=True)
    POOL.mkdir(parents=True, exist_ok=True)
    if patterns:  # a partial pass (exclude-more): union with the cache from the full pass
        old = json.loads((POOL / "excluded.json").read_text(encoding="utf-8"))
        keys, repos, n_files = keys | set(old["keys"]), repos | set(old["repos"]), n_files + old["files"]
    (POOL / "excluded.json").write_text(json.dumps({"keys": sorted(keys), "repos": sorted(repos), "files": n_files, "skipped": skipped}), encoding="utf-8")
    return keys, repos


def blocked(keys, *texts):
    """True if any text's key (or one of its sentences' keys) is in the excluded hashes."""
    return any(h16(k) in keys for t in texts for k in {key(t)} | {key(x) for x in SENTENCE_BREAK.split(t) if len(key(x)) >= 15})


_EXCLUDED = None


def excluded_cached():
    global _EXCLUDED
    if _EXCLUDED is None:
        path = POOL / "excluded.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            _EXCLUDED = (set(d["keys"]), set(d["repos"]))
        else:
            _EXCLUDED = excluded()
    return _EXCLUDED


# --- kinds ----------------------------------------------------------------------------------------------------------------------------

def ft_kind(src, tgt):
    """spelling / missing / realword / punctuation / runon / capital, or None. everyday.kind's rules, plus punctuation: the same words
    with only , . ; : ! ? changed."""
    from .everyday import kind
    try:
        k = kind(src, tgt)
    except IndexError:  # everyday.kind on a replacement with no letters
        return None
    if k in ("spelling", "missing", "realword", "runon", "capital"):
        return k
    a, b = src.split(), tgt.split()
    ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    old, new = " ".join(" ".join(a[i1:i2]) for _, i1, i2, _, _ in ops), " ".join(" ".join(b[j1:j2]) for _, _, _, j1, j2 in ops)
    w = lambda s: re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", s)
    marks = set(re.sub(r"[\w' ]", "", old + new))
    if w(src) == w(tgt) and marks <= set(",.;:!?") and ops and len(ops) <= 2:
        return "punctuation"
    return None


def errant_agrees(ann, k, src, tgt):
    """ERRANT's edit types fit the kind (the types of every edit, whole sentence)."""
    types = [e.type for e in ann.annotate(ann.parse(src, True), ann.parse(tgt, True))]
    if not types:
        return False
    punct = lambda t: t.endswith(":PUNCT")
    if k == "spelling":
        return all(t in ("R:SPELL", "R:ORTH", "R:OTHER", "R:MORPH") or t.startswith("R:NOUN") for t in types)
    if k == "realword":
        return all(t.startswith("R:") and not punct(t) and t not in ("R:SPELL", "R:ORTH") for t in types)
    if k == "missing":
        return len(types) == 1 and types[0].startswith("M:") and not punct(types[0])
    if k == "punctuation":
        return all(punct(t) for t in types)
    if k == "capital":
        return all(t == "R:ORTH" for t in types)
    return 1 <= len(types) <= 2 and all(punct(t) or t == "R:ORTH" for t in types)  # runon


# --- Stack Exchange (edits after the cutoff) -----------------------------------------------------------------------------------

SE26 = Path("DATASETS/stackexchange-2026/stackexchange_20260331")
WINDOW26 = ("2025-04-01", "2026-04-01")  # FT1b test window: edits from 2025-04-01 to 2026-03-31 (the 2026-03-31 dump); SE3 trains on edits up to 2025-03-31


def garbage(src, tgt, vocab):
    """Why a pair looks like planted or junk text (Stack Exchange dumps have been poisoned with garbage), or None."""
    from nitpicky_model.spell import known
    for t in (src, tgt):
        ws = re.findall(r"[A-Za-z']+", t)
        if any(len(w) > 22 for w in ws) or re.search(r"\b(\w+)(?:\s+\1\b){2,}", t, re.I):
            return "long word or a word repeated 3 times"
        if re.search(r"https?:|www\.|@\w|[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]|(.)\1{5,}", t):
            return "link, handle, control character or repeated character"
        if ws and sum(w.lower() in vocab or known(w.lower().strip("'")) for w in ws) < 0.85 * len(ws):
            return "under 85% dictionary words"
        if ws and sum(w.isupper() and len(w) > 1 for w in ws) > 0.3 * len(ws):
            return "mostly capitals"
    return None


def get_se26(site):
    """Verify (7z t) and unpack PostHistory.xml of the 2026-03-31 dump file for the site into data/fresh/pool/se26/<site>/."""
    import subprocess
    xml = POOL / "se26" / site / "PostHistory.xml"
    if xml.exists():
        return True
    archive = SE26 / f"{site}.stackexchange.com.7z"
    if not archive.exists():
        return print(site, "not in the 2026 dump folder") or False
    seven = "C:/Program Files/7-Zip/7z.exe"
    copy = POOL / "dl" / f"{site}.26.7z"  # qBittorrent holds the original open; read a copy
    shutil.copyfile(archive, copy)
    try:
        if subprocess.run([seven, "t", "-bso0", "-bsp0", str(copy)], capture_output=True).returncode:
            return print(site, "7z test failed (not finished downloading?)") or False
        subprocess.run([seven, "e", "-y", "-bso0", "-bsp0", f"-o{xml.parent}", str(copy), "PostHistory.xml"], check=True)
    finally:
        copy.unlink()
    return True


def se_site(site, path=None, start=CUTOFF, end="9", tag="se", cutoff_inclusive=True):
    """Pairs from a site's edits dated start <= d < end (strings compare as ISO dates); a pair whose sentence is in a version of the post
    dated before start is dropped."""
    from nitpicky_data.stackedits import SAYS_FIX, changed_pairs, prose
    from nitpicky_data.wiked import usable
    path = path or POOL / "se" / site / "PostHistory.xml"
    body = {"2", "5", "8"}
    fresh = set()
    vocab = set(Path("eval_sets/rewrite_vocab.txt").read_text(encoding="utf-8").split())

    def rows(keep):
        root = None
        for ev, el in ET.iterparse(path, events=("start", "end")):
            if root is None:
                root = el
            if ev == "end" and el.tag == "row":
                if el.get("PostHistoryTypeId") in body and el.get("Text"):
                    keep(el)
                el.clear()
                if el.get("Id") is None and len(root) > 5000:
                    root.clear()

    def first(el):
        if start <= el.get("CreationDate") < end:
            fresh.add(el.get("PostId"))
    rows(first)
    versions = defaultdict(list)
    rows(lambda el: versions[el.get("PostId")].append((el.get("CreationDate"), el.get("PostHistoryTypeId"), el.get("UserId"),
                                                        el.get("Comment") or "", el.get("Text"))) if el.get("PostId") in fresh else None)
    count, found, passages, seen = Counter(), [], [], set()
    for post, vs in versions.items():
        old = set()
        for d, t, u, c, text in vs:
            if d < start:
                old |= {key(s) for para in prose(text) for s in SENTENCE_BREAK.split(para)}
        creator = vs[0][2]
        if start <= vs[0][0] < end:  # a post created in the window: its first body is a rewriter passage candidate
            for para in prose(vs[0][4]):
                passages.append({"text": para, "doc": f"se-{site}-{post}", "source": f"stackexchange-{site}"})
        for (d0, _, _, _, a), (d, t, u, c, b) in zip(vs, vs[1:]):
            if not (start <= d < end) or t == "8":
                continue
            for src, tgt in changed_pairs(a, b):
                count["changed sentence groups"] += 1
                ks, kt = key(src), key(tgt)
                if src == tgt or ks in old or kt in old:
                    count["in a pre-window body of the post"] += 1
                elif ks in seen or kt in seen:
                    count["duplicate"] += 1
                elif not usable(src, tgt):
                    count["not usable (length, 1-3 words, names, numbers, respelling)"] += 1
                elif (why := garbage(src, tgt, vocab)):
                    count[f"sanity filter: {why}"] += 1
                else:
                    seen |= {ks, kt}
                    count["kept"] += 1
                    found.append({"src": src, "tgt": tgt, "doc": f"se-{site}-{post}", "source": "stackexchange", "site": site,
                                  "by_other": u != creator, "says_fix": bool(SAYS_FIX.search(c))})
    funnel(f"{tag}.{site}", {"posts touched in the window": len(versions), **count})
    write_jsonl(POOL / f"{tag}.{site}.jsonl", found)
    write_jsonl(POOL / f"{tag}-passages.{site}.jsonl", passages)


# non-code, English-language sites of the 2026-03-31 dump (the 8 reserved test sites included: this set is test only)
PROSE_SITES = frozenset("""3dprinting academia anime astronomy aviation avp beer bicycles biology boardgames bricks buddhism chemistry chess christianity coffee
cogsci conlang cooking cseducators crafts diy drones earthscience ebooks economics ell english expatriates fitness freelancing gaming gardening
genealogy graphicdesign ham health hermeneutics hinduism history hsm interpersonal islam judaism languagelearning law lifehacks linguistics
literature martialarts matheducators materials mechanics money movies music musicfans mythology opensource outdoors parenting patents pets
philosophy photo physics pm poker politics puzzling robotics rpg scifi skeptics sound space sports sustainability travel ux vegetarianism
woodworking workplace worldbuilding writers""".split())


def se26_ready():
    """Mine every site of the torrent whose file is complete (qBittorrent progress 1) and not mined yet, one at a time."""
    import urllib.request
    api = "http://127.0.0.1:8099/api/v2/torrents/files?hash=95d3cd024872ccb240b867afb7ba4ea275a9d7a8"
    files = json.loads(urllib.request.urlopen(api, timeout=20).read())
    done = {f["name"].split("/")[-1].removesuffix(".stackexchange.com.7z") for f in files
            if f["progress"] == 1 and f["name"].endswith(".stackexchange.com.7z") and ".meta." not in f["name"]}
    todo = sorted(x for x in done if x in PROSE_SITES and not (POOL / f"se26.{x}.jsonl").exists())
    print("complete and not mined:", todo, flush=True)
    for site in todo:
        se26(site)


def se26(site):
    if get_se26(site):
        se_site(site, POOL / "se26" / site / "PostHistory.xml", *WINDOW26, tag="se26")


# --- GitHub Typo Corpus (unused repos) -------------------------------------------------------------------------------------------

def github():
    import gzip

    from nitpicky_data.wiked import usable

    from .everyday_kinds import items_of
    from .github_typo import CORPUS, PROSE_FILES, prose
    keys, repos = excluded_cached()
    count, per, seen, found = Counter(), Counter(), set(), []
    with gzip.open(CORPUS, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            for e in c["edits"]:
                if not e.get("is_typo") or e["src"].get("lang") != "eng" or not PROSE_FILES.search(e["src"]["path"]):
                    continue
                count["prose typo-fix edits"] += 1
                src, tgt = prose(e["src"]["text"]), prose(e["tgt"]["text"])
                if not src or not tgt or src == tgt or not usable(src, tgt):
                    count["not prose / not usable"] += 1
                elif c["repo"] in repos:
                    count["repo used earlier"] += 1
                elif blocked(keys, src, tgt) or key(src) in seen:
                    count["sentence in an earlier set / duplicate"] += 1
                elif items_of(src, tgt):
                    count["kinds-set superset (missing word or run-on split)"] += 1
                elif per[c["repo"]] >= 3:
                    count["repo cap (3)"] += 1
                else:
                    seen.add(key(src))
                    per[c["repo"]] += 1
                    count["kept"] += 1
                    found.append({"src": src, "tgt": tgt, "doc": f"github-{sha(c['repo'])[:12]}", "source": "github"})
    funnel("github", count)
    write_jsonl(POOL / "github.jsonl", found)


# --- Wikipedia (new window) -----------------------------------------------------------------------------------------------------

def wiki(budget=500):
    import difflib

    import nitpicky_data.wiki_recent as W
    from nitpicky_data.wiked import usable
    t0 = time.time()
    W.RAW = POOL / "wiki" / "raw"
    W.RAW.mkdir(parents=True, exist_ok=True)
    edits, slices = [], 0
    # a slice of PAGES_PER_DAY x 500 changes at the end of each day of the window (the full window is too slow to list at one request a second)
    for d in range(5):
        start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(calendar.timegm(time.strptime(WIKI_TO, "%Y-%m-%dT%H:%M:%SZ")) - d * 86400))
        cont = {}
        for page in range(PAGES_PER_DAY):
            if not (W.RAW / f"rc{d}-{page}.json").exists() and time.time() - t0 > budget:
                return print(f"budget spent while listing (day {d}, page {page}, {len(edits)} candidates); run again", flush=True)
            data = W.get({"action": "query", "list": "recentchanges", "rcnamespace": "0", "rctype": "edit", "rcshow": "!bot", "rclimit": "500",
                          "rcprop": "title|ids|sizes|comment|tags|timestamp", "rcstart": start, "rcend": WIKI_FROM, "rcdir": "older", **cont}, f"rc{d}-{page}")
            for rc in data.get("query", {}).get("recentchanges", []):
                c = rc.get("comment", "")
                if (W.SUMMARY.search(c) and not W.REVERT.search(c) and not W.REVERT_TAGS & set(rc.get("tags", []))
                        and abs(rc.get("newlen", 0) - rc.get("oldlen", 0)) <= 30 and rc.get("old_revid")):
                    edits.append(rc)
            cont = data.get("continue", {})
            slices += 1
            if not cont:
                break
    random.Random(7).shuffle(edits)
    edits = edits[:MAX_COMPARES]
    count, found, seen, pages = Counter(), [], set(), set()
    count["recent changes with a typo-like summary"] = len(edits)
    for rc in edits:
        if rc["title"] in pages:
            continue
        name = f"cmp-{rc['revid']}"
        if not (W.RAW / f"{name}.json").exists() and time.time() - t0 > budget:
            count["stopped at the time budget (diffs not read)"] = len(edits) - count["diffs read"]
            break
        body = W.get({"action": "compare", "fromrev": rc["old_revid"], "torev": rc["revid"], "prop": "diff"}, name).get("compare", {}).get("body", "")
        count["diffs read"] += 1
        for old_line, new_line in W.changed_lines(body):
            a, b = W.SPLIT.split(W.clean(old_line)), W.SPLIT.split(W.clean(new_line))
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag == "replace" and i2 - i1 <= 2 and j2 - j1 <= 2 and rc["title"] not in pages:
                    src, tgt = " ".join(a[i1:i2]), " ".join(b[j1:j2])
                    count["changed sentence groups"] += 1
                    if not (W.plain(src) and W.plain(tgt) and usable(src, tgt)):
                        count["not plain / not usable"] += 1
                    elif key(src) in seen:
                        count["duplicate"] += 1
                    else:
                        seen.add(key(src))
                        pages.add(rc["title"])
                        count["kept (one per page)"] += 1
                        found.append({"src": src, "tgt": tgt, "doc": f"wiki-{sha(rc['title'])[:12]}", "source": "wikipedia"})
    funnel("wiki", count)
    write_jsonl(POOL / "wiki.jsonl", found)


# --- casual chat, fiction, passages ---------------------------------------------------------------------------------------------

def casual():
    from . import casual_real as cr
    keys, _ = excluded_cached()
    cr.RATE["discord"] = 1
    old = cr.CASUAL
    cr.CASUAL = Path("data/casual")
    held = {s: set() for s in ("reddit", "twitter", "discord")}
    for s, stream in (("reddit", cr.reddit()), ("twitter", cr.twitter()), ("discord", cr.discord())):
        held[s] = {u for u, *_ in stream}
    cr.CASUAL = POOL / "casual"
    print({s: len(v) for s, v in held.items()}, "users in the shards opened before", flush=True)
    drops = defaultdict(Counter)
    out, near, seen = [], set(), set()
    for s, stream in (("reddit", cr.reddit()), ("twitter", cr.twitter()), ("discord", cr.discord())):
        pool = cr.candidates(s, stream, drops)
        pool.sort(key=lambda r: r["mid"])
        random.Random(f"ft1-{s}").shuffle(pool)
        per_user, per_thread = Counter(), Counter()
        for r in pool:
            t = r["text"]
            k, nd = key(t), (re.sub(r"\d+", "", key(t)), " ".join(re.sub(r"[^a-z]", "", w.lower()) for w in cr.words(t)[:6]))
            why = ("user in a shard opened before" if r["user"] in held[s] else "@mention" if re.search(r"(?<!\w)@\w", t) else
                   "duplicate" if k in seen or nd[0] in near or nd[1] in near else
                   "sentence in an earlier set" if blocked(keys, t) else None)
            seen.add(k)
            if why:
                drops[s][why] += 1
                continue
            near |= set(nd)
            u, th = f"{s}:{r['user']}", r["thread"] and f"{s}:{r['thread']}"
            if per_user[u] >= 2 or (th and per_thread[th] >= 3):
                drops[s]["user/thread cap"] += 1
                continue
            per_user[u] += 1
            per_thread[th] += 1
            drops[s]["kept"] += 1
            out.append({"text": t, "source": s, "doc": f"{s}-{sha(u)[:10]}"})
    cr.CASUAL = old
    for s, c in drops.items():
        funnel(f"casual.{s}", c)
    write_jsonl(POOL / "casual.jsonl", out)


def fiction(passages_too=True):
    from nitpicky_data.gutenberg import paragraphs, usable
    keys, _ = excluded_cached()
    lines, passages, count = [], [], Counter()
    for book in BOOKS:
        paras = paragraphs((POOL / "gutenberg" / f"pg{book}.txt").read_text(encoding="utf-8", errors="replace"))
        got = 0
        for n, para in enumerate(paras):
            sents = SENTENCE_BREAK.split(para)
            if n % 2:  # odd paragraphs give lines, even ones passages: no sentence is in both
                for s in sents:
                    count["sentences"] += 1
                    if not 5 <= len(s.split()) <= 35 or not usable(s):
                        count["not usable"] += 1
                    elif blocked(keys, s):
                        count["in an earlier set"] += 1
                    elif got < 160:
                        got += 1
                        lines.append({"text": s, "source": "fiction", "doc": f"pg{book}"})
            elif 12 <= len(para.split()) <= 90 and all(usable(s) for s in sents) and not blocked(keys, para):
                passages.append({"text": para, "source": "fiction", "doc": f"pg{book}"})
    funnel("fiction", {**count, "lines kept": len(lines), "passage candidates": len(passages)})
    write_jsonl(POOL / "fiction.jsonl", lines)
    write_jsonl(POOL / "fiction-passages.jsonl", passages)


# --- typing the pairs ---------------------------------------------------------------------------------------------------------------

def type_pairs():
    from .grammar import annotator
    keys, _ = excluded_cached()
    ann, out, count = annotator(), [], defaultdict(Counter)
    vocab = set(Path("eval_sets/rewrite_vocab.txt").read_text(encoding="utf-8").split())
    sources = ([POOL / f"se.{s}.jsonl" for s in SE_SITES] + sorted(POOL.glob("se26.*.jsonl")) + [POOL / "github.jsonl", POOL / "wiki.jsonl"])
    seen_pair = set()
    for path in sources:
        if not path.exists():
            continue
        for r in read_jsonl(path):
            if key(r["src"]) in seen_pair:
                count["duplicates"]["across the 2025 and 2026 dumps"] += 1
                continue
            seen_pair.add(key(r["src"]))
            name = r["source"] + (f".{r['site']}" if "site" in r else "")
            if name == "duplicates":
                continue
            count[name]["pairs"] += 1
            if blocked(keys, r["src"], r["tgt"]):
                count[name]["in an earlier set"] += 1
                continue
            if not (r["src"].isascii() and r["tgt"].isascii()):
                count[name]["not ASCII"] += 1
                continue
            why = garbage(r["src"], r["tgt"], vocab) if r["source"] == "stackexchange" else None
            if why:
                count[name][f"sanity filter: {why}"] += 1
                continue
            k = ft_kind(r["src"], r["tgt"])
            if k is None:
                count[name]["no kind (other edits)"] += 1
            elif not errant_agrees(ann, k, r["src"], r["tgt"]):
                count[name][f"ERRANT disagrees ({k})"] += 1
            else:
                count[name][f"typed {k}"] += 1
                out.append({**r, "kind": k})
    for name, c in count.items():
        funnel(f"typed.{name}", c)
    write_jsonl(POOL / "typed.jsonl", out)
    print(Counter((r["source"], r["kind"]) for r in out))


# --- build ---------------------------------------------------------------------------------------------------------------------------

def round_robin(rows, quota, caps, part="", claim=None):
    """Up to `quota` rows, taking from each source in turn (so one source cannot fill a kind), at most caps[source] per document.
    claim {doc: part} (shared between calls) keeps a document in one part (test, probe or hand-labelled sample) only."""
    claim = {} if claim is None else claim
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    used, got = Counter(), []
    while len(got) < quota and any(by.values()):
        for s in list(by):
            while by[s]:
                r = by[s].pop()
                if used[r["doc"]] < caps.get(s, 1) and claim.get(r["doc"], part) == part:
                    used[r["doc"]] += 1
                    claim[r["doc"]] = part
                    got.append(r)
                    break
            if len(got) >= quota:
                break
    return got


def pick(rows, n):
    return [rows.pop() for _ in range(min(n, len(rows)))]


def build():
    from .sealed import fresh_hashes, key_hashes
    rng = random.Random(20261203)
    typed = read_jsonl(POOL / "typed.jsonl")
    caps = {"stackexchange": 2, "github": 3, "wikipedia": 1}
    test, probe, owner_rows, report, claim = [], [], {"errors": [], "casual": [], "fiction": []}, {}, {}
    # the hand-labelled sample is kept as labelled-to-be (data/fresh/owner-sample.v1.jsonl, the first build's file); only top-ups are new
    prev = read_jsonl(FRESH / "owner-sample.v1.jsonl")
    prev_err = [r for r in prev if r["kind"] in KINDS and not r["id"].endswith("-ok")]
    prev_twins = [r for r in prev if r["id"].endswith("-ok")]
    prev_key = {key(r["text"]) for r in prev} | {key(r["fixed"]) for r in prev}
    claim.update({r["doc"]: "owner" for r in prev_err})
    for k in KINDS:
        rows = [r for r in typed if r["kind"] == k and key(r["src"]) not in prev_key and key(r["tgt"]) not in prev_key]
        rng.shuffle(rows)
        seen_src = set()
        rows = [r for r in rows if not (key(r["src"]) in seen_src or seen_src.add(key(r["src"])))]
        n_pool = len(rows)
        have = [r for r in prev_err if r["kind"] == k]
        want = min(OWNER_PER_KIND, max(3, n_pool // 12)) + OWNER_EXTRA.get(k, 0)  # a scarce kind keeps most of its items for the test
        owner = round_robin(rows, max(0, want - len(have)), caps, "owner", claim)  # top-up only
        for r in owner:
            rows.remove(r)
        owner_rows["errors"] += have
        probe_k = round_robin(rows, min(PROBE_PER_KIND, max(2, n_pool // 25)), caps, "probe", claim)
        for r in probe_k:
            rows.remove(r)
        body = round_robin(rows, TEST_N[k], caps, "test", claim)
        report[k] = {"pool": n_pool, "test": len(body), "probe": len(probe_k), "owner": len(owner)}
        for part, dest in ((owner, owner_rows["errors"]), (probe_k, probe), (body, test)):
            for r in part:
                dest.append({"id": f"ft-{k}-{r['source'][:4]}-{sha(r['src'])[:8]}", "source": r["source"], "kind": k, "text": r["src"], "fixed": r["tgt"], "doc": r["doc"]})

    def with_twins(rows, seen):
        out = []
        for r in rows:
            out.append(r)
            if r["fixed"] not in seen and r["fixed"] != r["text"]:  # exact text: a capital or comma fix has the same letters-only key
                seen.add(r["fixed"])
                out.append({**r, "id": r["id"] + "-ok", "text": r["fixed"]})
        return out
    twin_keys = set()
    test_rows, probe_rows = with_twins(test, twin_keys), with_twins(probe, twin_keys)
    # twins of our items: 90 of them, to check "is the correct text really correct"
    owner_twins = prev_twins
    # chat, fiction, passages
    for name, path, n_test, per in (("casual", "casual.jsonl", CASUAL_N, 45), ("fiction", "fiction.jsonl", FICTION_N, 45)):
        rows = read_jsonl(POOL / path)
        n_pool = len(rows)
        rng.shuffle(rows)
        caps2 = {"fiction": 160, "reddit": 2, "twitter": 2, "discord": 2}
        have = [r for r in prev if r["kind"] == name]
        prev_docs = {r["doc"] for r in have} if name == "casual" else set()  # a chat user stays on one side; a book is shared
        rows = [r for r in rows if key(r["text"]) not in prev_key and r["doc"] not in prev_docs]
        p = round_robin(rows, 10, caps2)
        for r in p:
            rows.remove(r)
        t = round_robin(rows, n_test, caps2)
        mk = lambda r: {"id": f"ft-{name}-{sha(r['text'])[:10]}", "source": r["source"], "kind": name, "text": r["text"], "fixed": r["text"], "doc": r["doc"]}
        owner_rows[name] = have
        probe_rows += [mk(r) for r in p]
        test_rows += [mk(r) for r in t]
        report[name] = {"pool": n_pool, "test": len(t), "probe": len(p), "owner": len(have)}
    passages = []
    for path in [POOL / "fiction-passages.jsonl"] + [POOL / f"se-passages.{x}.jsonl" for x in SE_SITES] + sorted(POOL.glob("se26-passages.*.jsonl")):
        passages += read_jsonl(path)
    passages = [r for r in passages if 12 <= len(r["text"].split()) <= 90 and not blocked(excluded_cached()[0], r["text"])]
    strata = {"short": (12, 24), "medium": (25, 49), "long": (50, 90)}
    rng.shuffle(passages)
    for s, (lo, hi) in strata.items():
        pool_s = [r for r in passages if lo <= len(r["text"].split()) <= hi]
        fic, se = [r for r in pool_s if r["source"] == "fiction"], [r for r in pool_s if r["source"] != "fiction"]
        got = pick(fic, PASSAGE_N // 6) + pick(se, PASSAGE_N // 3 - PASSAGE_N // 6)
        got += pick(fic + se, PASSAGE_N // 3 - len(got))  # a short source tops up from the other
        for n, r in enumerate(got):
            row = {"id": f"ft-passage-{s}-{n}", "source": r["source"], "kind": "passage", "stratum": s, "text": r["text"], "fixed": r["text"], "doc": r["doc"]}
            (probe_rows if n < 3 else test_rows).append(row)
    report["passages"] = {"test": sum(r["kind"] == "passage" for r in test_rows), "probe": sum(r["kind"] == "passage" for r in probe_rows)}
    # every document is in exactly one of test / probe / hand-labelled
    docs = lambda rows: {r["doc"] for r in rows if r["kind"] in KINDS}
    owner_all = owner_rows["errors"] + owner_twins + owner_rows["casual"] + owner_rows["fiction"]
    assert not (docs(test_rows) & docs(probe_rows)), "document in both test and probe"
    texts = lambda rows: {key(r["text"]) for r in rows} | {key(r["fixed"]) for r in rows}
    assert not (texts(test_rows) & texts(probe_rows)) and not (texts(test_rows) & texts(owner_all)), "a text is in two parts"
    FRESH.mkdir(parents=True, exist_ok=True)
    write_jsonl(FRESH / "test.jsonl", test_rows)
    write_jsonl(FRESH / "probe.jsonl", probe_rows)
    write_jsonl(FRESH / "owner-sample.jsonl", owner_all)
    hashes = key_hashes(test_rows + probe_rows + owner_all)
    hashes |= training_hashes()  # sources other workers trained on after the set was designed (ErAConD, WriteStreakEN pairs)
    kept = len(fresh_hashes() - hashes)
    hashes |= fresh_hashes()  # and whatever else other workers merged into the file: a rebuild never drops lines
    Path("eval_sets/fresh_keys.sha").write_text("".join(h + "\n" for h in sorted(hashes)), encoding="ascii")
    from .sealed import POSTS, post_hash
    posts = {post_hash(m.group(1), m.group(2)) for r in test_rows + probe_rows + owner_all
             for m in [re.fullmatch(r"se-([a-z0-9]+)-(\d+)", r["doc"])] if m}  # the posts of every item, from the rows in memory
    POSTS.write_text("".join(h + chr(10) for h in sorted(posts)), encoding="ascii")
    print(f"fresh_posts.sha: {len(posts)} Stack Exchange posts")
    print(f"fresh_keys.sha: {len(hashes)} hashes ({kept} extra lines from the old file kept)")
    print(json.dumps(report, indent=1))
    print("test rows", len(test_rows), "probe", len(probe_rows), "owner sample", len(owner_all), "keys", len(hashes))
    print("data/fresh/test.jsonl SHA-256:", hashlib.sha256((FRESH / "test.jsonl").read_bytes()).hexdigest())
    (FRESH / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def get_site(site, workers=16, chunk=4_000_000):
    """Download the site's 7z from the 2025-06-30 dump in resumable parallel ranges (one stream runs at about 30 KB/s, 16 at about 1.5 MB/s),
    then unpack PostHistory.xml into data/fresh/pool/se/<site>/ and delete the archive. Prints progress; rerun to resume."""
    import subprocess
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    url = f"https://archive.org/download/stackexchange_20250630/stackexchange_20250630/{site}.stackexchange.com.7z"
    xml = POOL / "se" / site / "PostHistory.xml"
    if xml.exists():
        return print(site, "already unpacked")
    dl = POOL / "dl" / f"{site}.parts"
    dl.mkdir(parents=True, exist_ok=True)
    size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
    spans = [(i, lo, min(lo + chunk, size) - 1) for i, lo in enumerate(range(0, size, chunk))]
    t0, done = time.time(), [0]

    def one(span):
        i, lo, hi = span
        part = dl / f"{i:05d}"
        for attempt in range(8):
            if part.exists() and part.stat().st_size == hi - lo + 1:
                return
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if len(data) == hi - lo + 1:
                    part.write_bytes(data)
                    done[0] += len(data)
                    return
            except Exception:
                time.sleep(2 * attempt + 1)
        raise RuntimeError(f"{site}: chunk {i} failed")
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(one, sp) for sp in spans]
        while not all(f.done() for f in futures):
            time.sleep(30)
            have = sum(p.stat().st_size for p in dl.iterdir())
            rate = done[0] / (time.time() - t0)
            print(f"{site}: {have / 1e6:.0f} of {size / 1e6:.0f} MB, {rate / 1e6:.2f} MB/s this run, ETA {(size - have) / max(rate, 1) / 60:.0f} min", flush=True)
        for f in futures:
            f.result()
    archive = POOL / "dl" / f"{site}.7z"
    with open(archive, "wb") as out:
        for part in sorted(dl.iterdir()):
            out.write(part.read_bytes())
    if archive.stat().st_size != size:
        raise RuntimeError(f"{site}: size mismatch")
    subprocess.run(["C:/Program Files/7-Zip/7z.exe", "e", "-y", "-bso0", "-bsp0", f"-o{xml.parent}", str(archive), "PostHistory.xml"], check=True)
    for part in dl.iterdir():
        part.unlink()
    dl.rmdir()
    archive.unlink()
    print(site, f"unpacked, {size / 1e6:.0f} MB downloaded in {(time.time() - t0) / 60:.1f} min", flush=True)


def training_hashes():
    """Key hashes of every string in data/eracond/*.jsonl and data/writestreak/*.jsonl (the later training sources), whole text and sentences."""
    out = set()
    for pattern in ("data/eracond/*.jsonl", "data/writestreak/*.jsonl"):
        for p in sorted(glob.glob(pattern)):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                stack = [json.loads(line)]
                while stack:
                    o = stack.pop()
                    if isinstance(o, str):
                        out |= {h16(k) for k in {key(o)} | {key(x) for x in SENTENCE_BREAK.split(o)} if len(k) >= 8}
                    elif isinstance(o, dict):
                        stack += list(o.values())
                    elif isinstance(o, list):
                        stack += o
    return out


def selftest():
    assert ft_kind("We should go to the park, if the weather is nice today ok.", "We should go to the park if the weather is nice today ok.") == "punctuation"
    assert ft_kind("I will see you tommorow at the usual place near work.", "I will see you tomorrow at the usual place near work.") == "spelling"
    assert ft_kind("It was late so we went home. then he called.", "It was late so we went home. Then he called.") == "capital"
    assert ft_kind("We don't our model very much at all today.", "We don't want our model very much at all today.") == "missing"
    from .grammar import annotator
    ann = annotator()
    assert errant_agrees(ann, "spelling", "I will see you tommorow at the park.", "I will see you tomorrow at the park.")
    assert errant_agrees(ann, "punctuation", "However we left early.", "However, we left early.")
    assert not errant_agrees(ann, "missing", "However we left early.", "However, we left early.")
    v = {"the", "of", "and", "a", "to", "in", "is", "that", "it", "was", "for", "on", "are", "with", "as", "at", "be", "this"}
    assert garbage("It is a fine day for it.", "It is a fine day for us.", v) is None
    assert garbage("Buy cheap pills at http://x.com now please.", "Buy cheap pills at http://y.com now please.", v)
    assert garbage("It is is is a fine day for it.", "It is a fine day for it.", v)
    assert garbage("Xqzvbnm klpwrt zzzqx fghjk plmnb it is a.", "Xqzvbnm klpwrt zzzqx fghjk plmnb it was a.", v)
    rows = [{"source": "a", "doc": f"a{n % 3}"} for n in range(9)] + [{"source": "b", "doc": f"b{n}"} for n in range(2)]
    got = round_robin(rows, 6, {"a": 2})
    assert len(got) == 6 and Counter(r["source"] for r in got) == Counter(a=4, b=2) and max(Counter(r["doc"] for r in got).values()) <= 2
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    {"selftest": selftest, "exclude": excluded, "exclude-more": lambda: excluded(MORE), "get": lambda: [get_site(x) for x in sys.argv[2:]], "se26": lambda: [se26(x) for x in sys.argv[2:]], "se26-ready": se26_ready, "se": lambda: [se_site(s) for s in (sys.argv[2:] or SE_SITES)], "github": github,
     "wiki": lambda: wiki(float(sys.argv[2]) if len(sys.argv) > 2 else 500), "casual": casual, "fiction": fiction,
     "type": type_pairs, "build": build}[step]()
