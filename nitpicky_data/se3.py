"""Every non-code Stack Exchange site of the 2024-03-31 dump, two pools of real third-party fixes, new rows on top of SE2.

STEP 1-2 here (the rule is in "SE3"). Only the 2024-03-31 dump (Internet Archive item `stackexchange`, CC BY-SA): an edit dated after
2024-03-31 is dropped (FT1's sealed set uses the 2025-06-30 dump), the 8 reserved test sites are never read, and every sentence is checked against
open_set.test_sentences() (which includes eval_sets/fresh_keys.sha once FT1 has written it) and, in `build`, against the hash file itself.

uv run --no-sync python -m nitpicky_data.se3 sites                 # the site list + skips (data/se3/sites.json)
uv run --no-sync python -m nitpicky_data.se3 work [N]              # N parallel workers: download, extract PostHistory, measure code share, mine, delete
uv run --no-sync python -m nitpicky_data.se3 mine-local <site> <xml>   # an XML already on disk (the 19 + 48 earlier sites)
uv run --no-sync python -m nitpicky_data.se3 selftest
Outputs (gitignored): data/se3/pairs/<site>.jsonl (edits by someone else, SE's usable() pairs), data/se3/unchanged/<site>.jsonl, data/se3/done/<site>.json.
"""
import html
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from nitpicky_eval.sealed import fresh_hashes

from .open_set import key, test_sentences
from .rewrite_set import SENTENCE_BREAK
from .stackedits import BODY, changed_pairs
from .wiked import usable

ROOT = Path("data/se3")
CUT = "2024-04-01"  # the dump is dated 2024-03-31: an edit created on or after this is out (FT1's fresh set)
TAR = r"C:\Windows\System32\tar.exe"  # bsdtar reads 7z; git-bash's GNU tar does not
URL = "https://archive.org/download/stackexchange/{}"
RESERVED = {"bicycles", "boardgames", "chess", "gaming", "mechanics", "sports", "woodworking", "writers"}
CODE_MAX = 0.40
PER_EDIT = 6  # untouched sentences kept per copyedit (the build samples from them)
# Programming Q&A by their own descriptions: skipped without a download. Every other site is MEASURED (code share of the sampled posts).
PROGRAMMING = set("""codegolf codereview tex mathematica emacs vi dba drupal wordpress joomla magento craftcms sharepoint salesforce sitecore tridion
expressionengine civicrm arduino eosio solana substrate ethereum cardano tezos iota stellar monero proofassistants homebrew langdev stackapps""".split())
PLAIN_MARKUP = re.compile(r"[$\\{}<>|^_=`~]|\[|\]|\(\)|http|www\.|\.com\b")  # math, code and link debris: dropped from the NEW sites' rows (not SE2's strict rule)


def site_of(filename):
    return re.sub(r"(\.stackexchange)?\.(com|net)\.7z$|\.7z$", "", filename)


def sites():
    """data/se3/sites.json: the dump's non-meta, non-Stack-Overflow sites with their 7z names and sizes, and why a site is skipped before download."""
    files = json.loads((ROOT / "files.json").read_text())
    out = {}
    for name, size in files:
        if not name.endswith(".7z") or "stackoverflow" in name or ".meta." in name or name.startswith("meta."):
            continue
        s = site_of(name)
        why = "reserved test site" if s in RESERVED else "programming Q&A by description" if s in PROGRAMMING else ""
        out[s] = {"file": name, "mb": round(size / 1e6, 1), "skip": why}
    (ROOT / "sites.json").write_text(json.dumps(out, indent=1))
    old = {p.name.split(".")[0] for d in ("data/stackexchange", "data/stackexchange-more", "data/stackexchange-test") for p in Path(d).glob("*")
           if p.name.endswith("PostHistory.xml") or p.is_dir()}
    todo = [s for s, v in out.items() if not v["skip"] and s not in old]
    print(f"{len(out)} sites in the dump; {sum(bool(v['skip']) for v in out.values())} skipped by rule; {len(old & set(out))} already local; "
          f"{len(todo)} to fetch, {sum(out[s]['mb'] for s in todo) / 1000:.1f} GB of 7z")
    return out, todo


def code_chars(text):
    """Characters of a post's Markdown that are code: fenced blocks, indented lines, inline backticks, <pre>/<code>."""
    n = sum(len(m) for m in re.findall(r"```.*?```", text, flags=re.S))
    rest = re.sub(r"```.*?```", "", text, flags=re.S)
    n += sum(len(l) for l in rest.split("\n") if l.startswith(("    ", "\t")))
    n += sum(len(m) for m in re.findall(r"`[^`\n]+`", rest))
    n += sum(len(m) for m in re.findall(r"<(?:pre|code)>.*?</(?:pre|code)>", rest, flags=re.S))
    return n


LINE = re.compile(r'PostHistoryTypeId="(\d+)" PostId="(\d+)"')
TEXT = re.compile(r' Text="(.*?)" (?:ContentLicense|UserDisplayName|UserId)=', re.S)
DATE = re.compile(r'CreationDate="(\d{4}-\d\d-\d\d)')


def scan(xml, newest=None):
    """(body revisions per post, code share of a sample of the initial bodies). One cheap line pass; no XML parse. `newest`, a dict, gets the date
    of each post's latest body revision."""
    n, tot, code, k = Counter(), 0, 0, 0
    with open(xml, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m and m.group(1) in BODY:
                n[m.group(2)] += 1
                if newest is not None and (d := DATE.search(line)) and d.group(1) > newest.get(m.group(2), ""):
                    newest[m.group(2)] = d.group(1)
                if m.group(1) == "2":
                    k += 1
                    if k % 20 == 0 and (t := TEXT.search(line)):
                        text = html.unescape(t.group(1))
                        tot, code = tot + len(text), code + code_chars(text)
    return n, (code / tot if tot else 0.0)


def plain(s):
    """SE2's untouched-sentence test."""
    return s.isascii() and 8 <= len(s.split()) <= 50 and s[:1].isupper() and s[-1:] in ".?!" and "http" not in s and "  " not in s


def sentences(markdown):
    from .stackedits import prose
    return [s for para in prose(markdown) for s in SENTENCE_BREAK.split(para)]


def mine(site, xml, held=None, window=None):
    """Pairs of edits by someone other than the post's initial author (stackedits.site_pairs' pairs, same usable()), and the sentences those edits
    left word for word. Only posts with 2+ body revisions are held in memory."""
    held = test_sentences() if held is None else held
    newest = {} if window else None
    counts, share = scan(xml, newest)
    fresh = fresh_hashes() if window else set()
    fsha = __import__("hashlib").sha256(Path("eval_sets/fresh_keys.sha").read_bytes()).hexdigest()[:12]
    marked = set()  # window mode: posts one of whose edited sentences is in the sealed fresh set
    left, last, owner, seen, pairs, keeps, st = dict(counts), {}, {}, set(), [], [], Counter()
    for _, row in ET.iterparse(xml):
        if row.tag == "row" and row.get("PostHistoryTypeId") in BODY and row.get("Text"):
            post, text = row.get("PostId"), row.get("Text")
            if counts.get(post, 0) >= 2:
                if row.get("PostHistoryTypeId") == "2":
                    owner[post] = row.get("UserId")
                day = row.get("CreationDate", "")[:10]
                if post in last and (window[0] <= day <= window[1] if window else day < CUT[:10]) and row.get("UserId") != owner.get(post):
                    st["other_edits"] += 1
                    got = 0
                    for src, tgt in changed_pairs(last[post], text):
                        k = key(src)
                        if fresh and (hashlib_h(k) in fresh or hashlib_h(key(tgt)) in fresh):
                            marked.add(post)
                        if src != tgt and k not in seen and k not in held and key(tgt) not in held and usable(src, tgt):
                            seen.add(k)
                            got += 1
                            pairs.append({"site": site, "doc": f"se-{site}-{post}", "rev": row.get("Id"), "ptype": row.get("PostHistoryTypeId"), "date": row.get("CreationDate", "")[:10],
                                          "comment": (row.get("Comment") or "")[:120], "input": src, "target": tgt})
                    if got:
                        st["edits_with_pairs"] += 1
                        before = set(sentences(last[post]))
                        for s in list(dict.fromkeys(sentences(text)))[:200]:
                            if s in before and plain(s) and key(s) not in held:
                                keeps.append({"site": site, "doc": f"se-{site}-{post}", "rev": row.get("Id"), "text": s})
                                if sum(1 for r in keeps[-PER_EDIT:] if r["rev"] == row.get("Id")) >= PER_EDIT:
                                    break
                last[post] = text
                left[post] -= 1
                if left[post] == 0:
                    del last[post]
        row.clear()
    sfx = "2026" if window else ""
    ROOT.joinpath("pairs" + sfx).mkdir(exist_ok=True)
    ROOT.joinpath("unchanged" + sfx).mkdir(exist_ok=True)
    if window:  # the leak rule: a post edited after the training window, or touching a sealed item, is excluded entirely (all dumps)
        (ROOT / "leak").mkdir(exist_ok=True)
        late = sorted(p for p, d in newest.items() if d > window[1])
        (ROOT / "leak" / f"{site}.json").write_text(json.dumps({"late": late, "fresh": sorted(marked)}), encoding="utf-8")
        st["late_posts"], st["fresh_posts"], st["fresh_sha"] = len(late), len(marked), fsha
    ROOT.joinpath("pairs" + sfx, f"{site}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")
    ROOT.joinpath("unchanged" + sfx, f"{site}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keeps), encoding="utf-8")
    return {"posts_multi": sum(v >= 2 for v in counts.values()), "pairs": len(pairs), "unchanged": len(keeps), "code_share": round(share, 3), **st}


def finish(site, info):
    (ROOT / "done").mkdir(exist_ok=True)
    (ROOT / "done" / f"{site}.json").write_text(json.dumps(info))
    print(site, json.dumps(info), flush=True)


def fetch(site, meta):
    t0 = time.time()
    raw = ROOT / "raw" / site
    raw.mkdir(parents=True, exist_ok=True)
    arc = raw / meta["file"]
    for attempt in range(60):  # archive.org nodes differ widely in speed: drop a crawling connection (rc 28) and resume on another
        rc = subprocess.run(["curl", "-sSL", "--retry", "6", "--retry-delay", "5", "-C", "-", "--speed-limit", "1500000", "--speed-time", "25",
                             "-o", str(arc), URL.format(meta["file"])]).returncode
        if rc == 0:
            break
        assert rc in (28, 18, 56, 92), f"curl rc {rc}"
    subprocess.run([TAR, "-xf", str(arc), "-C", str(raw), "PostHistory.xml"], check=True)
    arc.unlink()  # the archive goes as soon as PostHistory is out
    xml = raw / "PostHistory.xml"
    info = {"archive_mb": meta["mb"], "xml_mb": round(xml.stat().st_size / 1e6, 1)}
    counts, share = scan(xml)
    info["code_share"] = round(share, 3)
    if share > CODE_MAX:
        info |= {"decision": f"skipped: code share {share:.2f} > {CODE_MAX}"}
    else:
        info |= {"decision": "mined"} | mine(site, xml)
    xml.unlink()
    raw.rmdir()
    info["seconds"] = round(time.time() - t0)
    finish(site, info)


def work(n="3"):
    """n worker processes; each claims the largest unclaimed site by an exclusive claim file."""
    allsites, todo = sites()
    (ROOT / "claims").mkdir(exist_ok=True)
    for _ in range(int(n)):
        subprocess.Popen([sys.executable, "-m", "nitpicky_data.se3", "worker"], cwd=os.getcwd(),
                         stdout=open(ROOT / f"worker{_}.log", "a"), stderr=subprocess.STDOUT)


def worker():
    allsites, todo = sites()
    for s in sorted(todo, key=lambda s: -allsites[s]["mb"]):
        if (ROOT / "done" / f"{s}.json").exists():
            continue
        try:
            fd = os.open(ROOT / "claims" / s, os.O_CREAT | os.O_EXCL)
            os.close(fd)
        except FileExistsError:
            continue
        try:
            fetch(s, allsites[s])
        except Exception as e:  # leave the claim so nobody loops on it; `retry` clears claims without a done file
            print(s, "FAILED", repr(e), flush=True)


# --- the 2026-03-31 dump: edits dated 2024-04-01 .. 2025-03-31 are training data -------------------------

WINDOW = ("2024-04-01", "2026-03-31")  # All edits up to the 2026-03-31 dump are training, except posts the sealed fresh set uses (leak rule)
SE26 = Path("DATASETS/stackexchange-2026/stackexchange_20260331")
TORRENT = "http://127.0.0.1:8099/api/v2/torrents/files?hash=95d3cd024872ccb240b867afb7ba4ea275a9d7a8"


def ready26():
    """{site: file} of the torrent's site archives that are 100% complete (read only; qBittorrent is never touched)."""
    import urllib.request
    fs = json.load(urllib.request.urlopen(TORRENT, timeout=30))
    out, pending = {}, set()
    for f in fs:
        name = f["name"].split("/")[-1]
        if not name.endswith(".7z") or "stackoverflow" in name or ".meta." in name or name.startswith("meta."):
            continue
        site = site_of(name)
        if site in RESERVED or site in PROGRAMMING:
            continue
        (out.__setitem__(site, name) if f["progress"] == 1 else pending.add(site))
    return out, pending


def fetch26(site, name):
    t0 = time.time()
    raw = ROOT / "raw26" / site
    local = Path("data/fresh/pool/se26") / site / "PostHistory.xml"  # FT1's unpacked copy of the same 2026 file, when it has one: no second extraction
    if not local.exists():
        raw.mkdir(parents=True, exist_ok=True)
        subprocess.run([TAR, "-xf", str(SE26 / name), "-C", str(raw), "PostHistory.xml"], check=True)  # bsdtar checks the CRC: a broken file fails here
    xml = local if local.exists() else raw / "PostHistory.xml"
    info = {"xml_mb": round(xml.stat().st_size / 1e6, 1), "archive_mb": round((SE26 / name).stat().st_size / 1e6, 1), "from_ft1_copy": local.exists()} | mine(site, xml, window=WINDOW)
    if not local.exists():
        xml.unlink()
        raw.rmdir()
    (ROOT / "done26").mkdir(exist_ok=True)
    (ROOT / "done26" / f"{site}.json").write_text(json.dumps(info | {"seconds": round(time.time() - t0)}))
    print(site, json.dumps(info), flush=True)


def ready_local():
    """The torrent's API is gone (qBittorrent closed): all 136 files are complete, so take every site archive on disk."""
    out = {}
    for f in SE26.glob("*.7z"):
        if "stackoverflow" in f.name or ".meta." in f.name or f.name.startswith("meta."):
            continue
        site = site_of(f.name)
        if site not in RESERVED and site not in PROGRAMMING:
            out[site] = f.name
    return out, set()


def worker26():
    (ROOT / "claims26").mkdir(exist_ok=True)
    while True:
        try:
            ready, pending = ready26()
        except OSError:
            ready, pending = ready_local()
        todo = [s for s in sorted(ready, key=lambda s: -(SE26 / ready[s]).stat().st_size) if not (ROOT / "done26" / f"{s}.json").exists()]
        did = False
        for s in todo:
            try:
                os.close(os.open(ROOT / "claims26" / s, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            did = True
            try:
                fetch26(s, ready[s])
            except Exception as e:
                print(s, "FAILED", repr(e), flush=True)
        if not did:
            if not pending:
                return
            time.sleep(60)


def work26(n="3"):
    for i in range(int(n)):
        subprocess.Popen([sys.executable, "-m", "nitpicky_data.se3", "worker26"], cwd=os.getcwd(), stdout=open(ROOT / f"worker26-{i}.log", "a"), stderr=subprocess.STDOUT)


def mine_local(site, xml):
    finish(site, {"decision": "mined local", **mine(site, Path(xml))})



# --- STEP 2: pools --------------------------------------------------------------------------------------------------------------

STRICT = re.compile(r"typo|grammar|spelling|spelt|punctuat|capitali[sz]|proofread|copy ?edit", re.I)  # se2.STRICT, word for word
WEB3H_UNCHANGED = 35_572 / 74_809  # the share SE2 and SE3 keep in every pool (47.6%)
PER_DOC = 2
MAX_EDITS, MAX_SHARE = 3, 0.20
DET = set("a an the this that these those my your his her its our their some any no every each another such either neither both all".split())
PREP = set("of in on at to for with by from about into onto over under between among through during before after above below against without within "
           "upon toward towards around across behind beyond near off out up down as than like per via".split())
PRON = set("i me my mine myself you your yours yourself he him his himself she her hers herself it its itself we us our ours ourselves they them their "
           "theirs themselves who whom whose which what that this these those one someone anyone everyone nobody".split())
CONJ = set("and but or nor so yet for because although though while whereas if unless since until when whenever where that whether".split())
AUX = set("be is are was were been being am have has had having do does did will would shall should can could may might must ca wo 's 're 've 'd 'll 'm n't not".split())
FUNC = DET | PREP | PRON | CONJ | AUX | {"to", ",", "not"}
GRAMMAR = {"DET", "PREP", "PRON", "CONJ", "PART"}
VERB_FORMS = {"VERB:SVA", "VERB:TENSE", "VERB:FORM"}
SMALLWORD = re.compile(r"[A-Za-z']+")


def words(s):
    return [w.lower().replace("’", "'") for w in SMALLWORD.findall(s)]


def pair_ok(src, tgt):
    """Content filter step 0, on the text: no markup debris, the same digits, no URLs."""
    return not (PLAIN_MARKUP.search(src) or PLAIN_MARKUP.search(tgt) or chr(0xFFFD) in src + tgt) and re.findall(r"\d+", src) == re.findall(r"\d+", tgt)


def edit_allowed(t, o, c, conf):
    """ERRANT edit type t, old text o, new text c: one of the small grammar-error kinds, with no content word added or swapped."""
    op, _, cat = t.partition(":")
    ow, cw = words(o), words(c)
    if t == "R:SPELL":
        return True
    if t == "R:ORTH":
        return o.lower() == c.lower()  # capitals only; spacing is another thing
    if cat == "PUNCT":
        return True
    if op == "R" and len(ow) == 1 and len(cw) == 1 and (ow[0], cw[0]) in conf:
        return True  # a real-word swap from the frozen confusion sets (their/there, its/it's ...)
    if cat in GRAMMAR or cat in VERB_FORMS or t == "M:VERB":
        if op == "R" and cat in VERB_FORMS:
            return True  # a verb form of the same word: is/are, go/went, going/to go
        return all(w in FUNC for w in (cw if op != "U" else ow)) and (op != "R" or all(w in FUNC for w in ow))
    return t == "R:NOUN:NUM"


def judge(row, conf):
    """(kept, reason) for a typed candidate {eds: [[type, o, c, o_start, o_end, c_start, c_end]], ntok}."""
    eds = row["eds"]
    if not eds:
        return False, "no ERRANT edit"
    if len(eds) > MAX_EDITS:
        return False, "more than 3 edits"
    if sum(max(e[4] - e[3], e[6] - e[5]) for e in eds) > MAX_SHARE * row["ntok"]:
        return False, "more than 20% of tokens"
    bad = [e[0] for e in eds if not edit_allowed(e[0], e[1], e[2], conf)]
    return (False, "type " + bad[0]) if bad else (True, "ok")


_A = None


def type_chunk(rows):
    """ERRANT edits of (input -> target) for a chunk of rows; run inside worker processes."""
    global _A
    from nitpicky_eval.grammar import annotator
    _A = _A or annotator()
    a = _A
    docs = list(a.nlp.pipe([x for r in rows for x in (r["input"], r["target"])], batch_size=64))
    out = []
    for r, d1, d2 in zip(rows, docs[::2], docs[1::2]):
        eds = [[e.type, e.o_str, e.c_str, e.o_start, e.o_end, e.c_start, e.c_end] for e in a.annotate(d1, d2)]
        out.append({"k": r["input"] + "|" + r["target"], "eds": eds, "ntok": len(d1)})
    return out


def pool(*_):
    """data/se3/cands.jsonl: every by-other pair of every mined site, minus SE2's and web3h's rows, evaluated sets, the reserved sites, the sealed
    fresh set (eval_sets/fresh_keys.sha), reverts and markup debris. strict = SE2's comment filter, flagged here, judged in `build`."""
    bl = blockers()
    rows = [json.loads(l) | {"dump": d} for d, dd in (("2024", "pairs"), ("2026", "pairs2026")) for p in sorted((ROOT / dd).glob("*.jsonl"))
            for l in p.read_text(encoding="utf-8").splitlines()]
    leaky, gone = leaks(), Counter()
    pairs_seen = {(r["input"], r["target"]) for r in rows}  # exact text: key() drops punctuation and case, which made every comma edit its own revert
    st, out, keys = Counter(), [], set()
    fresh = bl[4] or set()
    fresh_hits = sum(hashlib_h(key(r["input"])) in fresh or hashlib_h(key(r["target"])) in fresh for r in rows)  # asked for by FT1 (reported, then dropped below)
    for r in rows:
        ki, kt = key(r["input"]), key(r["target"])
        why = ("after window" if r["date"] > WINDOW[1] else "leak: post of the sealed fresh set (fresh_posts.sha) or one of its sentences in fresh_keys.sha" if leaky(r)
               else "garbage text" if garbage(r["target"]) or garbage(r["input"], "source")
               else blocked_by(r["input"], bl) or blocked_by(r["target"], bl)
               or ("revert" if (r["target"], r["input"]) in pairs_seen else "markup" if not pair_ok(r["input"], r["target"]) else "duplicate" if (r["input"], r["target"]) in keys else ""))
        if why:
            st[why] += 1
            continue
        keys.add((r["input"], r["target"]))
        gone["kept " + r["dump"]] += 1
        out.append(r | {"strict": bool(STRICT.search(r["comment"]))})
    (ROOT / "cands.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(json.dumps({"mined_pairs": len(rows), "dropped": dict(st), "candidates": len(out), "strict": sum(r["strict"] for r in out),
                      "fresh_keys": len(fresh), "pairs_matching_sealed_fresh_set": fresh_hits, "by_dump": dict(gone),
                      "fresh_posts": leaky.n_posts, "sites_without_2026_leak_file": sorted({r["site"] for r in rows} - leaky.sites),
                      "kept_per_year_2026_dump": dict(sorted(Counter(r["date"][:4] for r in out if r["dump"] == "2026").items())),
                      "kept_to_2025_03_31": sum(r["date"] <= "2025-03-31" for r in out), "kept_per_month_since_2025_01":
                      dict(sorted(Counter(r["date"][:7] for r in out if r["date"] >= "2025-01").items()))}, indent=1))


def hashlib_h(k):
    import hashlib
    return hashlib.sha256(k.encode("utf-8")).hexdigest()[:16]


def to_type():
    """Every non-strict candidate (the content pool's input) + 10,000 seeded strict ones (for the per-type report only)."""
    import random
    rows = [json.loads(l) for l in (ROOT / "cands.jsonl").read_text(encoding="utf-8").splitlines()]
    strict = [r for r in rows if r["strict"]]
    random.Random(16).shuffle(strict)
    return [r for r in rows if not r["strict"]] + strict[:10_000]


def typed_map():
    return {t["k"]: t for t in (json.loads(l) for l in (ROOT / "typed.jsonl").read_text(encoding="utf-8").splitlines())} if (ROOT / "typed.jsonl").exists() else {}


def typed(budget="3000"):
    """ERRANT-type what is not typed yet in to_type() (3 processes) -> data/se3/typed.jsonl, keyed by input|target; stops after `budget` seconds."""
    import multiprocessing as mp
    have = set(typed_map())
    rows = [r for r in to_type() if r["input"] + "|" + r["target"] not in have]
    t0, chunk, pos = time.time(), 400, 0
    print(len(rows), "to type", flush=True)
    with mp.Pool(3) as p, open(ROOT / "typed.jsonl", "a", encoding="utf-8") as out:
        while pos < len(rows) and time.time() - t0 < float(budget):
            batch = rows[pos:pos + 6 * chunk]
            for res in p.map(type_chunk, [batch[i:i + chunk] for i in range(0, len(batch), chunk)]):
                out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
            out.flush()
            pos += len(batch)
            print(f"typed {pos}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    print("done" if pos >= len(rows) else "more to do")


def conf_pairs():
    from nitpicky_eval.mc import confusion_pairs
    return {(a.replace("’", "'"), b.replace("’", "'")) for a, b in confusion_pairs()} | {(b, a) for a, b in confusion_pairs()}


def garbage(text, side="target"):
    """The poisoned-dump check (Stack Exchange has planted garbage text in some dumps): too many non-dictionary words (more than 25% on a target side,
    35% on a source side that may hold the typo), a word repeated 4 times in a row, a 3-gram repeated 3 times, or a 30-letter token."""
    from .wiked import vocab
    v = vocab()
    w = [x for x in SMALLWORD.findall(text) if len(x.strip("'")) > 1]
    if not w:
        return False
    low = [x.lower().removesuffix("'s") for x in w]
    off = sum(l not in v and not o[0].isupper() for o, l in zip(w, low)) / len(low)
    run = any(low[i] == low[i + 1] == low[i + 2] == low[i + 3] for i in range(len(low) - 3))
    tri = Counter(zip(low, low[1:], low[2:]))
    return off > (0.25 if side == "target" else 0.35) or run or (bool(tri) and max(tri.values()) >= 3) or max(map(len, w)) > 30


def leaks():
    """leaky(row) -> bool: the row's post is excluded entirely (every revision, pair and untouched sentence): its post hash is in
    eval_sets/fresh_posts.sha (nitpicky_eval.sealed, read NOW), or one of its edited sentences was in eval_sets/fresh_keys.sha (marked while mining the
    2026 dump, `leak/<site>.json`), or it was edited after the training window (none by now: the window ends with the dump)."""
    from nitpicky_eval.sealed import fresh_posts, post_hash
    posts, marked = fresh_posts(), {}
    for f in sorted((ROOT / "leak").glob("*.json")) if (ROOT / "leak").exists() else []:
        d = json.loads(f.read_text())
        marked[f.stem] = set(d["late"]) | set(d["fresh"])

    def leaky(r):
        post = r["doc"].rsplit("-", 1)[1]
        return post_hash(r["site"], post) in posts or post in marked.get(r["site"], ())
    leaky.sites, leaky.n_posts = set(marked), len(posts)
    return leaky


def blockers():
    """(guard, blocked keys, reserved-site hashes, taken keys of SE2 + web3h, sealed-set hashes or None): everything a new row must not match."""
    from .mc2 import blocker
    guard, blocked, test_site = blocker()
    taken = set()
    for f in ("data/job-gector/web3h.train.src", "data/job-gector/web3h.train.tgt", "data/se2/se-rows.src", "data/se2/se-rows.tgt"):
        taken |= {key(t) for t in Path(f).read_text(encoding="utf-8").splitlines()}
    kf = Path("eval_sets/fresh_keys.sha")
    return guard, blocked, test_site, taken, set(kf.read_text().split()) if kf.exists() else None


def blocked_by(text, bl):
    """Why a sentence may not be a training row ('' = it may)."""
    from .se2 import h
    guard, blocked, test_site, taken, fresh = bl
    k = key(text)
    return ("SE2/web3h" if k in taken else "evaluated set" if k in blocked or guard.clash(text) else "reserved site" if h(k) in test_site
            else "sealed fresh set" if fresh is not None and hashlib_h(k) in fresh else "")


def sample_unchanged(pairs, keeps_by_rev, want, rng, used, bl, pair_keys):
    """`want` untouched sentences of the revisions that produced `pairs`, at most PER_DOC a post, each blocked/dedup-checked."""
    pool = [r for rev in {(p["doc"], p["rev"]) for p in pairs} for r in keeps_by_rev.get(rev, [])]
    rng.shuffle(pool)
    per, out, why = Counter(), [], Counter()
    for r in pool:
        k = key(r["text"])
        if len(out) >= want:
            break
        if per[r["doc"]] >= PER_DOC or k in used or k in pair_keys:
            continue
        if b := blocked_by(r["text"], bl):
            why[b] += 1
            continue
        used.add(k)
        per[r["doc"]] += 1
        out.append(r)
    return out, dict(why), len(pool)


SWAPPY = {"R:DET", "R:PREP", "R:PRON", "R:CONJ", "R:PART"}
LM_MARGIN = 1.0


def needs_lm(row, conf):
    """A function-word replacement (a -> the, in -> on) that is not a confusion-set swap may be two valid sentences: it must pass the LM check."""
    return any(e[0] in SWAPPY and not (len(words(e[1])) == 1 and len(words(e[2])) == 1 and (words(e[1])[0], words(e[2])[0]) in conf) for e in row["eds"])


def judged():
    """[(cand, typed)] of the content pool before the LM check: not strict, not a rollback, typed ok."""
    conf = conf_pairs()
    out = []
    tm = typed_map()
    for c in to_type():
        t = tm[c["input"] + "|" + c["target"]]
        if not c["strict"] and c["ptype"] != "8" and judge(t, conf)[0]:
            out.append((c, t, needs_lm(t, conf)))
    return out


def lm(budget="3000"):
    """SmolLM2-135M-Instruct log-probability margin (after - before) of the function-word replacements (MC9's scorer); resumable -> data/se3/lm.jsonl."""
    from nitpicky_eval import mc1
    mc1.CACHE = ROOT / "cache"
    mc1.CACHE.mkdir(exist_ok=True)
    rows = [c for c, t, need in judged() if need]
    done = {json.loads(l)["k"] for l in (ROOT / "lm.jsonl").read_text(encoding="utf-8").splitlines()} if (ROOT / "lm.jsonl").exists() else set()
    rows = [r for r in rows if r["input"] + "|" + r["target"] not in done]
    t0 = time.time()
    print(f"{len(rows)} to score", flush=True)
    with open(ROOT / "lm.jsonl", "a", encoding="utf-8") as out:
        for i in range(0, len(rows), 1000):
            if time.time() - t0 > float(budget):
                print("more to do")
                return
            b = rows[i:i + 1000]
            lp = mc1.lm_logp([r["input"] for r in b] + [r["target"] for r in b], batch=32)
            out.writelines(json.dumps({"k": r["input"] + "|" + r["target"], "margin": round(lp[len(b) + j] - lp[j], 2)}) + "\n" for j, r in enumerate(b))
            out.flush()
            print(f"lm {i + len(b)}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    print("done")


def build(*_):
    """Judge the typed candidates, form the strict and content pools and their unchanged rows -> data/se3/rows-{strict,content}.jsonl + report."""
    import random
    strict = [r for r in (json.loads(l) for l in (ROOT / "cands.jsonl").read_text(encoding="utf-8").splitlines()) if r["strict"]]  # SE2's filter only: all of them
    margins = {}
    if (ROOT / "lm.jsonl").exists():
        margins = {r["k"]: r["margin"] for r in (json.loads(l) for l in (ROOT / "lm.jsonl").read_text(encoding="utf-8").splitlines())}
    bl = blockers()
    why, types_c, types_s = Counter(), Counter(), Counter()
    content = []
    tm = typed_map()
    conf = conf_pairs()
    for c in to_type():
        t = tm[c["input"] + "|" + c["target"]]
        ok, reason = judge(t, conf)
        c = c | {"types": [e[0] for e in t["eds"]]}
        if c["strict"]:
            types_s.update(c["types"])  # a 10,000-pair sample: for the report only
        elif c["ptype"] == "8":
            why["rollback"] += 1
        elif not ok:
            why[reason if not reason.startswith("type") else "type not allowed"] += 1
        elif needs_lm(t, conf):
            m = margins.get(c["input"] + "|" + c["target"])
            assert m is not None, "run lm to the end first"
            if m < LM_MARGIN:
                why["function-word swap not LM-worse by 1 nat"] += 1
            else:
                content.append(c)
                types_c.update(c["types"])
        else:
            content.append(c)
            types_c.update(c["types"])
    keeps_by_rev, leaky, ugone = defaultdict(list), leaks(), Counter()
    for dd in ("unchanged", "unchanged2026"):
        for p in sorted((ROOT / dd).glob("*.jsonl")):
            for l in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                if leaky(r):
                    ugone["leak"] += 1
                elif garbage(r["text"]):
                    ugone["garbage"] += 1
                else:
                    keeps_by_rev[(r["doc"], r["rev"])].append(r)
    fresh = bl[4] or set()
    rng, used = random.Random(13), set()
    pair_keys = {key(t) for r in strict + content for t in (r["input"], r["target"])}
    rep = {"unchanged_candidates_matching_sealed_fresh_set": sum(hashlib_h(key(r["text"])) in fresh for v in keeps_by_rev.values() for r in v),
           "unchanged_candidates_total": sum(len(v) for v in keeps_by_rev.values()), "unchanged_dropped_before_sampling": dict(ugone), "rejected_content": dict(why), "strict_pairs": len(strict), "content_pairs": len(content),
           "types_content": dict(types_c.most_common()), "types_strict_sample_10000": dict(types_s.most_common())}
    for name, pairs in (("strict", strict), ("content", content)):
        want = round(len(pairs) * WEB3H_UNCHANGED / (1 - WEB3H_UNCHANGED))
        keeps, bwhy, avail = sample_unchanged(pairs, keeps_by_rev, want, rng, used, bl, pair_keys)
        rep[name] = {"pairs": len(pairs), "unchanged_wanted": want, "unchanged_pool": avail, "unchanged_taken": len(keeps), "unchanged_blocked": bwhy,
                     "unchanged_share": round(len(keeps) / max(len(keeps) + len(pairs), 1), 4),
                     "sites": dict(Counter(r["site"] for r in pairs).most_common())}
        rows = [{"input": r["input"], "target": r["target"], "site": r["site"], "doc": r["doc"]} for r in pairs] + \
               [{"input": r["text"], "target": r["text"], "site": r["site"], "doc": r["doc"]} for r in keeps]
        (ROOT / f"rows-{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (ROOT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("strict", "content")}, indent=1))
    print(json.dumps({k: {a: b for a, b in rep[k].items() if a != "sites"} for k in ("strict", "content")}, indent=1))


def ws_rows(bl):
    """Arm W's rows, the rules: from data/writestreak/pairs.jsonl keep edit pairs with
    n_edits <= 2 and no R:OTHER type; no-change = the file's multi-corrector no-change rows + nochange_single.jsonl sentences that the SE2 tagger
    (Tagger defaults: keep_confidence 0, min_error_prob 0.6) leaves untouched, up to the 47.6% share; train posts only (hashed post id mod 10 != 0)."""
    import random
    d = Path("data/writestreak")
    if not (d / "pairs.jsonl").exists():
        return None
    load = lambda f: [json.loads(l) for l in (d / f).read_text(encoding="utf-8").splitlines()]
    src = load("pairs.jsonl")
    train = lambda r: int(r["post"], 16) % 10 != 0
    st = Counter()
    pairs = []
    for r in src:
        if r["kind"] != "edit":
            continue
        why = ("n_edits>2" if r["n_edits"] > 2 else "R:OTHER" if "R:OTHER" in r["types"]
               else "dev post" if not train(r) else blocked_by(r["src"], bl) or blocked_by(r["tgt"], bl))
        st[why or "kept"] += 1
        if not why:
            pairs.append(r)
    own = [r for r in src if r["kind"] == "nochange" and train(r) and not blocked_by(r["src"], bl)]
    want = round(len(pairs) * WEB3H_UNCHANGED / (1 - WEB3H_UNCHANGED))
    pk = {key(t) for r in pairs for t in (r["src"], r["tgt"])} | {key(r["src"]) for r in own}
    single = [r for r in load("nochange_single.jsonl") if train(r) and key(r["src"]) not in pk and 4 <= len(r["src"].split()) <= 50]
    random.Random(15).shuffle(single)
    kept, seen, tried = [], set(), 0
    if len(pairs) >= 2000:
        t = __import__("nitpicky_eval.mc", fromlist=["tagger"]).tagger()
        t.torch.set_num_threads(4)  # moderate: LG1's scoring shares the test machine
        while len(own) + len(kept) < want and tried < len(single):
            batch = [r for r in single[tried:tried + 256] if key(r["src"]) not in seen and not blocked_by(r["src"], bl)]
            tried += 256
            for r, fixes in zip(batch, t.correct([r["src"] for r in batch], batch_size=32)):
                if not fixes and key(r["src"]) not in seen:
                    seen.add(key(r["src"]))
                    kept.append(r)
        kept = kept[:max(want - len(own), 0)]
    return pairs, own + kept, {"file_rows": len(src), "filter": dict(st), "pairs": len(pairs), "own_multicorrector_nochange": len(own), "single_tried": tried,
                               "single_left_unchanged_by_SE2_tagger": len(kept), "nochange_wanted": want, "nochange": len(own) + len(kept),
                               "unchanged_share": round((len(own) + len(kept)) / max(len(pairs) + len(own) + len(kept), 1), 4)}


def tag(*_):
    """Tag rows-strict, rows-content and the WriteStreakEN rows with Grammarly's converter (the converter only, as SE2) -> data/se3/tag/*.tagged.
    WriteStreakEN: see ws_rows."""
    import random
    from nitpicky_eval.grammar import annotator

    from . import gector_stage
    (ROOT / "tag").mkdir(exist_ok=True)
    gector_stage.OUT = ROOT / "tag"
    nlp = annotator().nlp
    bl = blockers()
    rep = {}
    for name in ("strict", "content"):
        rows = [json.loads(l) for l in (ROOT / f"rows-{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        gector_stage.tag(rows, name, nlp)
        rep[name] = len(rows)
    # fresh_keys.sha also holds the WriteStreakEN and ErAConD sentences themselves (FT1 hashed the later training sources so that no test item
    # overlaps them), so for arm W the file proves the opposite of a leak: WS rows are checked against every other set, not against it.
    got = ws_rows((bl[0], set(bl[1]), bl[2], bl[3], None))
    if got is not None and len(got[0]) >= 2000:
        pairs, keeps, info = got
        rows = [{"input": r["src"], "target": r["tgt"]} for r in pairs] + [{"input": r["src"], "target": r["src"]} for r in keeps]
        (ROOT / "rows-writestreak.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        gector_stage.tag(rows, "writestreak", nlp)
        rep["writestreak"] = info | {"rows": len(rows)}
    else:
        rep["writestreak"] = "absent or < 2,000 pairs survive: arm W and SW do not run"
    (ROOT / "tag" / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


def arms(*_):
    """Arm files: SE2's s2.mixed.tagged with the extra rows put at seeded random places; jobs file. -> data/job-gector/se3-*.mixed.tagged"""
    import random
    base = Path("data/job-gector/s2.mixed.tagged").read_text(encoding="utf-8").splitlines()
    assert len(base) == 532_423, len(base)
    from nitpicky_eval.sealed import fresh_hashes
    leaky = leaks()  # the post-level rule, read NOW as well
    fresh = fresh_hashes()  # read NOW, from the file as it is at write time (FT1b grows it): rows matching it never reach a training file
    part, removed = {}, {}
    for n in ("strict", "content", "writestreak"):
        if not (ROOT / "tag" / f"{n}.tagged").exists():
            continue
        tagged = (ROOT / "tag" / f"{n}.tagged").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(l) for l in (ROOT / f"rows-{n}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == len(tagged), (n, len(rows), len(tagged))
        hit = [n != "writestreak" and (hashlib_h(key(r["input"])) in fresh or hashlib_h(key(r["target"])) in fresh or ("doc" in r and leaky(r))) for r in rows]
        part[n], removed[n] = [t for t, h_ in zip(tagged, hit) if not h_], sum(hit)
    print("sealed fresh set:", len(fresh), "hashes; rows removed at write time:", removed)
    mixes = {"s": ["strict"], "c": ["strict", "content"], "w": ["writestreak"], "sw": ["strict", "content", "writestreak"]}
    jobs = []
    for arm, names in mixes.items():
        if any(n not in part for n in names):
            print("arm", arm, "skipped:", [n for n in names if n not in part], "missing")
            continue
        extra = [l for n in names for l in part[n]]
        rng = random.Random(24)
        at = set(rng.sample(range(len(base) + len(extra)), len(extra)))
        ex, bs = iter(rng.sample(extra, len(extra))), iter(base)
        out = [next(ex) if i in at else next(bs) for i in range(len(base) + len(extra))]
        f = f"se3-{arm}.mixed.tagged"
        Path("data/job-gector", f).write_text("\n".join(out) + "\n", encoding="utf-8")
        jobs.append({"name": f"se3-{arm}", "base": "gotutiyan/gector-deberta-base-5k", "train": f, "seed": 10, "epochs": 2})
        print(f"arm {arm}: {len(out)} rows ({len(extra)} extra, {sum(all(t.endswith('SEPL|||SEPR$KEEP') for t in l.split()) for l in extra)} all-KEEP)")
    Path("data/job-se3").mkdir(exist_ok=True)
    Path("data/job-se3/jobs.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")


def old():
    """Mine the 19 + 48 sites already on disk (never the reserved ones: they are in data/stackexchange-test)."""
    paths = sorted(Path("data/stackexchange").glob("*.PostHistory.xml")) + sorted(Path("data/stackexchange-more").glob("*/*.PostHistory.xml"))
    for p in paths:
        site = p.name.split(".")[0]
        assert site not in RESERVED, site
        if not (ROOT / "done" / f"{site}.json").exists():
            t0 = time.time()
            info = {"decision": "mined local", "xml_mb": round(p.stat().st_size / 1e6, 1), **mine(site, p), "seconds": round(time.time() - t0)}
            finish(site, info)


def selftest():
    assert site_of("askubuntu.com.7z") == "askubuntu" and site_of("3dprinting.stackexchange.com.7z") == "3dprinting" and site_of("mathoverflow.net.7z") == "mathoverflow"
    assert code_chars("text\n```\ncode\n```\nmore `x` y\n    indented") > 20 and code_chars("plain words only") == 0
    assert PLAIN_MARKUP.search("a $x$ b") and not PLAIN_MARKUP.search("A normal sentence, with punctuation.")
    conf = {("their", "there"), ("there", "their")}
    assert edit_allowed("R:SPELL", "teh", "the", conf) and edit_allowed("R:ORTH", "i", "I", conf) and not edit_allowed("R:ORTH", "a b", "ab", conf)
    assert edit_allowed("R:OTHER", "their", "there", conf) and not edit_allowed("R:OTHER", "big", "huge", conf)
    assert edit_allowed("M:DET", "", "the", conf) and not edit_allowed("M:NOUN", "", "dog", conf) and not edit_allowed("M:PREP", "", "banana", conf)
    assert edit_allowed("R:VERB:SVA", "go", "goes", conf) and edit_allowed("M:VERB:TENSE", "", "have", conf) and not edit_allowed("U:VERB", "run", "", conf)
    ok = {"eds": [["R:SPELL", "teh", "the", 1, 2, 1, 2]], "ntok": 10}
    assert judge(ok, conf)[0] and not judge({**ok, "ntok": 4}, conf)[0] and not judge({**ok, "eds": ok["eds"] * 4}, conf)[0]
    assert not pair_ok("It costs 5 dollars today.", "It costs 6 dollars today.") and pair_ok("A b c.", "A b d.")
    xml = ROOT / "selftest.xml"
    rows = ['<?xml version="1.0"?>', "<posthistory>"]
    a = "This is a plain sentence about nothing in particular at all. Here is another sentence that stays exactly the same as before today."
    for i, (t, u, txt) in enumerate([("2", "1", a.replace("plain", "plian")), ("5", "2", a.replace("at all", "at all"))]):
        rows.append(f'  <row Id="{i + 1}" PostHistoryTypeId="{t}" PostId="7" CreationDate="2020-01-0{i + 1}T00:00:00.000" UserId="{u}" Comment="fixed typo" Text="{txt}" ContentLicense="CC BY-SA 4.0" />')
    rows.append("</posthistory>")
    xml.write_text("\n".join(rows), encoding="utf-8")
    info = mine("selftest", xml, held=set())
    p = [json.loads(l) for l in (ROOT / "pairs" / "selftest.jsonl").read_text().splitlines()]
    assert info["pairs"] == 1 and p[0]["input"].count("plian") == 1 and p[0]["target"].count("plain") == 1, (info, p)
    for f in (xml, ROOT / "pairs" / "selftest.jsonl", ROOT / "unchanged" / "selftest.jsonl"):
        f.unlink()
    print("selftest OK")


if __name__ == "__main__":
    {"work26": work26, "worker26": worker26, "sites": sites, "pool": pool, "build": build, "lm": lm, "tag": tag, "arms": arms, "typed": typed, "work": work, "worker": worker, "mine-local": mine_local, "old": old, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
