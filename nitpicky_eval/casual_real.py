"""Real casual messages (Reddit, Twitter, Discord) a checker should mostly leave alone,
at real-life error density. They DO hold real slips, so nothing here is gold: we measure the share of messages a tier changes, edits
per 100 words and their kinds, per source, and list a fixed sample of changed messages (100 per source) for a person to judge as
true fixes or false alarms later. Never a correction source, never trained on.

Sources (DATA_LICENSES.md "Casual text"), all in data/casual/ (downloads: read as data only, run with -I):
  reddit   HuggingFaceGECLM/REDDIT_comments, gaming + Showerthoughts shards; every 16th author by hash (all their comments read for
           the bot check); AutoModerator, [deleted], *bot authors and [removed] bodies out; split by author AND thread (link_id)
  twitter  enryu43/twitter100m_tweets, two shards, every user; organisation/bot-like and non-English accounts out (bot_user)
  discord  ManBib/Discord-Unveiled-Extracted, three English server CSVs; every 2nd user by hash; *bot names out; split by user
Filters (usable): one line, no mojibake (U+FFFD), no quote/link/mention markup, 3-60 words with letters (links, @handles,
#tags and emoji don't count), mostly ASCII letters, at least one English small word, fewer foreign ones (FOREIGN) and at most
one, and over half its words in SCOWL, the small words or SLANG. Then: users that look like bots (bot_user),
exact and near duplicates, anything in the fiction/casual style sets, everyday dev/test (heldout.json keys) or the kinds set (key
hashes; its test file's contents are never printed). Half by a hash of the user (Reddit: user and thread must agree, else out), at
most 2 messages a user and 3 a thread, PER_HALF per source and half. User names are kept only as hashes.

uv run --no-sync python -m nitpicky_eval.test_casual_real                         (self-check, no data)
uv run --no-sync python -I -c "import sys,runpy; sys.path.insert(0,'.'); runpy.run_module('nitpicky_eval.casual_real',run_name='__main__')" build
                                                   -> data/casual_real/{dev,test}.jsonl (prints drop counts and the test SHA-256)
uv run --no-sync python -m nitpicky_eval.casual_real standard dev k/n   (Standard via the built CLI, slice k of n, into
                                                   runs/casual-real-cli.dev.json)
uv run --no-sync python -m nitpicky_eval.casual_real report dev runs/casual-real-cli.dev.json standard
                                                   -> runs/casual-real.standard.dev.json + .judge.tsv (any tier's {id: output} file)
"""
import csv
import glob
import hashlib
import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from .everyday import half_of, key, norm, sha256

OUT = Path("data/casual_real")
CASUAL = Path("data/casual")
PER_HALF = 1000  # messages per source per half
RATE = {"reddit": 16, "twitter": 1, "discord": 2}  # every Nth user by hash
PER_USER, PER_THREAD, RESERVOIR = 2, 3, 20
KINDS = ("spelling", "capitalization", "punctuation", "insert", "other")
STYLE_SETS = ("eval_sets/voice_nochange.raw.txt", "data/style_sources/casual_nochange.raw.txt", "data/splice/fresh-fiction.txt",
              "data/splice/fresh-casual.txt")
TEST_SHA = "e4fe33ee6e8d0ff5b8c1ddcb67818b9ef6921e1d160b637e57eee51211649956"  # build reproduces it; checked before the test half is read

URL = re.compile(r"https?://\S+|www\.\S+")
MARKUP = re.compile(r"^\s*(>|&gt;)|\]\(|<[@#:]|<a:|```")
STOP = frozenset("""the a an i you he she it we they me my your our is am are was were be been do does did have has had not no
to of in on at for with and or but so if that this what just like can will im dont its""".split())
# casual English a dictionary lacks; they count as English words in the dictionary-share check
SLANG = frozenset("""lol lmao lmfao ngl smh tbh idk imo omg btw pls plz thx ty np af bc cuz pfp irl wtf ok yeah yea nah haha hahaha
xd dont thats doesnt didnt cant wont isnt ive youre theyre whats lets wasnt arent""".split())
# function words of the other languages the Twitter shards hold most (es, pt, fr, de, nl, it), minus casual English (im, ya, op...)
FOREIGN = frozenset("""el la los las del que por una muy pero como porque esta este eso esto todo donde quien desde tambien tu
mi nos les entre cuando ser estar tiene hace bien gracias nao uma voce isso ela ele seu sua meu minha tem foi est les des une
pas qui dans pour sur avec ce il elle nous vous je suis sont mais ou cest tres aussi und der das ist nicht ich du sie wir ihr
ein eine einen mit auf fur von zu dem auch sich wie aber noch nach bei aus wenn nur oder kann schon mehr sind het een niet dat
ik je zijn voor maar ook aan nog wat wel geen naar di che non sono gli della questo anche de en se al y""".split())


def words(t):
    """Tokens with a letter, minus links, @handles and #tags."""
    return [w for w in URL.sub(" ", t).split() if any(c.isalpha() for c in w) and w[0] not in "@#"]


def ascii_letters(t):
    letters = [c for c in t if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) >= 0.95 * len(letters)


def usable(t):
    """None if the message is kept, else the reason it is dropped."""
    if "\n" in t.strip():
        return "multiline"
    if "�" in t:
        return "mojibake"
    if MARKUP.search(t):
        return "markup"
    ws = words(t)
    if not 3 <= len(ws) <= 60:
        return "length"
    low = [re.sub(r"[^a-z]", "", w.lower()) for w in ws]
    english, foreign = sum(w in STOP for w in low), sum(w in FOREIGN for w in low)
    from nitpicky_model.spell import known
    dictionary = sum(w in STOP or w in SLANG or known(w) for w in low if w)
    if not ascii_letters(t) or not english or foreign >= 2 or foreign >= english or dictionary <= 0.5 * len(low):
        return "english"  # ponytail: word lists + dictionary share, not a language model; langid if an English-ID package lands
    return None


def template(t):
    """The first six words, links/handles/numbers masked: many messages on one template is a bot or a feed."""
    t = re.sub(r"\d+", "0", re.sub(r"@\w+", "@", URL.sub("<url>", t.lower())))
    return " ".join(t.split()[:6])


def bot_user(s):
    """A user's stats {n, linky, english, templates} -> looks like a bot, a feed or a non-English account: most messages are link or
    tag dumps (linky), most aren't in ASCII letters, or one template covers more than max(5, 5%) of them (relative, so a person with
    thousands of tweets who often writes '@x thank you so much' stays)."""
    return (s["linky"] > 0.5 * s["n"] or s["english"] < 0.5 * s["n"]
            or max(s["templates"].values(), default=0) > max(5, 0.05 * s["n"]))


def half_for(user, thread):
    """dev or test by the user's hash; with a thread, None unless the thread hashes to the same half (so neither is in both)."""
    h = half_of(user)
    return h if thread is None or half_of(thread) == h else None


def edit_kinds(src, out):
    """Counter of edit kinds from a word diff, one edit per changed word where a replaced run keeps its length."""
    a, b = src.split(), out.split()
    edits = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            edits += [([x], [y]) for x, y in zip(a[i1:i2], b[j1:j2])]
        elif op != "equal":
            edits.append((a[i1:i2], b[j1:j2]))
    letters = lambda s: re.sub(r"[^\w\s]", "", s).lower()
    got = Counter()
    for old, new in edits:
        o, n = " ".join(old), " ".join(new)
        got["insert" if not old else "other" if not new else "capitalization" if o.lower() == n.lower() else
            "punctuation" if letters(o) == letters(n) else "spelling" if len(old) == 1 and len(new) <= 2 else "other"] += 1
    return got


def score(outputs, rows):
    """outputs {id: text} -> per source and "all": n, changed (% of messages), words, edits, edits_per_100, kinds (counts)."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
        groups["all"].append(r)
    got = {}
    for g, rs in groups.items():
        kinds, changed, n_words = Counter(), 0, 0
        for r in rs:
            out = outputs[r["id"]]
            n_words += len(r["text"].split())
            if norm(out) != norm(r["text"]):
                changed += 1
                kinds += edit_kinds(r["text"], out)
        edits = sum(kinds.values())
        got[g] = {"n": len(rs), "changed": 100 * changed / len(rs), "words": n_words, "edits": edits,
                  "edits_per_100": 100 * edits / n_words, "kinds": {k: kinds[k] for k in KINDS}}
    return got


# --- build -------------------------------------------------------------------------------------------------------------------------

def picked(source, user):
    return int(hashlib.sha256(f"{source}:{user}".encode()).hexdigest(), 16) % RATE[source] == 0


def reddit():
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(str(CASUAL / "reddit-comments/data/*.parquet"))):
        for batch in pq.ParquetFile(p).iter_batches(columns=["author", "body", "link_id", "id", "created_utc"], batch_size=65536):
            for u, body, link, cid, t in zip(*(batch.column(i).to_pylist() for i in range(5))):
                bot = u in ("AutoModerator", "[deleted]", None) or re.search(r"bot$", u, re.I) or body in ("[removed]", "[deleted]")
                yield u, link, html.unescape(body or ""), cid, t, bool(bot)


def twitter():
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(str(CASUAL / "twitter100m/data/*.parquet"))):
        for batch in pq.ParquetFile(p).iter_batches(columns=["user", "tweet", "id", "date"], batch_size=65536):
            for u, t, tid, d in zip(*(batch.column(i).to_pylist() for i in range(4))):
                yield u, None, t or "", str(tid), d, False


def discord():
    csv.field_size_limit(10 ** 8)
    for p in sorted(glob.glob(str(CASUAL / "discord-unveiled/*.csv"))):
        with open(p, encoding="utf-8", newline="") as f:
            for n, r in enumerate(csv.DictReader(f)):
                yield r["user_id"], None, r["content"] or "", f"{Path(p).stem}:{n}", r["timestamp"], bool(
                    re.search(r"bot\b", r["username"] or "", re.I))


def candidates(source, stream, drops):
    """Usable messages of the picked users (a seeded reservoir of RESERVOIR a user), bot-like users removed."""
    rng = random.Random(f"cr1-{source}")
    stats = defaultdict(lambda: {"n": 0, "linky": 0, "english": 0, "templates": Counter()})
    keep = defaultdict(list)
    for u, thread, text, mid, t, bot in stream:
        if u is None or not picked(source, u):
            continue
        s = stats[u]
        s["n"] += 1
        tags = len(re.findall(r"(?:^|\s)#\w", text))
        s["linky"] += bool(URL.search(text) or tags) and len(words(text)) < 3 or tags >= 2  # a link/tag dump, not a photo link or a short 'lol'
        s["english"] += ascii_letters(text)
        if len(text.split()) >= 4:
            s["templates"][template(text)] += 1
        why = "bot author or removed" if bot else usable(text)
        drops[source][why or "kept"] += 1
        if why:
            continue
        r = {"source": source, "text": text.strip(), "user": u, "thread": thread, "mid": mid, "time": t}
        box = keep[u]
        if len(box) < RESERVOIR:
            box.append(r)
        elif (j := rng.randrange(s["n"])) < RESERVOIR:
            box[j] = r
    bots = {u for u, s in stats.items() if bot_user(s)}
    drops[source]["bot-like user (messages)"] = sum(len(keep[u]) for u in bots)
    drops[source]["bot-like users"] = len(bots)
    drops[source]["users read"] = len(stats)
    return [r for u, box in keep.items() if u not in bots for r in box]


def sentence_keys(t):
    return {key(t)} | {key(s) for s in re.split(r"(?<=[.?!])\s+", t) if len(key(s)) >= 15}


def held_out():
    """Keys that must not be in the set: the style sets' lines, everyday dev/test (heldout.json), and the kinds set as key hashes."""
    style = {key(l) for p in STYLE_SETS if Path(p).exists() for l in Path(p).read_text(encoding="utf-8").splitlines()} - {""}
    everyday = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["keys"]) - {""}
    kinds = set()
    for half in ("dev", "test"):  # never printed: only key hashes leave this loop
        for line in Path(f"data/kinds/{half}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            kinds |= {hashlib.sha256(key(r[f]).encode()).hexdigest() for f in ("text", "fixed") if key(r.get(f, ""))}
    return style, everyday, kinds


def build():
    style, everyday, kinds = held_out()
    drops = defaultdict(Counter)
    halves = {"dev": [], "test": []}
    seen, near = set(), set()
    for source, stream in (("reddit", reddit()), ("twitter", twitter()), ("discord", discord())):
        pool = candidates(source, stream, drops)
        pool.sort(key=lambda r: r["mid"])
        random.Random(f"cr1-pool-{source}").shuffle(pool)
        taken, per_user, per_thread = Counter(), Counter(), Counter()
        for r in pool:
            k, ks = key(r["text"]), sentence_keys(r["text"])
            ws = [re.sub(r"[^a-z]", "", w.lower()) for w in words(r["text"])]
            nd = (re.sub(r"\d+", "", k), " ".join(ws[:6]) if len(ws) >= 6 else None)  # ponytail: prefix/digit near-dup key, MinHash if copypasta slips through
            user, thread = f"{source}:user:{r['user']}", r["thread"] and f"{source}:thread:{r['thread']}"
            half = half_for(user, thread)
            why = ("duplicate" if k in seen else "near-duplicate" if nd[0] in near or nd[1] in near else
                   "style set" if ks & style else "everyday" if ks & everyday else
                   "kinds set" if {hashlib.sha256(x.encode()).hexdigest() for x in ks} & kinds else
                   "user/thread in both halves" if half is None else None)
            seen.add(k)
            if why:
                drops[source][why] += 1
                continue
            near |= {x for x in nd if x}
            if taken[half] >= PER_HALF or per_user[user] >= PER_USER or thread and per_thread[thread] >= PER_THREAD:
                continue
            taken[half] += 1
            per_user[user] += 1
            per_thread[thread] += bool(thread)
            uid = lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]
            halves[half].append({"id": f"{source}-{uid(r['mid'])}", "source": source, "text": r["text"], "user": uid(user),
                                 **({"thread": uid(thread)} if thread else {}), "time": r["time"]})
        print(f"{source}: dev {taken['dev']}, test {taken['test']}; " + ", ".join(f"{k} {v}" for k, v in drops[source].items()), flush=True)
    for name, get in (("user", lambda r: r["user"]), ("thread", lambda r: r.get("thread")), ("text", lambda r: key(r["text"]))):
        both = ({get(r) for r in halves["dev"]} & {get(r) for r in halves["test"]}) - {None}
        assert not both, (name, len(both))
    OUT.mkdir(parents=True, exist_ok=True)
    for half, rows in halves.items():
        (OUT / f"{half}.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    (OUT / "drops.json").write_text(json.dumps(drops, indent=1), encoding="utf-8")
    print("no user, thread or text in both halves")
    print("dev SHA-256:", sha256(OUT / "dev.jsonl"))
    print("test SHA-256:", sha256(OUT / "test.jsonl"))


# --- tiers -------------------------------------------------------------------------------------------------------------------------

def rows_of(half):
    path = OUT / f"{half}.jsonl"
    if half == "test":
        assert sha256(path) == TEST_SHA, "the test half changed"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def standard(half, part):
    """Standard through the built engine CLI (as everyday.confirm), slice "k/n", merged into runs/casual-real-cli.<half>.json."""
    from nitpicky_model.rust_engine import CLI as BUILT
    from .everyday import extension_outputs
    rs, (k, n) = rows_of(half), map(int, part.split("/"))
    lo, hi = len(rs) * k // n, len(rs) * (k + 1) // n
    outs, _, provenance = extension_outputs([r["text"] for r in rs[lo:hi]], cli=BUILT)
    path = Path(f"runs/casual-real-cli.{half}.json")
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    got.update({r["id"]: o for r, o in zip(rs[lo:hi], outs)})
    path.write_text(json.dumps(got), encoding="utf-8")
    side = Path(f"runs/casual-real-cli.{half}.provenance.json")
    seen = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
    side.write_text(json.dumps({**seen, f"{lo}-{hi}": {k: provenance[k] for k in ("binary_sha256", "commit")}}), encoding="utf-8")
    print(f"{half} rows {lo}-{hi}: Standard done ({provenance['commit'][:7]}, {provenance['binary_sha256'][:8]}); {len(got)} of {len(rs)}")


def mlm_chosen(half, part, threads=8):
    """Standard + MLM (CHOSEN, EV8; everyday_mlm after the 99308b5 fix round) on Standard's saved outputs, slice "k/n", merged into
    runs/casual-real-mlm.<half>.json. The same path everyday_mlm.outputs takes for CHOSEN (free_spans -> propose -> apply_decisions),
    torch fp32 as CHOSEN was scored, on fewer threads (the test machine is shared)."""
    from . import everyday_mlm as m
    rs, (k, n) = rows_of(half), map(int, part.split("/"))
    std = json.loads(Path(f"runs/casual-real-cli.{half}.json").read_text(encoding="utf-8"))
    path = Path(f"runs/casual-real-mlm.{half}.json")
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    m.mlm()[2].set_num_threads(int(threads))
    lo, hi = len(rs) * k // n, len(rs) * (k + 1) // n
    for r in rs[lo:hi]:
        if r["id"] not in got:
            src, out = r["text"], std[r["id"]]
            words, gaps = m.free_spans(src, out)
            got[r["id"]] = m.apply_decisions(out, m.propose(out, words, gaps, has_caps=any(c.isupper() for c in out)), m.CHOSEN)
    path.write_text(json.dumps(got), encoding="utf-8")
    print(f"{half} rows {lo}-{hi}: Standard + MLM done; {len(got)} of {len(rs)}", flush=True)


def report(half, outputs_path, tier, sample=100):
    """Score a tier's {id: output} file; write the changed messages and, per source, the first `sample` of them (fixed order: by a
    hash of the id) to a TSV with an empty verdict column for a person to judge (true fix / false alarm). Not gold."""
    rows, outs = rows_of(half), json.loads(Path(outputs_path).read_text(encoding="utf-8"))
    assert len(outs) == len(rows) and all(r["id"] in outs for r in rows), f"{len(outs)} outputs for {len(rows)} rows"
    got = score(outs, rows)
    for g, v in got.items():
        print(f"{tier} {half} {g:<8} n {v['n']:>5}  changed {v['changed']:5.1f}%  edits/100 words {v['edits_per_100']:.2f}  " +
              "  ".join(f"{k} {v['kinds'][k]}" for k in KINDS))
    changed = sorted((r for r in rows if norm(outs[r["id"]]) != norm(r["text"])), key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    base = Path(f"runs/casual-real.{tier}.{half}")
    Path(f"{base}.json").write_text(json.dumps({"tier": tier, "half": half, "outputs_file": str(outputs_path),
        "half_sha256": sha256(OUT / f"{half}.jsonl"), "score": got,
        "changed": [{**r, "output": outs[r["id"]], "kinds": dict(edit_kinds(r["text"], outs[r["id"]]))} for r in changed]}, indent=1),
        encoding="utf-8")
    flat = lambda s: s.replace("\t", " ")
    lines, per = ["id\tsource\tkinds\ttext\toutput\tverdict (fix / false alarm / unsure)"], Counter()
    for r in changed:
        if per[r["source"]] < sample:
            per[r["source"]] += 1
            kinds = ",".join(f"{k}:{v}" for k, v in edit_kinds(r["text"], outs[r["id"]]).items())
            lines.append(f"{r['id']}\t{r['source']}\t{kinds}\t{flat(r['text'])}\t{flat(outs[r['id']])}\t")
    Path(f"{base}.judge.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {base}.json and {base}.judge.tsv ({dict(per)} to judge)")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"build": build, "standard": standard, "mlm": mlm_chosen, "report": report}[cmd](*args)
