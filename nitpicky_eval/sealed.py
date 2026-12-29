"""The only way to read data/fresh/test.jsonl.

The sealed file is read once, at release, in one session that scores every system on a list written down beforehand. open_sealed
  (a) checks the file's SHA-256 against SHA below (a changed file is refused),
  (b) refuses if the ledger data/fresh/READS.jsonl already holds a scoring read, or cannot be read,
  (c) appends a ledger entry (time, git commit, whether the tree was dirty, the sorted system list) BEFORE it returns any text.
Nothing else opens the file: no worker, no build, no tuning step. A 100-item readable sample of the same sources is data/fresh/probe.jsonl.
Anything scored on the sealed set is spent; the next round needs a new set.

Also here: key_hashes, the normalized sentence-key hashes of the set (eval_sets/fresh_keys.sha) that every later training and dev
build excludes (nitpicky_data.open_set.test_sentences reads them).

uv run --no-sync python -m nitpicky_eval.test_sealed        (self-check on a temp file)
"""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

SEALED = Path("data/fresh/test.jsonl")
READS = Path("data/fresh/READS.jsonl")
KEYS = Path("eval_sets/fresh_keys.sha")
POSTS = Path("eval_sets/fresh_posts.sha")
SHA = "e1f3aea87e109b4b910fa664472cb103f1b09fc1cad48fe87ea5be1b9d3c7f8d"  # SHA-256 of data/fresh/test.jsonl, set by the build (FT1 records the same digest)
SENTENCE_BREAK = re.compile(r'(?<=[.?!"])\s+(?=["A-Z])')


class SealedError(RuntimeError):
    pass


def git_state():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def open_sealed(systems, path=SEALED, ledger=READS, sha=None, commit=None):
    """The sealed rows (a list of dicts), after the checks and the ledger entry above. systems: names of everything that will be scored."""
    sha = SHA if sha is None else sha
    names = sorted({s for s in systems if isinstance(s, str) and s.strip()})
    if not names or len(names) != len(set(systems)):
        raise SealedError("name every system that will be scored (non-empty, no duplicates) before opening the sealed set")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SealedError("the sealed file does not match its recorded SHA-256; it was changed or is not the built file")
    if Path(ledger).exists():
        for line in Path(ledger).read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                raise SealedError("the read ledger has an unreadable line; refusing to open the sealed set") from None
            if entry.get("purpose") == "scoring":
                raise SealedError(f"the sealed set was already read for scoring at {entry.get('time')} (commit {entry.get('commit')}); it is spent")
    if commit is None:
        commit, dirty = git_state()
    else:
        dirty = False
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": commit, "dirty": dirty, "purpose": "scoring",
             "sha256": sha, "systems": names}
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def key_hashes(rows):
    """16-hex-digit SHA-256 prefixes of the normalized key (lower case, letters and digits only) of each row's text and fixed text, and
    of each of their sentences of 15+ characters."""
    out = set()
    norm = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())
    h = lambda k: hashlib.sha256(k.encode("utf-8")).hexdigest()[:16]
    for r in rows:
        for field in ("text", "fixed"):
            t = r.get(field) or ""
            if norm(t):
                out.add(h(norm(t)))
            out.update(h(k) for k in map(norm, SENTENCE_BREAK.split(t)) if len(k) >= 15 and k != norm(t))
    return out


def fresh_hashes():
    """The committed key hashes (empty set if the file is missing)."""
    return set(KEYS.read_text(encoding="ascii").split()) if KEYS.exists() else set()


def post_hash(site, post_id):
    """16 hex digits of SHA-256 of "<site>:<post id>" (site as in <site>.stackexchange.com, post id as in PostHistory.xml's PostId)."""
    return hashlib.sha256(f"{site}:{post_id}".encode("utf-8")).hexdigest()[:16]


def fresh_posts():
    """The set of post_hash values of every Stack Exchange post any sealed, probe or owner-page item came from (eval_sets/fresh_posts.sha).
    Training builds drop such a post entirely (all its revisions): `post_hash(site, post_id) in fresh_posts()`."""
    return set(POSTS.read_text(encoding="ascii").split()) if POSTS.exists() else set()
