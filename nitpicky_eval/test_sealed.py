"""Self-check for nitpicky_eval.sealed (the one opener of data/fresh/test.jsonl). Uses a temp file, never the real sealed file.

uv run --no-sync python -m nitpicky_eval.test_sealed
"""
import hashlib
import json
import tempfile
from pathlib import Path

from . import sealed


def fixture(tmp):
    path, ledger = tmp / "test.jsonl", tmp / "READS.jsonl"
    path.write_bytes(b'{"id": "a", "text": "Hello there."}\n{"id": "b", "text": "Hi again."}\n')
    return path, ledger, hashlib.sha256(path.read_bytes()).hexdigest()


def refuses(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except sealed.SealedError:
        return True
    return False


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        path, ledger, sha = fixture(tmp)
        kw = {"path": path, "ledger": ledger, "sha": sha, "commit": "abc1234"}
        # a wrong digest: refused, and nothing is written to the ledger
        assert refuses(sealed.open_sealed, ["sys-a"], path=path, ledger=ledger, sha="0" * 64, commit="abc1234")
        assert not ledger.exists()
        # no pre-registered systems: refused
        assert refuses(sealed.open_sealed, [], **kw) and refuses(sealed.open_sealed, [""], **kw) and not ledger.exists()
        # the first read returns the rows and leaves one ledger entry, written before the text came back
        rows = sealed.open_sealed(["sys-b", "sys-a"], **kw)
        assert [r["id"] for r in rows] == ["a", "b"]
        entries = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines()]
        assert len(entries) == 1 and entries[0]["systems"] == ["sys-a", "sys-b"] and entries[0]["commit"] == "abc1234"
        assert entries[0]["sha256"] == sha and entries[0]["purpose"] == "scoring" and entries[0]["time"].endswith("Z")
        # the second read is refused, whatever the systems, and the ledger is unchanged
        before = ledger.read_bytes()
        assert refuses(sealed.open_sealed, ["sys-c"], **kw) and ledger.read_bytes() == before
        # a changed file is refused even in a fresh ledger
        path.write_bytes(path.read_bytes() + b"\n")
        ledger.unlink()
        assert refuses(sealed.open_sealed, ["sys-a"], **kw) and not ledger.exists()
        # an unreadable ledger line does not reopen the file
        path.write_bytes(path.read_bytes().rstrip(b"\n") + b"\n")
        ledger.write_text("not json\n", encoding="utf-8")
        assert refuses(sealed.open_sealed, ["sys-a"], path=path, ledger=ledger, sha=hashlib.sha256(path.read_bytes()).hexdigest(), commit="x")
    # key hashes ignore case, spacing and punctuation, and are 16 hex digits
    a = sealed.key_hashes([{"text": "I went there, twice.", "fixed": "I went there twice."}])
    b = sealed.key_hashes([{"text": "i WENT there twice", "fixed": "i went  there, twice!"}])
    assert a == b and len(a) == 1 and all(len(h) == 16 for h in a)
    # the shared builders' held-back set also knows the fresh keys by hash (nitpicky_data.open_set.Held)
    from nitpicky_data import open_set
    open_set.Held._fresh = {hashlib.sha256(b"iwenttheretwice").hexdigest()[:16]}
    held = open_set.Held({"abc"}) | {"def"}
    assert isinstance(held, open_set.Held) and isinstance({"x"} | open_set.Held(), open_set.Held)
    assert "abc" in held and "def" in held and "iwenttheretwice" in held and "other" not in held
    del open_set.Held._fresh
    # post hashes: stable, 16 hex digits, site and id both matter
    assert sealed.post_hash("english", "12") == sealed.post_hash("english", "12") != sealed.post_hash("ell", "12") != sealed.post_hash("english", "13")
    assert len(sealed.post_hash("english", "12")) == 16 and isinstance(sealed.fresh_posts(), set)
    # the constants point at the real sealed file, which these checks never open
    assert sealed.SEALED == Path("data/fresh/test.jsonl") and sealed.READS == Path("data/fresh/READS.jsonl")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
