"""English rows of lang-uk/WikiEdits-MultiGEC (OmniGEC, Kovalchuk et al. 2025): human copyedits from Wikipedia's newcomer "copyedit"
task, 2024-09-28 to 2025-05-15, tagged MIT (the text itself is Wikipedia's, CC BY-SA). Test only: never trained
on. Fetched through Hugging Face's dataset rows API (no parquet reader needed), 100 rows a request, English block only.

uv run --no-sync python -m nitpicky_data.wikiedits_multigec   -> data/wikiedits-multigec/english.jsonl ({"text", "correction"})
"""
import json
import time
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows?dataset=lang-uk/WikiEdits-MultiGEC&config=default&split=train&offset={}&length={}"
OUT = Path("data/wikiedits-multigec/english.jsonl")


def fetch(offset, length):
    for attempt in range(3):
        try:
            req = urllib.request.Request(API.format(offset, length), headers={"User-Agent": "nitpicky-research/0.1"})
            return [r["row"] for r in json.loads(urllib.request.urlopen(req, timeout=60).read())["rows"]]
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def rows(offset):
    """100 rows from offset; a page the API can't serve is read 10 at a time, and pieces that still fail are skipped."""
    got = fetch(offset, 100)
    if got is not None:
        return got
    out = []
    for k in range(offset, offset + 100, 10):
        out += fetch(k, 10) or []
    return out


def main():
    start = 0
    lo, hi = 0, 5000  # the English block starts somewhere in here (rows are grouped by language)
    while hi - lo > 100:
        mid = (lo + hi) // 2
        if rows(mid)[0]["language"] == "english":
            hi = mid
        else:
            lo = mid
    out, offset = [], lo
    while True:
        batch = rows(offset)
        english = [r for r in batch if r["language"] == "english"]
        out += [{"text": r["text"], "correction": r["correction"]} for r in english]
        if not batch or (out and not english):
            break
        offset += 100
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(len(out), "English rows ->", OUT)


if __name__ == "__main__":
    main()
