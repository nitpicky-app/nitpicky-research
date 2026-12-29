"""Self-check for nitpicky_data.stackedits.main with a site folder (root/<site>/<site>.PostHistory.xml). uv run --no-sync python -m nitpicky_data.test_stackedits"""
import json
import tempfile
from pathlib import Path

from .stackedits import main

ROW = '<row Id="{i}" PostHistoryTypeId="{t}" PostId="1" UserId="{u}" Comment="fixed typo" Text="{x}" />'


def run():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "demo").mkdir()
        a = "I went to the market yesterday and bought some fresh bread for the whole family."
        b = a.replace("and bought", "and I bought")
        xml = "<posthistory>" + ROW.format(i=1, t=2, u=1, x=a) + ROW.format(i=2, t=5, u=2, x=b) + "</posthistory>"
        (root / "demo" / "demo.PostHistory.xml").write_text(xml, encoding="utf-8")
        out = root / "pairs.jsonl"
        main(root, out, ["demo"])
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert all(r["source"] == "stackexchange-demo" for r in rows)
        main(root, out, ["nope"])  # unknown site: nothing found, empty output
        assert out.read_text(encoding="utf-8") == ""
        return len(rows)


if __name__ == "__main__":
    print(run(), "pairs; ok")
