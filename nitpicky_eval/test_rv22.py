"""Self-check for rv22's generalised AI-judge files (RV24): python -m nitpicky_eval.test_rv22"""
import json
import tempfile
from pathlib import Path

from . import rv22


def test_ai_build_and_tally():
    data = [{"id": f"p{i}", "slice": "fresh", "text": f"one two three four five six seven eight nine ten {i}"} for i in range(14)]
    new = {r["id"]: {"out": r["text"].replace("one two", "uno dos")} for r in data}
    old = {r["id"]: {"out": r["text"].replace("three four", "tres cuatro") if i < 9 else r["text"]} for i, r in enumerate(data)}
    rv22.rows = lambda half, adoption=False: data  # rv22 imported these names; the real runs are never touched
    rv22.load = lambda name, half: {"N": new, "O": old}[name]
    with tempfile.TemporaryDirectory() as tmp:
        out, mp = Path(tmp) / "judge", Path(tmp) / "map.json"
        rv22.ai_build("N", "O", "dev", n=5, out_dir=out, map_path=mp, checks=2)
        amap = json.loads(mp.read_text(encoding="utf-8"))
        files = sorted(out.glob("p*c*.json"))
        items = [it for f in files for it in json.loads(f.read_text(encoding="utf-8"))["items"]]
        assert len(files) == 4 and len(items) == len(amap) == 2 * (5 + 2)
        assert all(set(it) == {"qid", "original", "A", "B"} for it in items)  # blind: no system names in the judge files
        pas = {(m["pass"], m["passage"]): m["A"] for m in amap.values() if "passage" in m}
        assert len({p for _, p in pas}) == 5 and all(int(p[1:]) < 9 for _, p in pas)  # only eligible passages (both rewrote, differ)
        assert all(pas[1, p] != pas[2, p] for _, p in pas)  # pass 2 swaps A/B
        # a judge who always prefers the new system and passes every attention item
        ans = {q: m["attention"] if "attention" in m else ("A" if m["A"] == "new" else "B") for q, m in amap.items()}
        (Path(tmp) / "ans.json").write_text(json.dumps(ans), encoding="utf-8")
        rep = rv22.ai_tally([Path(tmp) / "ans.json"], mp)
        assert rep["new"] == 5 and rep["old"] == 0 and rep["consistency"] == 1.0 and not rep["void_passes"] and not rep["fails"]


if __name__ == "__main__":
    test_ai_build_and_tally()
    print("ok")
