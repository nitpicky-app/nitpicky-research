"""Score the teachers' answers (data/clean/teacher/*.jsonl) and pick the setup on REALEC dev F0.5.

uv run --no-sync --extra models python -m nitpicky_eval.teacher_choice      table -> runs/teacher-choice.json (+ runs/teacher-table.json)
Setups: each teacher's greedy; each teacher's quorum 2/3/4 of its 5 answers (greedy + 4 samples); union2 of the two best families.
Kill rule: no setup at least as good as shipped Standard on the same REALEC dev sentences -> teachers are judges only
(choice "judges-only"). The plan's absolute 60 can't be reached: REALEC's single partial reference gives Standard 37.66 on all of dev.
"""
import json
import tempfile
from pathlib import Path

from .teacher_score import union2, vote

DIR = Path("data/clean/teacher")
ITEMS = DIR / "work/items.json"


PLAIN = {"\u2011": "-", "\u2010": "-", "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "}


def plain(answer, src):
    """gpt-oss writes non-breaking hyphens and curly quotes: back to the source's plain marks unless the source has them."""
    for fancy, mark in PLAIN.items():
        if fancy not in src:
            answer = answer.replace(fancy, mark)
    return answer


def answers():
    got = {}
    for f in sorted(DIR.glob("*.jsonl")):
        rows = {r["id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}
        got[f.stem] = rows
    return got


def realec_subset(idx, outs):
    from . import grammar
    from .clean_bars import REALEC_M2
    blocks = Path(REALEC_M2).read_text(encoding="utf-8").strip().split("\n\n")
    with tempfile.TemporaryDirectory() as tmp:
        ref, hyp = Path(tmp) / "ref.m2", Path(tmp) / "hyp.m2"
        ref.write_text("\n\n".join(blocks[i] for i in idx) + "\n\n", encoding="utf-8")
        srcs, _ = grammar.read_m2(ref)
        grammar.annotate(srcs, outs, hyp)
        return grammar.score(hyp, ref)


def everyday(sent_out, memo):
    from .everyday_diagnose import sentences
    from .everyday import score
    from .s4_vote import everyday_rows
    rows = everyday_rows()  # the uploadable rows only (pf.score's "dev" has every row)
    texts = [r["text"] for r in rows]
    outs = []
    for text, parts in zip(texts, sentences(texts)):
        for off, s in sorted(parts, reverse=True):  # right to left keeps the offsets good
            text = text[:off] + sent_out.get(s, s) + text[off + len(s):]
        outs.append(text)
    got = score({r["id"]: o for r, o in zip(rows, outs)}, rows)
    return {"score": round(got["score"], 2), "fixed": round(got["fixed"], 2), "fa": round(got["false_alarm"], 2)}


def main():
    items = json.loads(ITEMS.read_text(encoding="utf-8"))
    got = answers()
    complete = {m: rows for m, rows in got.items() if all(it["id"] in rows for it in items)}
    print("complete teachers:", list(complete), "| partial:", [m for m in got if m not in complete], flush=True)
    five = lambda m, it: [plain(a or it["text"], it["text"]) for a in [complete[m][it["id"]]["greedy"], *complete[m][it["id"]]["samples"]]]
    setups = {}
    for m in complete:
        setups[f"{m} greedy"] = lambda it, m=m: five(m, it)[0]
        for q in (2, 3, 4, 5):
            setups[f"{m} quorum {q}/5"] = lambda it, m=m, q=q: vote(five(m, it), it["text"], q)
    realec = [it for it in items if it["id"].startswith("realec:")]
    idx = [int(it["id"].split(":")[1]) for it in realec]
    ev = [it for it in items if it["id"].startswith("everyday:")]
    table, memo = {}, {}

    def run(name, fn):
        r = realec_subset(idx, [fn(it) for it in realec])
        e = everyday({it["text"]: fn(it) for it in ev}, memo)
        table[name] = {"realec": r, "everyday": e}
        print(f"{name:32} REALEC F0.5 {r['f0.5'] * 100:5.2f} (P {r['precision'] * 100:5.2f} R {r['recall'] * 100:5.2f})  everyday {json.dumps(e)[:90]}", flush=True)
    from .clean_bars import outputs
    std = outputs("standard")
    floor = realec_subset(idx, [std[i] for i in idx])["f0.5"]
    print(f"{'shipped Standard':32} REALEC F0.5 {floor * 100:5.2f} (the floor)", flush=True)
    for name, fn in setups.items():
        run(name, fn)
    best = {}
    for name, v in table.items():
        m = name.split(" ")[0]
        if v["realec"]["f0.5"] > best.get(m, ("", -1))[1]:
            best[m] = (name, v["realec"]["f0.5"])
    top2 = sorted(best, key=lambda m: -best[m][1])[:2]
    if len(top2) == 2:
        a, b = top2
        run(f"union2 {a}+{b}", lambda it: union2(five(a, it), five(b, it), it["text"]))
    Path("runs/teacher-table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    name = max(table, key=lambda n: table[n]["realec"]["f0.5"])
    f = table[name]["realec"]["f0.5"]
    if f < floor:
        choice = {"rule": "judges-only", "best": name, "f0.5": f, "floor": floor, "models": list(complete)}
    elif name.startswith("union2"):
        choice = {"rule": "union2", "models": name.split(" ")[1].split("+"), "k": 0, "f0.5": f}
    else:
        m, kind = name.split(" ")[0], name.split(" ", 1)[1]
        choice = {"rule": "quorum", "models": [m], "k": 1 if kind == "greedy" else int(kind.split(" ")[1][0]), "greedy_only": kind == "greedy", "f0.5": f}
    job = json.loads((DIR / "work/job.json").read_text(encoding="utf-8"))
    choice["prompt"] = job["messages"]
    choice["floor"] = floor
    Path("runs/teacher-choice.json").write_text(json.dumps(choice, indent=1, ensure_ascii=False), encoding="utf-8")
    print("CHOICE", name, f"{f * 100:.2f}", choice["rule"], flush=True)


if __name__ == "__main__":
    main()
