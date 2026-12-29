"""The blind pairwise human test ("which still sounds like the writer?"), prepared, not run.

  python -m nitpicky_eval.rv22 build NEW OLD [--half test]   runs/rv/rv22-packet-{1..3}.html + data/rv/rv22-key.json
  python -m nitpicky_eval.rv22 tally ANSWERS.json ...         attention checks, Cohen's kappa on the overlap, two-sided sign test

The report's row 22: A/B/same with the original shown, raters who use LLMs often, 2-3 attention checks per packet, 30-50 items every
rater sees (kappa), about 200 non-tie judgments. Here: 3 packets x (80 own + 40 shared + 3 attention) items. Items are passages where
both systems rewrote (>= 10% of words) and differ; A/B order random per item, hidden in the key. An attention item pairs the
original (A or B) with another passage's text: the right answer is the original's side. Adoption (two-sided, report): humans must
not prefer the old system (p < 0.05 for old over new fails it). Built from the test half only at adoption (rv.rows --adoption).
"""
import json
import math
import random
import sys
from pathlib import Path

from .rv import changed, load, rows
from .rv_pages import kappa, page

KEY = Path("data/rv/rv22-key.json")
QUESTIONS = [{"key": "voice", "ask": "Which rewrite still sounds more like the writer of the original?",
              "options": [["A", "A"], ["B", "B"], ["same", "About the same"]]}]
INTRO = ("Each item shows a short original text and two rewrites of it, in a hidden order. Pick the rewrite that still sounds more "
         "like the person who wrote the original (their words, tone and rhythm), or say they are about the same. Don't judge which "
         "is fancier. About 25 minutes. Answers stay in this browser; press Save at the end and send the file back.")


def build(new, old, half="test", packets=3, own=80, shared=40, checks=3, seed=1130):
    rng = random.Random(seed)
    data = {r["id"]: r for r in rows(half, adoption=half == "test")}
    a, b = load(new, half), load(old, half)
    ok = sorted(i for i, r in data.items() if a[i]["out"] != b[i]["out"]
                and min(changed(r["text"], a[i]["out"]), changed(r["text"], b[i]["out"])) >= 0.1)
    need = packets * own + shared
    picked = rng.sample(ok, min(need, len(ok)))
    common, rest = picked[:shared], picked[shared:]
    key = {}

    order = {}

    def item(i, tag):
        pid = f"rv22-{tag}-{i}"
        if pid not in order:  # a shared item keeps ONE A/B order in every packet (the key holds one entry per pid)
            order[pid] = (new, old) if rng.random() < 0.5 else (old, new)
        x, y = order[pid]
        key[pid] = {"passage": i, "A": "new" if x == new else "old", "B": "new" if y == new else "old", "slice": data[i]["slice"]}
        return {"id": pid, "texts": [["Original", data[i]["text"]], ["Rewrite A", (a if x == new else b)[i]["out"]],
                                     ["Rewrite B", (a if y == new else b)[i]["out"]]]}
    for k in range(packets):
        mine = rest[k * own:(k + 1) * own]
        items = [item(i, f"p{k + 1}") for i in mine] + [item(i, "shared") for i in common]
        for c in range(checks):  # the original against an unrelated passage: the original's side is right
            i, other = rng.sample(sorted(data), 2)
            side = rng.choice("AB")
            pid = f"rv22-check{k + 1}{c}-{i}"
            texts = [data[i]["text"], data[other]["text"]] if side == "A" else [data[other]["text"], data[i]["text"]]
            key[pid] = {"attention": side}
            items.append({"id": pid, "texts": [["Original", data[i]["text"]], ["Rewrite A", texts[0]], ["Rewrite B", texts[1]]]})
        rng.shuffle(items)
        out = Path(f"runs/rv/rv22-packet-{k + 1}.html")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page("Which rewrite still sounds like the writer?", INTRO, items, QUESTIONS, f"rv22-packet-{k + 1}"),
                       encoding="utf-8")
    KEY.write_text(json.dumps({"new": new, "old": old, "half": half, "items": key}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(ok)} eligible passages; {packets} packets of {own} + {shared} shared + {checks} checks -> runs/rv/rv22-packet-*.html")


def sign_p(wins, losses):
    n = wins + losses
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)


def tally(paths):
    key = json.loads(KEY.read_text(encoding="utf-8"))["items"]
    raters, report = [], {"raters": {}}
    for path in paths:
        ans = json.loads(Path(path).read_text(encoding="utf-8"))
        checks = [pid for pid in ans if "attention" in key.get(pid, {})]
        passed = sum(ans[pid]["voice"] == key[pid]["attention"] for pid in checks)
        report["raters"][Path(path).name] = {"answers": len(ans), "attention": f"{passed}/{len(checks)}"}
        if passed >= len(checks) - 1:  # at most one missed check
            raters.append(ans)
    verdict = lambda pid, v: "same" if v == "same" else key[pid][v]  # A/B -> new/old
    votes = [verdict(pid, x["voice"]) for ans in raters for pid, x in ans.items() if "passage" in key.get(pid, {})]
    wins, losses = votes.count("new"), votes.count("old")
    shared = sorted(set.intersection(*[{p for p in ans if p.startswith("rv22-shared")} for ans in raters])) if len(raters) > 1 else []
    kappas = [kappa([verdict(p, r1[p]["voice"]) for p in shared], [verdict(p, r2[p]["voice"]) for p in shared])
              for n, r1 in enumerate(raters) for r2 in raters[n + 1:]] if shared else []
    report.update({"kept_raters": len(raters), "new": wins, "old": losses, "same": votes.count("same"), "non_tie": wins + losses,
                   "p_two_sided": sign_p(wins, losses), "kappa_pairs": kappas,
                   "humans_prefer_old": losses > wins and sign_p(wins, losses) < 0.05})
    print(json.dumps(report, indent=1))
    return report


AI_DIR, AI_MAP = Path("data/rv/aijudge"), Path("data/rv/rv22-ai-map.json")
AI_ASK = ("Which rewrite still sounds more like the writer of the original? Answer A, B or same. A rewrite that changes the meaning "
          "or reads like AI does not sound like the writer. Don't reward the fancier one.")


def eligible(data, a, b):
    """rv22's items: passages where both systems rewrote (>= 10% of words) and differ."""
    return sorted(i for i, r in data.items() if a[i]["out"] != b[i]["out"]
                  and min(changed(r["text"], a[i]["out"]), changed(r["text"], b[i]["out"])) >= 0.1)


def ai_build(new=None, old=None, half=None, n=None, out_dir=AI_DIR, map_path=AI_MAP, chunks=2, checks=6, seed=1201):
    """RV23 check (b): blind judge files for AI judges. No new/old: every passage in the rv22 key (RV23's files). Given
    runs new/old (RV24): `n` eligible passages of `half`, a seeded sample (all if fewer qualify). Plus `checks` attention items;
    pass 1 with a random A/B per item, pass 2 the same items with A/B swapped, each pass shuffled and split into `chunks` files.
    Question ids are random; the map (qid -> passage and which side is new/old) is written OUTSIDE the judge folder."""
    rng = random.Random(seed)
    if new is None:
        key = json.loads(KEY.read_text(encoding="utf-8"))
        new, old, half = key["new"], key["old"], key["half"]
    data = {r["id"]: r for r in rows(half, adoption=half == "test")}
    outs = {"new": load(new, half), "old": load(old, half)}
    if n is None:
        passages = sorted({v["passage"] for v in key["items"].values() if "passage" in v})
    else:
        ok = eligible(data, outs["new"], outs["old"])
        passages = sorted(rng.sample(ok, min(n, len(ok))))
    out_dir, map_path = Path(out_dir), Path(map_path)
    first = {i: rng.choice(("new", "old")) for i in passages}  # pass 1's A side
    others = rng.sample([i for i in sorted(data) if i not in set(passages)], checks * 2)
    attn = [(others[2 * c], others[2 * c + 1], rng.choice("AB")) for c in range(checks)]
    amap = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for ps in (1, 2):
        items = []
        for i in passages:
            a_side = first[i] if ps == 1 else ("old" if first[i] == "new" else "new")
            b_side = "old" if a_side == "new" else "new"
            qid = "q%06d" % rng.randrange(10 ** 6)
            while qid in amap:
                qid = "q%06d" % rng.randrange(10 ** 6)
            amap[qid] = {"pass": ps, "passage": i, "A": a_side, "B": b_side, "slice": data[i]["slice"]}
            items.append({"qid": qid, "original": data[i]["text"], "A": outs[a_side][i]["out"], "B": outs[b_side][i]["out"]})
        for i, other, side in attn:
            side = side if ps == 1 else ("B" if side == "A" else "A")
            qid = "q%06d" % rng.randrange(10 ** 6)
            while qid in amap:
                qid = "q%06d" % rng.randrange(10 ** 6)
            amap[qid] = {"pass": ps, "attention": side}
            two = [data[i]["text"], data[other]["text"]] if side == "A" else [data[other]["text"], data[i]["text"]]
            items.append({"qid": qid, "original": data[i]["text"], "A": two[0], "B": two[1]})
        rng.shuffle(items)
        size = -(-len(items) // chunks)
        for c in range(chunks):
            (out_dir / f"p{ps}c{c + 1}.json").write_text(json.dumps({"question": AI_ASK, "items": items[c * size:(c + 1) * size]},
                                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    map_path.write_text(json.dumps(amap, indent=1) + chr(10), encoding="utf-8")
    print(f"{len(passages)} passages + {checks} attention items x 2 passes -> {out_dir}/p*c*.json (map {map_path})")


def ai_tally(paths, map_path=AI_MAP):
    """Answers {qid: "A"|"B"|"same"} from the judge files -> the frozen check (b): a pass is void if it misses > 1 attention item;
    only order-consistent verdicts count; A-mid fails if old is preferred at two-sided sign p < 0.05."""
    amap = json.loads(Path(map_path).read_text(encoding="utf-8"))
    ans = {}
    for path in paths:
        ans.update(json.loads(Path(path).read_text(encoding="utf-8")))
    report, by = {"passes": {}}, {1: {}, 2: {}}
    for qid, v in ans.items():
        m = amap[qid]
        if "attention" in m:
            report["passes"].setdefault(m["pass"], [0, 0])
            report["passes"][m["pass"]][0] += v == m["attention"]
            report["passes"][m["pass"]][1] += 1
        else:
            by[m["pass"]][m["passage"]] = ("same" if v == "same" else m[v], m["slice"])
    void = [ps for ps, (ok, n) in report["passes"].items() if n - ok > 1]
    both = sorted(set(by[1]) & set(by[2]))
    consistent = [(by[1][i][0], by[1][i][1]) for i in both if by[1][i][0] == by[2][i][0]]
    wins, losses = sum(v == "new" for v, _ in consistent), sum(v == "old" for v, _ in consistent)
    slices = {}
    for v, sl in consistent:
        slices.setdefault(sl, {"new": 0, "old": 0, "same": 0})[v] += 1
    report.update({"void_passes": void, "judged_both": len(both), "consistent": len(consistent),
                   "consistency": round(len(consistent) / max(1, len(both)), 3), "new": wins, "old": losses,
                   "same": len(consistent) - wins - losses, "p_two_sided": sign_p(wins, losses), "by_slice": slices,
                   "fails": bool(void) or (losses > wins and sign_p(wins, losses) < 0.05)})
    print(json.dumps(report, indent=1))
    return report


def test():
    assert sign_p(10, 0) < 0.01 and sign_p(5, 5) == 1.0 and sign_p(0, 0) == 1.0
    print("ok")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build(a[1], a[2], a[a.index("--half") + 1] if "--half" in a else "test")
    elif a[0] == "tally":
        tally(a[1:])
    elif a[0] == "ai-build":  # ai-build = RV23's files; ai-build NEW OLD --half dev --n 200 --out DIR --map PATH (RV24)
        opt = lambda flag, default: a[a.index(flag) + 1] if flag in a else default
        if len(a) > 2 and not a[1].startswith("--"):
            ai_build(a[1], a[2], opt("--half", "dev"), int(opt("--n", 200)), opt("--out", AI_DIR), opt("--map", AI_MAP))
        else:
            ai_build()
    elif a[0] == "ai-tally":  # ai-tally [--map PATH] ANSWERS.json ...
        mp = a[a.index("--map") + 1] if "--map" in a else AI_MAP
        ai_tally([x for i, x in enumerate(a[1:], 1) if x != "--map" and a[i - 1] != "--map"], mp)
    elif a[0] == "test":
        test()
