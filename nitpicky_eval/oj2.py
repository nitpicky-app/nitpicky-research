"""The open judge's p(changed) with a threshold fitted on RS2 and frozen (laptop side).

  python -m nitpicky_eval.oj2 fit                 t per setup on RS2 only (grid 0.05..0.95 step 0.01) -> data/rv/oj2/t.json; prints kappa and changed-rate at t
  python -m nitpicky_eval.oj2 report ROUND        answer files data/rv/oj2/ROUND-{S,T}.json at the frozen t, validated; kappas, tally (the one file passed as both files of
                                                  the setup), pass rule for rs4, rule-B numbers for rs4d  -> runs/rv/oj2-ROUND.json
  python -m nitpicky_eval.oj2 test
p files (from training/remote_oj2.py): data/rv/oj2/raw/ROUND-{S,T}-p.json, {qid: {p, pc, ps, text}}.
"""
import json
import os
import sys
from pathlib import Path

from nitpicky_eval.oj1 import DROP_MARGIN, KAPPA_MARGIN, check, kappa, load, verdict

OJ2 = Path("data/rv/oj2")
SONNET = {"S": ("S1", "S2"), "T": ("T1", "T2")}  # OJ2's setup letters -> the Sonnet answer files of OJ1's names
NAMES = {"S": "sonnet", "T": "strict"}
GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]
REF = {"rs4": {"S": 3.96, "T": 2.89}}


def answers(ps, t):
    return {q: ("changed: p>=t" if (v["p"] >= t if v["p"] is not None else v["text"].startswith("changed")) else "same") for q, v in ps.items()}


def sonnet(round_, setup):
    return [load(f"data/rv/{round_}-judge/ans-{n}.json") for n in SONNET[setup]]


def rate(a):
    return sum(verdict(v) == "changed" for v in a.values()) / len(a)


def fit():
    out = {}
    for s in SONNET:
        ps = load(OJ2 / "raw" / f"rs2-{s}-p.json")
        son = sonnet("rs2", s)
        target = sum(rate(x) for x in son) / 2
        rows = []
        for t in GRID:
            a = answers(ps, t)
            rows.append((round(sum(kappa(a, x) for x in son) / 2, 6), -abs(rate(a) - target), t, rate(a)))
        best = max(rows)
        out[s] = {"t": best[2], "kappa_rs2": best[0], "changed_rate": round(best[3], 4), "sonnet_changed_rate": round(target, 4),
                  "neither_in_top20": sum(v["p"] is None for v in ps.values()), "kappa_sonnet_sonnet": round(kappa(*son), 4)}
        print(NAMES[s], out[s])
    (OJ2 / "t.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def report(round_):
    os.environ["RS2_ROUND"] = round_  # before rs2 is imported
    from nitpicky_eval import rs2
    ts = load(OJ2 / "t.json")
    res = {"round": round_, "t": {s: ts[s]["t"] for s in ts}, "setups": {}}
    for s in SONNET:
        ps = load(OJ2 / "raw" / f"{round_}-{s}-p.json")
        a = answers(ps, ts[s]["t"])
        path = OJ2 / f"{round_}-{s}.json"
        path.write_text(json.dumps(a), encoding="utf-8")
        check(round_, path)
        entry = {"t": ts[s]["t"], "changed_rate": round(rate(a), 4), "neither_in_top20": sum(v["p"] is None for v in ps.values())}
        t_open = rs2.tally_one([str(path), str(path)])
        entry["open"] = {x: t_open[x] for x in ("judges", "void", "split_items", "labelled_items", "slip_rate_A_mid", "slip_rate_RS2", "A_mid_better", "RS2_better",
                                               "boot_ci_points", "mcnemar_p", "drop_points", "verdict")}
        if round_ != "rs4d":
            son = sonnet(round_, s)
            ks = [kappa(a, x) for x in son]
            k_ss = kappa(*son)
            entry.update(kappa_open_sonnet=[round(k, 4) for k in ks], kappa_open_sonnet_mean=round(sum(ks) / 2, 4), kappa_sonnet_sonnet=round(k_ss, 4),
                         bar_a=round(k_ss - KAPPA_MARGIN, 4), part_a=sum(ks) / 2 >= k_ss - KAPPA_MARGIN)
            t_son = rs2.tally_one([f"data/rv/{round_}-judge/ans-{n}.json" for n in SONNET[s]])
            entry["sonnet"] = {x: t_son[x] for x in ("slip_rate_A_mid", "slip_rate_RS2", "drop_points", "verdict")}
            entry["part_b"] = abs(t_open["drop_points"] - t_son["drop_points"]) <= DROP_MARGIN
            entry["pass"] = bool(entry["part_a"] and entry["part_b"])
        res["setups"][s] = entry
    if round_ != "rs4d":
        res["PASS"] = all(v["pass"] for v in res["setups"].values())
    else:
        r4 = load("runs/rv/oj2-rs4.json")["setups"]
        old = load("runs/rv/rs4-tally.sonnet-reference.json")["setups"]
        res["ruleB_slip"] = {s: {"RS4d_open": v["open"]["slip_rate_RS2"], "RS4_open": r4[s]["open"]["slip_rate_RS2"], "ok_same_judge": v["open"]["slip_rate_RS2"] <= r4[s]["open"]["slip_rate_RS2"],
                                 "RS4_sonnet_reference": old[NAMES[s]]["slip_rate_RS2"]} for s, v in res["setups"].items()}
    Path(f"runs/rv/oj2-{round_}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def test():
    ps = {"1": {"p": 0.9, "text": None}, "2": {"p": 0.1, "text": None}, "3": {"p": None, "text": "changed: x"}}
    a = answers(ps, 0.5)
    assert [verdict(a[q]) for q in "123"] == ["changed", "same", "changed"]
    print("oj2 test ok")


if __name__ == "__main__":
    {"fit": fit, "report": report, "test": test}[sys.argv[1]](*sys.argv[2:])
