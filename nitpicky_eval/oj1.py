"""An open-model meaning judge against the Sonnet judges (laptop side; never touches *-map.json except to unblind the tally).

  python -m nitpicky_eval.oj1 check ROUND [SETUPS]       validate data/rv/oj1/ROUND-O-{S1,S2,T1,T2}.json against the round's qid set
  python -m nitpicky_eval.oj1 report ROUND               kappas (open vs Sonnet, Sonnet vs Sonnet), tally with the open files and with the Sonnet files,
                                                         the pass rule's two parts per setup  -> runs/rv/oj1-ROUND.json
  python -m nitpicky_eval.oj1 test

Setups: sonnet = S1,S2 (the "sonnet" prompt), strict = T1,T2 (the "strict" prompt). Kappa is Cohen's over every item of the round's file
(real items and attention items), same / changed per rv25.verdict. The tally never writes runs/rv/ROUND-tally.json here (the Sonnet reference lives there).
"""
import json
import os
import sys
from pathlib import Path

OJ = Path("data/rv/oj1")
SETUPS = {"sonnet": ("S1", "S2"), "strict": ("T1", "T2")}
KAPPA_MARGIN, DROP_MARGIN = 0.10, 1.5


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verdict(a):
    a = str(a).strip().lower()
    return "same" if a.startswith("same") else "changed" if a.startswith("changed") else None


def kappa(a, b):
    ks = sorted(set(a) & set(b))
    va, vb = [verdict(a[k]) for k in ks], [verdict(b[k]) for k in ks]
    n = len(ks)
    po = sum(x == y for x, y in zip(va, vb)) / n
    pe = sum((va.count(c) / n) * (vb.count(c) / n) for c in ("same", "changed"))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def check(round_, path):
    """Raises unless the answer file's keys are exactly the round's qids and every value is 'same' or starts with 'changed:'."""
    qids = {i["qid"] for i in load(f"data/rv/{round_}-real.json")["items"]}
    ans = load(path)
    assert set(ans) == qids, f"{path}: key set differs ({len(set(ans) ^ qids)} qids)"
    bad = [k for k, v in ans.items() if not (v == "same" or str(v).startswith("changed:"))]
    assert not bad, f"{path}: {len(bad)} malformed values, e.g. {bad[:3]}"
    return ans


def files(round_, kind, variant=""):
    """kind 'O' (open) or 'S' (the Sonnet answers in data/rv/ROUND-judge/ans-*.json); {setup: [path, path]}"""
    return {s: [(str(OJ / "raw" / f"{round_}-{variant}-{n}.json") if variant else str(OJ / f"{round_}-O-{n}.json")) if kind == "O" else f"data/rv/{round_}-judge/ans-{n}.json" for n in ns] for s, ns in SETUPS.items()}


def report(round_, variant=""):
    """variant: a tuning variant's raw files (data/rv/oj1/raw/ROUND-VARIANT-*.json, not written to runs/); empty: the frozen ROUND-O-*.json files."""
    os.environ["RS2_ROUND"] = round_  # before rs2 is imported: its paths follow the round
    from nitpicky_eval import rs2
    out = {"round": round_, "setups": {}}
    ref_in = files(round_, "S")
    for s, paths in files(round_, "O", variant).items():
        sonnet = [load(p) for p in ref_in[s]]
        open_ = [check(round_, p) for p in paths]
        k_ss = kappa(*sonnet)
        k_os = [kappa(o, x) for o in open_ for x in sonnet]  # 4 pairs: each open run against each Sonnet run
        k_oo = kappa(*open_)
        t_open = rs2.tally_one(paths)
        t_son = rs2.tally_one(ref_in[s])
        d_open, d_son = t_open["drop_points"], t_son["drop_points"]
        part_a = sum(k_os) / len(k_os) >= k_ss - KAPPA_MARGIN
        part_b = abs(d_open - d_son) <= DROP_MARGIN
        out["setups"][s] = {"kappa_sonnet_sonnet": round(k_ss, 4), "kappa_open_sonnet": [round(k, 4) for k in k_os],
                            "kappa_open_sonnet_mean": round(sum(k_os) / len(k_os), 4), "kappa_open_open": round(k_oo, 4),
                            "bar_a": round(k_ss - KAPPA_MARGIN, 4), "part_a": part_a,
                            "drop_open": d_open, "drop_sonnet": d_son, "part_b": part_b, "pass": bool(part_a and part_b),
                            "open": {x: t_open[x] for x in ("judges", "void", "split_items", "labelled_items", "slip_rate_A_mid", "slip_rate_RS2",
                                                            "A_mid_better", "RS2_better", "boot_ci_points", "mcnemar_p", "verdict")},
                            "sonnet": {x: t_son[x] for x in ("judges", "void", "split_items", "labelled_items", "slip_rate_A_mid", "slip_rate_RS2",
                                                             "A_mid_better", "RS2_better", "boot_ci_points", "mcnemar_p", "verdict")},
                            "open_changed_counts": [sum(verdict(v) == "changed" for v in o.values()) for o in open_]}
    out["PASS"] = all(v["pass"] for v in out["setups"].values())
    Path(f"runs/rv/oj1-{round_}{'-' + variant if variant else ''}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def test():
    a = {"1": "same", "2": "changed: x", "3": "same", "4": "changed: y"}
    assert kappa(a, a) == 1.0
    b = {"1": "changed: z", "2": "same", "3": "changed: z", "4": "same"}
    assert kappa(a, b) == -1.0
    assert verdict("Changed: n") == "changed" and verdict("nope") is None
    print("oj1 test ok")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "check":
        for s, ps in files(args[0], "O").items():
            for p in ps:
                if Path(p).exists():
                    ans = check(args[0], p)
                    print(p, len(ans), sum(verdict(v) == "changed" for v in ans.values()), "changed")
    else:
        {"report": report, "test": test}[cmd](*args)
