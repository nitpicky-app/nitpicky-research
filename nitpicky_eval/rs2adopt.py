"""The test machine check's numbers on the 250 seeded dev passages (runs/rv/rs2adopt-ids.json, set RV_IDS to it).

  python -m nitpicky_eval.rs2adopt noise      A-mid's `first` decoded again on the 250 (same GGUF, build, session) -> run amidnoise-b12855.first
  python -m nitpicky_eval.rs2adopt report     (a) usable and McNemar, noise floor, D; (b) AI-tone / banlist additions -> runs/rv/rs2adopt.json

RS2's decodes come from `rvt gen nitpicky-rewriter-2b-rs2-mid-b12855 first|s14|ban|s15|s16` (RV_IDS, LLAMA_SERVER=data/llama-b12855/llama-server.exe),
then `rv retry1` and `rv bestof` as for A-mid's runs. (c) is `rvt time` on the full dev set's 30 seeded passages (RV_IDS unset); (d) is the server starting.
"""
import json
import os
import sys

from . import rv, rvt  # noqa: F401  (importing rvt points rv's check cache at checks.rvt.jsonl, where A-mid's pairs already are)
from .voice import added_tells

A, R = "nitpicky-rewriter-2b-rv23-mid-b12855", os.environ.get("RS2ADOPT_R", "nitpicky-rewriter-2b-rs2-mid-b12855")  # RS2ADOPT_R / RS2ADOPT_OUT: the RS2b careful-mode check


def noise():
    from . import rvt
    from .rewrite import MODELS
    rvt.register()
    rvt.build_alias(A, rv.server_build())
    MODELS["amidnoise-b12855"] = MODELS[A]
    rv.gen("amidnoise-b12855", "first")


def report():
    assert os.environ.get("RV_IDS"), "set RV_IDS=runs/rv/rs2adopt-ids.json"
    data = rv.rows()
    assert len(data) == 250
    runs = {"A.retry1": f"{A}.retry1", "R.retry1": f"{R}.retry1", "A.D": f"{A}.ban-best4", "R.D": f"{R}.ban-best4", "A.first": f"{A}.first",
            "A.noise": "amidnoise-b12855.first"}
    per = {k: rv.verdicts(n) for k, n in runs.items() if rv.run_path(n).exists()}
    outs = {k: rv.load(runs[k]) for k in per}
    use = lambda k: [bool(p["usable"]) for p in per[k]]
    pair = lambda x, y: (sum(a and not b for a, b in zip(use(x), use(y))), sum(b and not a for a, b in zip(use(x), use(y))))
    res = {"passages": len(data), "usable": {k: sum(use(k)) / len(data) for k in per}}
    b, c = pair("A.retry1", "R.retry1")  # b: A-mid usable only, c: RS2 usable only
    res["a"] = {"A_mid": res["usable"]["A.retry1"], "RS2": res["usable"]["R.retry1"], "RS2_minus_A_mid_pts": round((res["usable"]["R.retry1"] - res["usable"]["A.retry1"]) * 100, 2),
                "A_mid_only_usable": b, "RS2_only_usable": c, "mcnemar_p": rv.mcnemar_p(b, c), "holds": (res["usable"]["A.retry1"] - res["usable"]["R.retry1"]) * 100 <= 2.0}
    if "A.noise" in per:
        n1, n2 = pair("A.first", "A.noise")
        same = sum(outs["A.first"][r["id"]]["out"] == outs["A.noise"][r["id"]]["out"] for r in data)
        res["noise_floor"] = {"A_mid_first_stored": res["usable"]["A.first"], "A_mid_first_again": res["usable"]["A.noise"], "identical_outputs": same,
                              "stored_only_usable": n1, "again_only_usable": n2}
    tone = lambda k: sum(bool(rv.ai_tone(r["text"], outs[k][r["id"]]["out"]) or added_tells(r["text"], outs[k][r["id"]]["out"])) for r in data)
    res["b_tone_or_banlist_additions"] = {k: tone(k) for k in ("A.retry1", "R.retry1", "A.D", "R.D") if k in per}
    res["b_holds"] = res["b_tone_or_banlist_additions"].get("R.retry1", 1) == 0 and res["b_tone_or_banlist_additions"].get("R.D", 1) == 0
    res["mean_changed_usable"] = {k: (lambda xs: sum(xs) / max(len(xs), 1))([p["changed"] for p in per[k] if p["usable"]]) for k in per}
    res["changed_ratio_R_over_A"] = {s: res["mean_changed_usable"][f"R.{s}"] / res["mean_changed_usable"][f"A.{s}"] for s in ("retry1", "D") if f"R.{s}" in per and f"A.{s}" in per}
    out = rv.RUNS / os.environ.get("RS2ADOPT_OUT", "rs2adopt.json")
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"noise": noise, "report": report}[sys.argv[1]]()
