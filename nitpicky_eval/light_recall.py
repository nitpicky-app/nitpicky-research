"""Light recall: the pass rule's verdicts per candidate, from runs/light-sweep-scores.json (B = its "light" entry).

The rule is written in our notes. Download and memory
come from files and from `measure` (the CLI's peak working set, B and candidate on the same texts); they are passed in, not guessed.

uv run --no-sync python -m nitpicky_eval.light_recall light-sp light-wide     # a table and the verdicts per rule line
"""
import json
import sys
from pathlib import Path

SCORES = Path("runs/light-sweep-scores.json")
KINDS = ("spelling", "realword", "capital")


def verdict(scores, arm, download_mb=None, base_download_mb=346.4, memory_mb=None, base_memory_mb=None):
    """{rule line: (ok, text)} for one candidate against B. None for a line whose inputs are not given."""
    b, c = scores["light"], scores[arm]
    k = lambda v: v["dev"]["kinds"]
    out = {}
    d = c["dev"]["score"] - b["dev"]["score"]
    up = {x: round(k(c)[x] - k(b)[x], 2) for x in KINDS}
    out["1 everyday dev >= B+1.0 and a weak kind >= +5, none < -1"] = (d >= 1.0 and max(up.values()) >= 5.0 and min(up.values()) >= -1.0,
                                                                         f"dev {c['dev']['score']} ({d:+.2f}); kinds {up}")
    if not all(n in c for n in ("kinds-dev", "bea19-dev", "conll14", "voice", "casual", "easy")):
        return {**out, "2-3 incomplete": (None, "sets still missing: " + ", ".join(n for n in ("kinds-dev", "bea19-dev", "conll14", "voice", "casual", "easy") if n not in c))}
    g = lambda s, f: scores[arm][s][f] - b[s][f]
    ok2 = (g("kinds-dev", "score") >= -0.1 and g("bea19-dev", "score") >= -0.1 and g("conll14", "score") >= -0.1 and g("bea19-dev", "p") >= -2.0)
    out["2 kinds-dev, BEA dev, CoNLL >= B-0.1; BEA precision >= B-2"] = (ok2, f"kinds-dev {g('kinds-dev', 'score'):+.2f}, BEA {g('bea19-dev', 'score'):+.2f} (P {g('bea19-dev', 'p'):+.2f}, "
                                                                          f"R {g('bea19-dev', 'r'):+.2f}), CoNLL {g('conll14', 'score'):+.2f}")
    cr = c.get("casual-real-dev", {}).get("all")
    ok3 = (c["voice"]["score"] <= 5.0 and c["casual"]["score"] <= 5.0 and (cr is None or cr <= b["casual-real-dev"]["all"] + 0.5)
           and c["easy"]["fixed"] >= b["easy"]["fixed"] and c["easy"]["false_alarms"] == 0)
    out["3 fiction, casual <= 5; casual-real <= B+0.5; easy fixed >= B, no false alarms"] = (
        None if cr is None else ok3, f"fiction {c['voice']['score']}, casual {c['casual']['score']}, casual-real {cr}, easy {c['easy']['fixed']}/{c['easy']['false_alarms']}")
    if download_mb is not None:
        out["4a download <= 3x B"] = (download_mb <= 3 * base_download_mb, f"{download_mb:.0f} MB vs B {base_download_mb:.0f}")
    if memory_mb is not None and base_memory_mb:
        out["4b peak memory <= 2x B"] = (memory_mb <= 2 * base_memory_mb, f"{memory_mb} MB vs B {base_memory_mb}")
    return out


def table(scores, arms):
    cols = [("dev", "score"), ("kinds-dev", "score"), ("bea19-dev", "score"), ("bea19-dev", "p"), ("bea19-dev", "r"), ("conll14", "score"), ("voice", "score"), ("casual", "score"),
            ("casual-real-dev", "all"), ("easy", "fixed"), ("cweb-tune", "score"), ("gmeg-wiki-dev", "score")]
    lines = ["arm".ljust(14) + "".join(f"{n[:7]}.{f[:5]}".rjust(14) for n, f in cols) + "   spelling realword capital"]
    for arm in arms:
        v = scores[arm]
        cell = lambda n, f: str(v[n][f]) if n in v and f in v[n] else "-"
        kinds = v["dev"]["kinds"]
        lines.append(arm.ljust(14) + "".join(cell(n, f).rjust(14) for n, f in cols) + f"   {kinds['spelling']:8} {kinds['realword']:8} {kinds['capital']:7}")
    return "\n".join(lines)


if __name__ == "__main__":
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    arms = ["light", *sys.argv[1:]]
    print(table(scores, arms))
    for arm in arms[1:]:
        print("\n" + arm)
        for line, (ok, text) in verdict(scores, arm).items():
            print(f"  {'PASS' if ok else 'n/a ' if ok is None else 'FAIL'}  {line}: {text}")
