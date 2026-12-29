"""Standard's default cutoff plus the extra edits of a bold cutoff that the edit checker accepts.

Reads saved engine outputs (clean_std score) and runs no engine. The grid is frozen: bold cutoffs 0,0.4 and -0.3,0.3; thresholds 0.5, 0.7, 0.8, 0.9.

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.verifier <checker folder> <clean Standard name> [sets] [bold cutoffs, split by ;]
"""
import json
import sys
from pathlib import Path

from nitpicky_model.edits import apply_edits, span_edits
from nitpicky_model.tense import moves_tense

USUAL, BOLD, THRESHOLDS = "0,0.6", ("0,0.4", "-0.3,0.3"), (0.5, 0.7, 0.8, 0.9)
SETS, OUT = ("dev", "voice", "casual", "mustfix"), Path("runs/clean-verifier.json")


def extras(text, usual, bold):
    """The bold run's edits that touch none of the usual run's and leave every verb in its tense."""
    have = span_edits(text, usual)
    return [e for e in span_edits(text, bold) if not any(e["start"] < h["end"] and h["start"] < e["end"] for h in have)
            and not moves_tense(text, e["start"], e["end"], e["replacement"])]


def merged(text, usual, extra, scores, threshold):
    keep = [e for e, s in zip(extra, scores) if s >= threshold]
    return apply_edits(text, sorted(span_edits(text, usual) + keep, key=lambda e: e["start"])) if keep else usual


def checker(folder, batch=32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(folder), AutoModelForSequenceClassification.from_pretrained(folder).eval()

    def score(pairs):
        out = []
        with torch.no_grad():
            for s in range(0, len(pairs), batch):
                enc = tok([a for a, _ in pairs[s:s + batch]], [b for _, b in pairs[s:s + batch]], truncation=True, max_length=256, padding=True, return_tensors="pt")
                out += model(**enc).logits.softmax(-1)[:, 1].tolist()
        return out
    return score


def main(folder, name, sets=SETS, bolds=BOLD):
    from .clean_bars import realec_score
    from .clean_std import place, texts_of
    from . import light_bea_test as lb
    from .mustfix import marked, recall
    from .pf import score as pf_score
    from .port_compare import scoring_rules
    scoring_rules()
    tier, lb.APP = place(name)
    score, got = checker(folder), {}
    for bench in sets:
        texts = texts_of(bench)
        run = lambda cut: lb.app_run(tier, f"{name}@{cut}-{bench}".replace(",", "_"), texts)  # saved by clean_std score
        usual = run(USUAL)
        for bold in bolds:
            extra = [extras(*row) for row in zip(texts, usual, run(bold))]
            flat = iter(score([(t, apply_edits(t, [e])) for t, es in zip(texts, extra) for e in es]))
            marks = [[next(flat) for _ in es] for es in extra]
            for t in THRESHOLDS:
                outs = [merged(*row, t) for row in zip(texts, usual, extra, marks)]
                got.setdefault(f"{bold}>{t}", {})[bench] = (outs, texts)
    lines = {}
    for arm, parts in got.items():
        line = {b: realec_score(o) if b == "realec-dev" else pf_score(b, list(zip(x, x)), o, {}) for b, (o, x) in parts.items() if b != "mustfix"}
        if {"dev", "mustfix"} <= set(parts):
            line["mustfix"] = recall(parts["dev"][0], dict(zip([r["id"] for r in marked() if r["set"] != "everyday-dev"], parts["mustfix"][0])))
        lines[arm] = line
        print(arm, line.get("dev", {}).get("score"), line.get("voice"), line.get("casual"), line.get("mustfix", {}).get("all must"), flush=True)
    all_ = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for arm, line in lines.items():  # a later run on other sets adds to the arm
        all_.setdefault(name, {}).setdefault(arm, {}).update(line)
    OUT.write_text(json.dumps(all_, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], tuple(sys.argv[3].split(",")) if sys.argv[3:] else SETS, tuple(sys.argv[4].split(";")) if sys.argv[4:] else BOLD)
