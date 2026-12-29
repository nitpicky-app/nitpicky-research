"""How sure is the model of each edit? Curves of errors caught against correct sentences changed, to compare recipes at equal caution.

An edit's confidence is how much more likely the model found its first changed token than the token that would have kept the
writer's text: log p(edit) - log p(copy). The sentence gate leaves a sentence alone unless its most confident edit clears the bar.
Edits made of several tokens are judged by their first one, so edits that depend on each other can score oddly.

uv run --extra models python -m nitpicky_eval.confidence --model nitpicky-scale-a --benchmark bea19-dev
Choose a product threshold on another benchmark than the one the curves are compared on, so it isn't tuned on BEA-2019 dev.
"""
import argparse
import json
from pathlib import Path

from nitpicky_model.edits import apply_edits, span_edits, suggestions

from .__main__ import main as evaluate, read_lines
from .baselines import BENCHMARKS, MODELS, detok, gguf_outputs
from .grammar import read_m2

TOP = 20  # alternatives llama-server reports per token; a copy token outside them makes the edit at least this sure
THRESHOLDS = (0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10)


def token_text(entry):
    return bytes(entry.get("bytes") or []).decode("utf-8", "replace") or entry["token"]


def edit_margins(source, reply):
    """(edit, confidence) for each edit the voice filter keeps, from one llama-server reply with per-token probabilities."""
    content, tokens = reply["content"], reply["completion_probabilities"]
    lead = len(content) - len(content.lstrip())
    hyp = content.strip()
    kept = {(e["start"], e["end"], e["replacement"]) for e in suggestions(source, hyp)}
    starts, pos = [], 0
    for t in tokens:
        starts.append(pos)
        pos += len(token_text(t))
    out, delta = [], 0
    for e in span_edits(source, hyp):
        at = e["start"] + delta + lead  # where the edit begins in the reply, since the text before it is unchanged
        delta += len(e["replacement"]) - (e["end"] - e["start"])
        if (e["start"], e["end"], e["replacement"]) not in kept:
            continue
        i = max((k for k, s in enumerate(starts) if s <= at), default=0)
        theirs = " " * lead + source  # the reply with nothing changed
        place = starts[i] - (at - lead - e["start"])  # that token's position in the unchanged text
        margin = None
        for t in tokens[i:]:
            text = token_text(t)
            # "day" for "days" starts like a copy, but stopping short is the edit. So it only counts as copying if no longer token would copy more.
            copies = [a for a in t["top_logprobs"] if token_text(a) and token_text(a) != text and theirs.startswith(token_text(a), place)]
            if text and theirs.startswith(text, place) and not any(len(token_text(a)) > len(text) for a in copies):
                place += len(text)
                continue
            copies = [a["logprob"] for a in copies]
            floor = min((a["logprob"] for a in t["top_logprobs"]), default=t["logprob"])
            margin = t["logprob"] - (max(copies) if copies else floor)
            break
        out.append((e, margin if margin is not None else 0.0))
    return out


def outputs_at(sources, margins, threshold, gate):
    """Every sentence's output with only the edits the threshold allows: each edit on its own, or the whole sentence by its best edit."""
    result = []
    for src, scored in zip(sources, margins):
        if gate:
            edits = [e for e, _ in scored] if scored and max(m for _, m in scored) >= threshold else []
        else:
            edits = [e for e, m in scored if m >= threshold]
        result.append(" ".join(apply_edits(src, sorted(edits, key=lambda e: e["start"])).split()))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    args = ap.parse_args(argv)
    ref = BENCHMARKS[args.benchmark]
    raw = Path(ref).with_suffix(".raw.txt")
    sources = read_lines(raw) if raw.exists() else [detok(s) for s in read_m2(ref)[0]]
    runs = Path("runs")
    progress = runs / f"{args.model}.{args.benchmark}.confidence.jsonl"
    done = {}
    if progress.exists():
        done = {r["i"]: r["reply"] for r in map(json.loads, progress.open(encoding="utf-8"))}
    pending = [(i, s) for i, s in enumerate(sources) if i not in done]
    if pending:
        with progress.open("a", encoding="utf-8", newline="\n") as f:
            for i, reply, _ in gguf_outputs(MODELS[args.model], pending, extra={"n_probs": TOP}):
                keep = {"content": reply["content"], "completion_probabilities": [{"bytes": t.get("bytes"), "token": t["token"], "logprob": t["logprob"],
                        "top_logprobs": [{"bytes": a.get("bytes"), "token": a["token"], "logprob": a["logprob"]} for a in t["top_logprobs"]]} for t in reply["completion_probabilities"]]}
                done[i] = keep
                f.write(json.dumps({"i": i, "reply": keep}, ensure_ascii=False) + "\n")
                f.flush()
    margins = [edit_margins(sources[i], done[i]) for i in range(len(sources))]
    input_file = runs / f"{args.model}.{args.benchmark}.confidence.input.txt"
    input_file.write_text("\n".join(sources) + "\n", encoding="utf-8", newline="\n")
    curve = []
    for gate in (False, True):
        for t in THRESHOLDS:
            hyp_file = runs / f"{args.model}.{args.benchmark}.confidence.{'gate' if gate else 'edit'}-{t}.txt"
            hyp_file.write_text("\n".join(outputs_at(sources, margins, t, gate)) + "\n", encoding="utf-8", newline="\n")
            report = evaluate(["--ref", ref, "--hyp", str(hyp_file), "--input", str(input_file)])
            scores = next((v for v in report.values() if isinstance(v, dict) and "f0.5" in v and v.get("precision") is not None), {})
            row = {"mode": "gate" if gate else "edit", "threshold": t, **{k: scores.get(k) for k in ("precision", "recall", "f0.5")},
                   "correct_changed": report["voice"].get("clean_sentences_touched"), "changed": report["voice"]["sentences_changed"]}
            curve.append(row)
            print(json.dumps(row), flush=True)
    (runs / f"{args.model}.{args.benchmark}.curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
