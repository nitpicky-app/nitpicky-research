"""Score a rewriter on the writer's own text: did it rewrite, keep the facts and avoid sounding like AI?

uv run --extra models python -m nitpicky_eval.rewrite --model smaug --detector fakespot-ai/roberta-base-ai-text-detection-v1 --ai-label AI

Progress is saved, so a stopped run resumes.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from training.gates import negation_changed, problems

from .baselines import gguf_outputs
from .detector import detector_shift
from .voice import added_tells

TEST_SET = Path("eval_sets/rewrite_test.jsonl")
DEV_SET = Path("data/job-llm/rw2/inputs.jsonl")  # its 400 "dev" rows: never trained on (RW2-RW5 choices are made here)
VOCAB = Path("eval_sets/rewrite_vocab.txt")
NEARLY_UNCHANGED = 0.1  # under this share of words changed, it didn't really rewrite
LOWER_WORD = re.compile(r"(?<![\w'-])[a-z]+(?:'[a-z]+)?")
# Sentence habits that make text read as AI even with no word from the blocklist. Counted only when the output has more than its source.
AI_PATTERNS = re.compile(
    r"\bnot (?:just|only|merely)\b[^.?!]*\bbut\b|\bplays? an? (?:key|vital|important|significant|central) role\b|\b(?:serves?|stands?) as an?\b"
    r"|\ba (?:rich|deep|profound) (?:array|sense|understanding)\b|\bin today's\b|\bever-(?:changing|evolving)\b|\blandscape of\b"
    r"|\bnavigat(?:e|es|ing) the\b|\bsheds? light\b|\bpaves? the way\b|\bat its core\b|^(?:overall|ultimately),"
    r"|, (?:highlighting|emphasizing|reflecting|ensuring|signaling|demonstrating)\b|—", re.I | re.M)

REWRITE_ASK = ("Rewrite this text so it reads more clearly, but keep the writer's own voice, tone and word choices wherever they work. "
               "Keep every fact, number, name and quote, and keep it about the same length. Reply with only the rewritten text.\n\nText:\n{}")

# Settings each model's card asks for, and the same single try for all.
MODELS = {
    "smaug": {
        "kind": "gguf", "path": "data/models/Smaug-Humanizer-Q4_K_M.gguf",
        "user": "Rewrite the AI-written text below so that it reads as if a person wrote it, in a person's own voice, wording and rhythm.\n\n"
                "Keep every fact, number, name and quote. Keep the structure and the language of the text. Output only the rewritten text.\n\nText:\n{}",
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "stop": ["<end_of_turn>", "<end_of-turn>", "<end-of-turn>"], "seed": 13},
    },
    "gohumanize": {
        "kind": "gguf", "path": "data/baselines/gohumanize-open-humanizer-Q4_K_M.gguf",
        "system": "Rewrite the following text so that it reads as if a person wrote it: varied sentence length, concrete wording, "
                  "natural rhythm, no filler transitions. Keep the meaning, the facts and the order of ideas. Return only the rewritten text.",
        "sampling": {"temperature": 0.9, "top_p": 0.9, "seed": 13},
    },
    "nitpicky-reword-1": {"kind": "gguf", "path": "data/models/nitpicky-1.7b-reword-1.Q8_0.gguf", "format": "reword"},
    # Untrained instruction-tuned candidates to fine-tune from, with the same instruction and Qwen's non-thinking settings.
    **{name: {"kind": "gguf", "path": path, "user": REWRITE_ASK, "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 13}}
       for name, path in [("qwen3-1.7b", "data/baselines/Qwen3-1.7B-Q8_0.gguf"), ("qwen3.5-2b", "data/baselines/Qwen3.5-2B-Q8_0.gguf")]},
}
# The same model with up to two retries when a rewrite fails a check. Its first try is qwen3-1.7b's, copied in by --model.
MODELS["qwen3-1.7b-retry2"] = {**MODELS["qwen3-1.7b"], "retries": 2}
# RW7: a large general instruct model as a rewriter (and a possible teacher), with the same instruction as untrained Qwen3-1.7B.
MODELS["gemma4-26b-a4b"] = {"kind": "gguf", "path": "data/models/gemma-4-26B-A4B-gguf/gemma-4-26B_q4_0-it.gguf", "user": REWRITE_ASK,
                            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 13}}
# The default rewriter student (Qwen3-1.7B + LoRA, distilled from Smaug), merged and exported Q8_0; greedy, raw prompt.
MODELS["nitpicky-rewriter-1.7b"] = {"kind": "gguf", "path": "data/models/nitpicky-rewriter-1.7b.Q8_0.gguf", "format": "voice-rewrite"}
# RW3 quality option: the Qwen3.5-4B student (11,666 pairs), merged and exported Q4_K_M; same prompt and decoding as the 1.7B.
MODELS["nitpicky-rewriter-4b"] = {"kind": "gguf", "path": "data/models/nitpicky-rewriter-4b.Q4_K_M.gguf", "format": "voice-rewrite"}
# RW5 S2: one retry with Qwen's non-thinking sampling when the first (greedy) try fails a check; its first try is the greedy run's.
MODELS["nitpicky-rewriter-1.7b-retry1"] = {**MODELS["nitpicky-rewriter-1.7b"], "retries": 1, "keep_unless_pass": True,
                                           "retry_sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 13}}
MODELS["nitpicky-rewriter-4b-retry1"] = {**MODELS["nitpicky-rewriter-4b"], **{k: MODELS["nitpicky-rewriter-1.7b-retry1"][k] for k in ("retries", "keep_unless_pass", "retry_sampling")}}
# A firmer ask, since a quarter of the first model's rewrites barely changed anything. It names the writer's voice and
# forbids new information instead of asking for polish, so it shouldn't pull toward AI tone.
FIRM_ASK = ("Rewrite this text in different words so it reads more clearly and naturally, in the writer's own voice and tone. "
            "Change the wording and sentence structure where that helps, but don't add or remove any information. "
            "Keep every fact, number, name and quote, and keep it about the same length. Reply with only the rewritten text.\n\nText:\n{}")
MODELS["qwen3-1.7b-firm"] = {**MODELS["qwen3-1.7b"], "user": FIRM_ASK}
MODELS["qwen3-1.7b-firm-retry2"] = {**MODELS["qwen3-1.7b-firm"], "retries": 2}


def passes(src, out):
    """The checks a product can run on a rewrite before showing it: it really rewrote, kept the facts and negations, added no AI tone."""
    changed = Levenshtein.distance(src.split(), out.split()) / max(len(src.split()), 1)
    return (changed >= NEARLY_UNCHANGED and not problems(src, out) and not negation_changed(src, out) and not added_tells(src, out)
            and len(AI_PATTERNS.findall(out)) <= len(AI_PATTERNS.findall(src)) and not added_style_tells(src, out))


_EXTRA_TELLS = [l.strip() for l in (Path(__file__).parents[1] / "shared" / "ai_tells_rewrite.txt").read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")]
HEDGES = ["perhaps", "somewhat", "arguably", "it could be argued", "to some extent", "seemingly", "presumably"]  # RW6.1
_STYLE_RE = re.compile(r"(?<![\w'-])(?:" + "|".join(re.escape(w).replace(r"\ ", r"[\s-]+") for w in sorted(set(_EXTRA_TELLS + HEDGES), key=len, reverse=True))
                       + r")(?![\w'-])", re.I)
_ADDED_PUNCT = re.compile(r";|(?<!\d):(?!\d)")  # a colon between digits is a time or a score, not a style choice


def added_style_tells(src, out):
    """RW6.1: what the rewrite has more of than the original: the thread's AI words, hedges, semicolons and colons."""
    count = lambda t: Counter(m.lower() for m in _STYLE_RE.findall(t)) + Counter(_ADDED_PUNCT.findall(t))
    return sorted((count(out) - count(src)).elements())


def chosen(src, first, retry):
    """RW5 S2: what the extension shows after one retry: the retry if it passes the checks it can run itself, else the first try."""
    return retry if passes(src, retry) else first


def score(rows, outputs, vocab):
    """Shares of the passages, overall and for each source."""
    checked = []
    for row, out in zip(rows, outputs):
        src = row["text"]
        changed = Levenshtein.distance(src.split(), out.split()) / max(len(src.split()), 1)
        known = vocab | set(LOWER_WORD.findall(src.lower()))
        checked.append({
            "source": row["source"], "problems": problems(src, out), "changed": changed, "tells": added_tells(src, out),
            "patterns": len(AI_PATTERNS.findall(out)) > len(AI_PATTERNS.findall(src)),
            "negation_changed": negation_changed(src, out), "style_tells": added_style_tells(src, out),
            "new_unknown_words": [w for w in LOWER_WORD.findall(out) if w not in known],
        })

    def summary(items):
        share = lambda test: sum(bool(test(c)) for c in items) / max(len(items), 1)
        rewrote = lambda c: c["changed"] >= NEARLY_UNCHANGED
        return {
            "passages": len(items),
            # The headline: it really rewrote, passed every check, and sounds no more like AI than the writer did.
            "usable": share(lambda c: rewrote(c) and not c["problems"] and not c["tells"] and not c["patterns"] and not c["style_tells"]),
            "adds_style_tells": share(lambda c: c["style_tells"]),  # RW6.1
            "passes_checks": share(lambda c: not c["problems"]),
            "nearly_unchanged": share(lambda c: not rewrote(c)),
            "mean_words_changed": sum(c["changed"] for c in items) / max(len(items), 1),
            "adds_ai_tells": share(lambda c: c["tells"]),
            "adds_ai_patterns": share(lambda c: c["patterns"]),
            "negation_changed": share(lambda c: c["negation_changed"]),
            "adds_unknown_words": share(lambda c: c["new_unknown_words"]),
            "problems": {kind: n / max(len(items), 1) for kind, n in Counter(p for c in items for p in c["problems"]).most_common()},
        }

    return {**summary(checked), "by_source": {s: summary([c for c in checked if c["source"] == s]) for s in sorted({c["source"] for c in checked})},
            "ai_tells_added": dict(Counter(t for c in checked for t in c["tells"]).most_common()),
            "unknown_words_added": dict(Counter(w for c in checked for w in c["new_unknown_words"]).most_common(50))}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rewrite", description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--limit", type=int, help="print the first N results and stop, without scoring")
    ap.add_argument("--detector", help="also report the average change in this AI detector's score")
    ap.add_argument("--ai-label")
    ap.add_argument("--passages", choices=("test", "dev"), default="test", help="dev: the 400 RW2 dev passages (RW5 decisions)")
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in (TEST_SET if args.passages == "test" else DEV_SET).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("split", "dev") == "dev"] if args.passages == "dev" else rows
    tag = args.model + (".dev" if args.passages == "dev" else "")
    cfg = MODELS[args.model]
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    progress = runs / f"{tag}.rewrite.progress.jsonl"
    done = {}
    if progress.exists() and not args.limit:
        done = {r["i"]: r for r in map(json.loads, progress.read_text(encoding="utf-8").splitlines())}
    wanted = range(args.limit) if args.limit else range(len(rows))
    pending = [(i, rows[i]["text"]) for i in wanted if i not in done]

    if args.limit:
        for i, out, seconds in gguf_outputs(cfg, pending):
            print(f"[{seconds:.1f}s]\n  IN : {rows[i]['text']}\n  OUT: {out}")
        return
    if pending:
        with open(progress, "a", encoding="utf-8", newline="\n") as f:
            for i, out, seconds in gguf_outputs(cfg, pending):
                done[i] = {"i": i, "out": out.strip(), "s": seconds}
                f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
                f.flush()
                if len(done) % 20 == 0:
                    print(f"{args.model}: {len(done)}/{len(rows)}", flush=True)

    # Retries, as the product would do them: a rewrite that fails a check is asked for again with a new seed, up to cfg["retries"]
    # more times, and every try's time counts. Each try is saved, so a stopped run resumes.
    for attempt in range(1, cfg.get("retries", 0) + 1):
        failed = [(i, rows[i]["text"]) for i in range(len(rows)) if not passes(rows[i]["text"], done[i]["out"])]
        tries = runs / f"{tag}.rewrite.try{attempt}.jsonl"
        redone = {r["i"]: r for r in map(json.loads, tries.read_text(encoding="utf-8").splitlines())} if tries.exists() else {}
        todo = [(i, t) for i, t in failed if i not in redone]
        print(f"{args.model}: try {attempt + 1} for {len(failed)} passages that failed a check", flush=True)
        if todo:
            base = cfg.get("retry_sampling", cfg.get("sampling", {}))  # a greedy model needs sampling to answer differently
            again = {**cfg, "sampling": {**base, "seed": base.get("seed", 13) + attempt}}
            with open(tries, "a", encoding="utf-8", newline="\n") as f:
                for i, out, seconds in gguf_outputs(again, todo):
                    redone[i] = {"i": i, "out": out.strip(), "s": seconds}
                    f.write(json.dumps(redone[i], ensure_ascii=False) + "\n")
                    f.flush()
        for i, src in failed:
            out = chosen(src, done[i]["out"], redone[i]["out"]) if cfg.get("keep_unless_pass") else redone[i]["out"]
            done[i] = {"i": i, "out": out, "s": done[i]["s"] + redone[i]["s"], "tries": done[i].get("tries", 1) + 1}

    outputs = [done[i]["out"] for i in range(len(rows))]
    # What a user would see, retries merged (the progress file keeps only first tries): rw1 scores this when it exists.
    (runs / f"{tag}.rewrite.final.jsonl").write_text("".join(json.dumps(done[i], ensure_ascii=False) + "\n" for i in range(len(rows))),
                                                     encoding="utf-8", newline="\n")
    report = {"model": args.model, "path": cfg["path"],
              **score(rows, outputs, set(VOCAB.read_text(encoding="utf-8").split()))}
    words = sum(len(r["text"].split()) for r in rows)
    # Four ran at once, so this is how long one took while sharing the CPU, not a writer's wait on an idle laptop.
    report["seconds_per_100_words_sharing_cpu"] = sum(r["s"] for r in done.values()) / words * 100
    if args.detector:
        # Averages only. Every source here is human text, so an output near mean_source is what we want.
        report["ai_detector"] = detector_shift([r["text"] for r in rows], outputs, args.detector, args.ai_label)
    (runs / f"{tag}.rewrite.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_source", "unknown_words_added")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
