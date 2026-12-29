"""MODEL_CARD.md "All models, same tests": every model on every test, run the same way.

Ours as shipped (the release engine's CLI on the shipped folders, run-on suggestions off as on BEA dev, the spelling-dialect fix off as in every
benchmark score): light, standard, thorough, 12b (the 12B's answers served from saved runs or from the GPU run, through the app's careful op).
The others as their authors ship them, raw output, no Nitpicky filters: gector-2024, gector-deberta-large, gector-roberta-large,
gector-xlnet-large (gotutiyan's port, its README settings), gec-t5-large-clang8, coedit-large (baselines.py).

Sealed sets (cweb-test, gmeg-wiki, the blind test v5): outputs are written first, a system is scored once (runs/all.<system>.<bench>.json,
runs/blind-data5.all-<system>.done refuse a second scoring), and only totals are printed.

uv run --no-sync python -m nitpicky_eval.all_models ours <light|standard|thorough|12b> <bench> [<bench> ...]   (benches: conll14 voice casual cweb-test gmeg-wiki)
uv run --no-sync python -m nitpicky_eval.all_models harvest <bench|blind> ...      (the sentences the engine asks the 12B about -> data/allmodels/12b-prompts.jsonl)
uv run --no-sync python -m nitpicky_eval.all_models import12b <outputs.jsonl>      (the GPU run's answers -> data/allmodels/12b-answers.json)
uv run --no-sync python -m nitpicky_eval.all_models blind <system> ...             (ours or others; one scoring each)
uv run --no-sync python -m nitpicky_eval.all_models bare check|score <light-model|standard-model|thorough-model|12b-model> ...  (our main models alone on the sealed sets and the blind test; one scoring each)
uv run --no-sync python -m nitpicky_eval.all_models others <model> <bench> ...      (raw scores of the others' existing runs, the same changed-share rule)
uv run --no-sync python -m nitpicky_eval.all_models table
uv run --no-sync python -m nitpicky_eval.all_models speed          (seconds a sentence of the other models: 100 CoNLL-2014 sentences, 4 threads, one at a time -> runs/all-models-speed.json)
uv run --no-sync python -m nitpicky_eval.all_models card           (rewrites the table between the markers in MODEL_CARD.md from runs/all-models-table.json; a cell with no result yet says "running")
uv run --no-sync python -m nitpicky_eval.all_models rerun-ours      (ONE command for our four rows after an engine change: archives the earlier outputs, runs light, standard, thorough and 12b
        on conll14 voice casual cweb-test gmeg-wiki and the blind test v5, prints the totals; 12b needs data/allmodels/12b-answers.json (harvest, the GPU machine, import12b) for the sealed sets)

Our rows were run once before the meaning-change guards: conll14/voice/casual only (never a sealed set), kept in runs/pre-guard-2026-12-12/.
Older rows are in runs/engine-2026-12-15/.
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path

from .__main__ import main as evaluate
from .__main__ import read_lines
from .baselines import BENCHMARKS

DATA = Path("data/allmodels")
BLIND = "real-examples/data5.json"
OURS = ("light", "standard", "thorough", "12b")
# Our four main models on their own (our decision: a whole app beside bare models isn't a fair row): raw output with the same settings as the
# other GECToR taggers, no filters, spelling, rules, heads or second tagger. Row -> the run it reads (runs/<run>.<bench>.json, made by baselines.py).
# The 12B's is its saved greedy run. On the sealed sets and the blind test each is its own system, scored once by `bare`.
BARE = {"light-model": "light-main-int8", "standard-model": "gector-ft-debertabase-se2-e1", "thorough-model": "gector-ft-debertalarge-g22-e1", "12b-model": "llm-probe-gemma4-12b"}
# The shipped files of the three taggers (the training folders are archived); `bare` first checks that they repeat the saved CoNLL-2014 run.
BARE_FILES = {"light-model": ("light-lre1-ship", "model.int8-heads.onnx"), "standard-model": ("se2-heads", "model.onnx"), "thorough-model": ("large-g22", "model.onnx")}
OTHERS = ("gector-2024", "gector-deberta-large", "gector-roberta-large", "gector-xlnet-large", "gec-t5-large-clang8", "coedit-large")
SETS = ("conll14", "bea19-dev", "cweb-test", "gmeg-wiki", "voice", "casual")
SEALED = ("cweb-test", "gmeg-wiki")


def inputs(bench):
    """The one input file every system's run of this set read (identical across models, checked)."""
    return read_lines(Path(f"runs/gector-2024.{bench}.input.txt"))


def one_line(outs):
    return [" ".join(o.split()) for o in outs]


def changed_share(src, outs):
    """% of sentences a system changed, spacing alone and added commas alone not counted (the same rule for every row, ours included)."""
    from .voice import only_added_commas
    flat = lambda s: "".join(s.split())
    return 100 * sum(flat(o) != flat(s) and not only_added_commas(s.split(), o.split()) for s, o in zip(src, outs)) / len(src)


def ours_outputs(tier, name, texts, answers=None):
    from .light_bea_test import app_run
    from .port_compare import light2_run, scoring_rules
    scoring_rules()  # the spelling-dialect fix off, as every benchmark score is made
    if tier == "light":
        light2_run("light", [name], texts_of=lambda n: texts, variant="light-ship")
        return json.loads(Path(f"runs/port-light2.light-ship.{name}.json").read_text(encoding="utf-8"))["noflags"]
    return app_run(tier, name, texts, workers=2 if tier == "thorough" else 4, answers=answers)


def twelve_answers(path=DATA / "12b-answers.json"):
    """The GPU run's answers by sentence, cleaned as max.py correct() does (first line, whitespace collapsed, the sentence when empty)."""
    from .light_bea_test import Answers
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return Answers({s: " ".join(a.strip().split("\n")[0].split()) or s for s, a in rows.items()})


def score_bench(system, bench, outs):
    """ERRANT through the same pipeline the others' runs used (nitpicky_eval --ref gold --hyp output --input input); a sealed set once per system."""
    report_path = Path(f"runs/all.{system}.{bench}.json")
    src = inputs(bench)
    outs = one_line(outs)
    assert len(outs) == len(src), (system, bench, len(outs), len(src))
    hyp, inp = Path(f"runs/all.{system}.{bench}.txt"), Path(f"runs/all.{system}.{bench}.input.txt")
    if bench in SEALED and report_path.exists():
        print(f"{system} {bench}: already scored once ({report_path}); not scoring again")
        return json.loads(report_path.read_text(encoding="utf-8"))
    hyp.write_text("\n".join(outs) + "\n", encoding="utf-8", newline="\n")
    inp.write_text("\n".join(src) + "\n", encoding="utf-8", newline="\n")
    with contextlib.redirect_stdout(io.StringIO()):
        report = evaluate(["--ref", BENCHMARKS[bench], "--hyp", str(hyp), "--input", str(inp), "--out", str(report_path)])
    report["changed_share"] = changed_share(src, outs)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    c = report["correction"]
    print(f"{system} {bench}: F0.5 {100 * c['f0.5']:.2f} (P {100 * c['precision']:.2f}, R {100 * c['recall']:.2f}), changed {report['changed_share']:.2f}% of {len(src)}", flush=True)
    return report


def ours(tier, benches):
    answers = twelve_answers() if tier == "12b" and any(b in SEALED for b in benches) else None
    for bench in benches:
        texts = inputs(bench)
        # the 12B's saved runs cover conll14, voice, casual line by line; the sets with none are answered sentence by sentence from the GPU run
        outs = ours_outputs(tier, bench, texts, answers if (tier == "12b" and bench in SEALED) else None)
        score_bench(tier, bench, outs)


def blind_items():
    return json.loads(Path(BLIND).read_text(encoding="utf-8"))["items"]


def harvest(benches):
    """Pass 1 for the 12B: the real engine, every question answered with the sentence itself; the sentences asked are the GPU run's inputs."""
    from .light_bea_test import app_run
    from .port_compare import scoring_rules
    scoring_rules()
    DATA.mkdir(parents=True, exist_ok=True)
    asked = {}
    for bench in benches:
        if bench in SEALED:  # a benchmark line is one question, as the 12B's saved BEA runs were made (Answers.get maps a split line back)
            asked[bench] = list(dict.fromkeys(inputs(bench)))
            print(bench, len(asked[bench]), "lines", flush=True)
            continue
        texts = [it["text"] for it in blind_items()] if bench == "blind" else inputs(bench)
        app_run("12b", f"harvest-{bench}", texts, answers={})
        asked[bench] = list(dict.fromkeys(app_run.asked))
        print(bench, len(texts), "texts,", len(asked[bench]), "sentences asked", flush=True)
    path = DATA / "12b-prompts.jsonl"
    seen = set(json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for bench, sentences in asked.items():
            for s in sentences:
                if s not in seen:
                    seen.add(s)
                    f.write(json.dumps({"benchmark": "allmodels", "i": len(seen), "text": s}, ensure_ascii=False) + "\n")
    print(len(seen), "distinct sentences in", path)


def import12b(path):
    prompts = {}
    for line in (DATA / "12b-prompts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        prompts[r["i"]] = r["text"]
    answers = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        answers[prompts[r["i"]]] = r["out"]
    assert len(answers) == len(prompts), (len(answers), len(prompts))
    (DATA / "12b-answers.json").write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
    print(len(answers), "answers")


# ---------------------------------------------------------------- the blind test v5 (sealed: totals only)

SPLIT = re.compile(r"(?<=[.?!])\s+(?=[A-Z\"])")


def raw_other(model, sentences):
    """The model's own corrections of each sentence, nothing filtered; text it leaves unchanged comes back exactly as given."""
    from .baselines import MODELS, detok, gector_outputs, t5_outputs
    from .blind import respace
    from .grammar import tokenize
    cfg, pending = MODELS[model], list(enumerate(sentences))
    if cfg["kind"] == "t5":
        got = {i: out for i, out, _ in t5_outputs(cfg, pending)}
        return [got[i] if " ".join(got[i].split()) != " ".join(s.split()) else s for i, s in pending]
    toks = [tokenize(s) for s in sentences]
    got = {i: out for i, out, _ in gector_outputs(cfg, None, pending, tokens=toks)}
    return [s if "".join(got[i].split()) == "".join(s.split()) or got[i].split() == t.split() else respace(s, got[i]) for (i, s), t in zip(pending, toks)]


def bare_outputs(system, texts, answers=None):
    """One of our main models alone: its raw answer to each text, the settings of its other model-only runs (baselines.py)."""
    if system == "12b-model":
        missing = sum(answers.get(t) is None for t in texts)
        assert not missing, f"{missing} of {len(texts)} sentences have no saved 12B answer"
        return [answers.get(t) for t in texts]
    from .baselines import MODELS, tagger_outputs
    folder, file = BARE_FILES[system]
    cfg = {**MODELS[BARE[system]], "path": f"data/onnx/{folder}", "onnx": f"data/onnx/{folder}/{file}"}
    return [out for _, out, _ in tagger_outputs(cfg, list(enumerate(texts)))]


def bare(mode, systems):
    for system in systems:
        if mode == "check":
            n, run = 300, BARE[system]
            saved = one_line(read_lines(Path(f"runs/{run}.conll14.txt")))[:n]
            got = one_line(bare_outputs(system, inputs("conll14")[:n]))
            print(f"{system}: {sum(a == b for a, b in zip(got, saved))} of {n} CoNLL-2014 answers the same as the saved run", flush=True)
            continue
        for bench in SEALED:
            if not Path(f"runs/all.{system}.{bench}.json").exists():
                score_bench(system, bench, bare_outputs(system, inputs(bench), twelve_answers() if system == "12b-model" else None))
        blind([system])


def blind(systems):
    import hashlib
    from . import v5_rates
    s2 = v5_rates.load_score2()
    items = blind_items()
    for system in systems:
        done = Path(f"runs/blind-data5.all-{system}.done")
        if done.exists():
            print(f"{system}: the blind test v5 was scored once already ({done}); not again")
            continue
        out_path = Path(f"runs/blind-data5.all-{system}.txt")
        texts = [it["text"] for it in items]
        if system in OURS:
            answers = twelve_answers() if system == "12b" else None
            outs = ours_outputs(system, "blind-v5", texts, answers)
        else:
            parts = [SPLIT.split(t) for t in texts]
            flat = [s for p in parts for s in p]
            raw = bare_outputs(system, flat, twelve_answers() if system == "12b-model" else None) if system in BARE else raw_other(system, flat)
            got, k, outs = raw, 0, []
            for p in parts:
                outs.append(" ".join(got[k:k + len(p)]))
                k += len(p)
        outs = one_line(outs)
        out_path.write_text("\n".join(outs) + "\n", encoding="utf-8", newline="\n")
        by_id = s2.load_outputs(str(out_path), items)
        rows = v5_rates.per_item(s2, items, [by_id[it["id"]] for it in items])
        pct, hit, extra, changed = v5_rates.rates(rows)
        result = {"score": pct, "editor_fix": hit, "extra_edits": extra, "correct_changed": changed, "items": len(items)}
        Path(f"runs/blind-data5.all-{system}.result.json").write_text(json.dumps(result), encoding="utf-8")
        done.write_text(f"{hashlib.sha256(Path(BLIND).read_bytes()).hexdigest()} {BLIND}\n", encoding="utf-8")
        print(f"{system}: blind v5 score {pct:.1f}% | editor's fix made {hit:.1f}% | extra edits {extra:.1f}% | correct changed {changed:.1f}%", flush=True)


def others(model, benches):
    """The existing raw run of an other model on a set, scored again only as the changed-share rule needs (no new model run, no new ERRANT score)."""
    for bench in benches:
        src, outs = inputs(bench), read_lines(Path(f"runs/{model}.{bench}.txt"))
        print(model, bench, f"{changed_share(src, outs):.2f}% changed")


def rerun_ours():
    """Archive every earlier output of our rows, then run all four rows on every set. A sealed set is scored once per system, and the release's engine is a new one
    Once the archive holds the rows, a second rerun is refused."""
    import shutil
    old = Path("runs/engine-2026-12-15")
    if old.exists():
        raise SystemExit(f"{old} exists: the release engine's rerun was started already, and a sealed set is scored once per system")
    old.mkdir()
    benches = (*SETS, "blind-v5")
    for tier in OURS:
        names = [f"runs/all.{tier}.*", *[f"runs/built-{tier}.{b}.*.json" for b in benches], *[f"runs/blind-data5.all-{tier}.*"]]
        names += [f"runs/port-light2.light-ship.{b}.json" for b in benches] if tier == "light" else []
        for pattern in names:
            for f in Path(".").glob(pattern):
                shutil.move(str(f), old / f.name)
    for tier in OURS:
        ours(tier, [b for b in SETS if tier != "12b" or b not in SEALED or (DATA / "12b-answers.json").exists()])
    blind([t for t in OURS if t != "12b" or (DATA / "12b-answers.json").exists()])
    table()


def speed():
    """Seconds a sentence, the first 100 CoNLL-2014 sentences, torch on 4 threads, model load not counted; the CPU load before each reading is recorded."""
    import psutil
    import torch
    from .baselines import MODELS, gector_outputs, t5_outputs
    torch.set_num_threads(4)
    pending = list(enumerate(inputs("conll14")[:100]))
    out = {}
    for m in OTHERS:
        cfg, load = MODELS[m], psutil.cpu_percent(interval=5)
        stream = t5_outputs(cfg, pending) if cfg["kind"] == "t5" else gector_outputs(cfg, None, pending, tokens=[t for _, t in pending])
        sec = sum(x for _, _, x in stream) / len(pending)  # both yield each sentence's share of its batch's time, model load not included
        out[m] = {"seconds_per_sentence": round(sec, 3), "cpu_load_before": load}
        print(m, out[m], flush=True)
    Path("runs/all-models-speed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


LABELS = {"light": "Nitpicky Light, whole app", "standard": "Nitpicky Standard, whole app", "thorough": "Nitpicky Thorough, whole app", "12b": "Nitpicky 12B, whole app (desktop only)",
          "light-model": "Nitpicky Light, model only", "standard-model": "Nitpicky Standard, model only", "thorough-model": "Nitpicky Thorough, model only",
          "12b-model": "Nitpicky 12B, model only",
          "gector-2024": "GECToR-2024 (RoBERTa-large)", "gector-deberta-large": "GECToR DeBERTa-large (gotutiyan)", "gector-roberta-large": "GECToR RoBERTa-large (gotutiyan)",
          "gector-xlnet-large": "GECToR XLNet-large (gotutiyan)", "gec-t5-large-clang8": "T5-large, cLang-8 (gotutiyan)", "coedit-large": "CoEdIT-large"}
DOWNLOAD = {"light": "349 MB", "standard": "1.1 GB", "thorough": "1.9 GB", "12b": "7.4 GB (Q4_K_M)", "gector-2024": "1.4 GB", "gector-deberta-large": "1.6 GB",
            "gector-roberta-large": "1.4 GB", "gector-xlnet-large": "1.4 GB", "gec-t5-large-clang8": "3.0 GB", "coedit-large": "3.1 GB"}
OURS_SPEED = {"light": "0.07", "standard": "0.19", "thorough": "0.27", "12b": "1.86 (earlier figure)"}


def card_tables():
    """The three markdown tables from runs/all-models-table.json (run `table` first), codabench scores from eval_sets/all_models_codabench.json, speed from runs/all-models-speed.json."""
    t = json.loads(Path("runs/all-models-table.json").read_text(encoding="utf-8"))
    cb = json.loads(Path("eval_sets/all_models_codabench.json").read_text(encoding="utf-8"))
    sp = json.loads(Path("runs/all-models-speed.json").read_text(encoding="utf-8")) if Path("runs/all-models-speed.json").exists() else {}

    def cell(m, bench, key, fmt="{:.1f}", pending="running"):
        v = t.get(m, {}).get(bench)
        return fmt.format(v[key]) if v else pending

    def prf(m, bench):
        v = t.get(m, {}).get(bench)
        return f"{v['f']:.1f} ({v['p']:.1f}, {v['r']:.1f})" if v else "not run" if m in BARE else "running"

    def bea(m):
        v = cb.get(m)
        return f"{v['f']:.1f} ({v['p']:.1f}, {v['r']:.1f})" if v else ("zip ready, pending upload" if Path(f"runs/{m}-built.bea19-test.zip" if m in OURS else f"runs/{BARE.get(m, m)}.raw.bea19-test.zip").exists() else "running")

    def blind(m, key):
        v = t.get(m, {}).get("blind")
        return f"{v[key]:.1f}" if v else "not run" if m in BARE else "running"

    order = [*BARE, *OTHERS, *OURS]
    a = ["| Model | BEA-2019 test, Codabench F0.5 (P, R) | CoNLL-2014 F0.5 | CoNLL-2014, correct sentences changed % (of 136) | BEA-2019 dev F0.5 | BEA-2019 dev, correct sentences changed % (of 1,528) |", "|---|---|---|---|---|---|"]
    b = ["| Model | Blind v5, editor's fix made % | Blind v5, correct sentences changed % | Blind v5 score % | CWEB test F0.5 (P, R) | GMEG test F0.5 (P, R) | Fiction sentences changed % | Casual sentences changed % |", "|---|---|---|---|---|---|---|---|"]
    c = ["| Model | Download | Seconds a sentence |", "|---|---|---|"]
    for m in order:
        n = LABELS[m]
        a.append(f"| {n} | {bea(m)} | {cell(m, 'conll14', 'f')} | {cell(m, 'conll14', 'clean_changed')} | {cell(m, 'bea19-dev', 'f')} | {cell(m, 'bea19-dev', 'clean_changed')} |")
        b.append(f"| {n} | {blind(m, 'editor_fix')} | {blind(m, 'correct_changed')} | {blind(m, 'score')} | {prf(m, 'cweb-test')} | {prf(m, 'gmeg-wiki')} | {cell(m, 'voice', 'changed')} | {cell(m, 'casual', 'changed')} |")
        if m in BARE:
            continue  # nobody downloads the bare model, and its speed wasn't measured
        c.append(f"| {n} | {DOWNLOAD[m]} | {OURS_SPEED[m] if m in OURS else (sp.get(m, {}).get('seconds_per_sentence', 'running'))} |")
    return "\n\n".join("\n".join(x) for x in (a, b, c))


def card():
    start, end = "<!-- all-models-table:start -->", "<!-- all-models-table:end -->"
    path = Path("docs/MODEL_CARD.md")
    text = path.read_text(encoding="utf-8")
    a, b = text.index(start) + len(start), text.index(end)
    path.write_text(text[:a] + "\n\n" + card_tables() + "\n\n" + text[b:], encoding="utf-8", newline="\n")
    print("MODEL_CARD.md table rewritten")


def table():
    rows = {}
    for system in (*OURS, *BARE, *OTHERS):
        row = rows[system] = {}
        run = BARE.get(system, system)
        for bench in SETS:
            own = system in OURS or (system in BARE and bench in SEALED)
            p = Path(f"runs/all.{system}.{bench}.json") if own else Path(f"runs/{run}.{bench}.json")
            if not p.exists():
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            src = inputs(bench)
            c = r["correction"]
            v = r["voice"]  # public counterpart of the blind test's "correct sentences changed": the sentences the annotators left unchanged (n), the share changed at all
            row[bench] = {"clean_n": v["clean_sentences"], "clean_changed": 100 * v["clean_sentences_touched"], "f": 100 * c["f0.5"], "p": 100 * c["precision"], "r": 100 * c["recall"],
                          "changed": r.get("changed_share") if own else changed_share(src, read_lines(Path(f"runs/{run}.{bench}.txt")))}
        b = Path(f"runs/blind-data5.all-{system}.result.json")
        if b.exists():
            row["blind"] = json.loads(b.read_text(encoding="utf-8"))
    Path("runs/all-models-table.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "ours":
        ours(args[0], args[1:])
    elif cmd == "harvest":
        harvest(args)
    elif cmd == "import12b":
        import12b(args[0])
    elif cmd == "blind":
        blind(args)
    elif cmd == "bare":
        bare(args[0], args[1:])
    elif cmd == "others":
        others(args[0], args[1:])
    elif cmd == "rerun-ours":
        rerun_ours()
    elif cmd == "speed":
        speed()
    elif cmd == "card":
        card()
    elif cmd == "table":
        table()
    else:
        raise SystemExit(__doc__)
