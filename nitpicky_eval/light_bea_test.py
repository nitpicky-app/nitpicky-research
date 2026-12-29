"""A BEA-2019 test submission for Light as built: the release CLI's browser tier on data/onnx/light-lre1-ship (port_compare.light2_run, arm
"light-ship" since the Light adoption; the run that gives the card's Light column), run-on suggestions left out as on BEA dev, each output's edits put back into the test line's own tokens
(tier_bea_test.transplant), an unchanged sentence returned exactly as given. Milestone check only, never tuning; the zip is uploaded by hand.

--dev: the same conversion on BEA dev (Light's cached dev run), scored the official way (ERRANT parallel_to_m2 + compare_m2, as Codabench),
next to the card's 55.43. Run it first: if the official path is lower, the conversion costs points.

uv run --no-sync python -m nitpicky_eval.light_bea_test --dev
uv run --no-sync python -m nitpicky_eval.light_bea_test

--tier standard | thorough: the desktop app's Standard or Thorough as built instead, the release CLI on the app's own model folder
(APP: the shipped fp16 SE2 + heads + spelling + MLM/detector + gap; Thorough adds large/), run-on flags left out as
in port_compare.ship_noflags. Writes runs/<tier>-built.bea19-test.zip; with --dev it prints the official BEA dev score.
--tier 12b: the desktop's 12B as built (the CLI's `careful` op: the 12B's answers through the voice filters, Standard's spelling layer, MLM, CAP1)
on the same folder, the 12B's answers served from its saved run (runs/llm-probe-gemma4-12b.<bench>.progress.jsonl) by test_voice12b_parity's
llama-server stand-in. The 12B never runs.
--tier 12b --answers <outputs.jsonl>: another 12B's saved answers instead (the clean 12B: data/job-llm/out-clean12b-beatest), made from
data/job-llm/inputs-clean-beatest.jsonl. Writes runs/12b-clean-built.bea19-test.zip.
"""
import json
import sys
import zipfile
from pathlib import Path

from .baselines import detok
from .port_compare import light2_run, scoring_rules
from .tier_bea_test import DEV_M2, TEST, official, transplant


def lines_of(bench):
    if bench == "bea19-dev":
        return [b.split("\n")[0][2:] for b in Path(DEV_M2).read_text(encoding="utf-8").strip().split("\n\n")]
    lines = Path(TEST).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and not lines[-1] else lines


# What the apps download (extension/tools/model_downloads.py --stage), Thorough's file in large/.
APP = Path("data/release-2026-12-28/app/standard")


class Answers(dict):
    """The 12B's saved answers by whole line. The app sends a sentence at a time, so a line it splits has no answer of its own: such a
    sentence gets the line answer's edits that fall inside it (span_edits of the line against its answer), the rest of the line left out."""

    def get(self, sentence, default=None):
        if sentence in self:
            return self[sentence]
        from nitpicky_model.edits import apply_edits, span_edits
        for line, answer in self.items():
            at = line.find(sentence)
            if at < 0:
                continue
            end = at + len(sentence)
            inside = [{**e, "start": e["start"] - at, "end": e["end"] - at} for e in span_edits(line, answer) if at <= e["start"] and e["end"] <= end]
            return apply_edits(sentence, inside)
        return default


def saved_answers(path, inputs="data/job-llm/inputs-clean-beatest.jsonl"):
    """{text: answer} from a run's outputs: whole lines and, where the app splits a line, its sentences."""
    texts = {(r["benchmark"], r["i"]): r["text"] for r in map(json.loads, open(inputs, encoding="utf-8"))}
    out = {(r["benchmark"], r["i"]): r["out"] for r in map(json.loads, open(path, encoding="utf-8"))}
    assert out.keys() == texts.keys(), "the outputs are not for this inputs file"
    return Answers({t: " ".join(out[k].strip().split("\n")[0].split()) or t for k, t in texts.items()})


def answers_demo():
    a = Answers({"I has a cat. He are big.": "I have a cat. He is big."})
    assert a.get("He are big.") == "He is big." and a.get("I has a cat.") == "I have a cat." and a.get("Other.", "Other.") == "Other."


def app_run(tier, bench, inputs, chunk=300, workers=4, answers=None):
    """The release CLI's Checker on the app's folder (desk tier, thorough, or the 12B's careful op), run-on flags dropped, cached per chunk in
    runs/built-<tier>.<bench>.<k>.json. answers (12b only): an object with .get(sentence, default) standing in for the saved run (all_models.py: the 12B's
    answers to the sentences the engine asks about on sets with no saved run); the sentences asked are left in app_run.asked."""
    import subprocess
    from .everyday import apply
    from .port_compare import RUNON

    def run(k, texts, binary, tmp):
        path = Path(f"runs/built-{tier}.{bench}.{k}.json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        steps, out = tmp / f"{k}.steps.json", tmp / f"{k}.out.json"
        if tier == "12b":
            steps.write_text(json.dumps(texts), encoding="utf-8")
            subprocess.run([str(binary), "careful", str(APP), url, str(steps), str(out)], check=True, timeout=3 * 3600)
        else:
            steps.write_text(json.dumps([{"op": "check", "text": t} for t in texts]), encoding="utf-8")
            subprocess.run([str(binary), "check", str(APP), str(steps), str(out)] + (["thorough"] if tier == "thorough" else []), check=True, timeout=3 * 3600)
        got = [apply(t, [x for x in r["suggestions"] if x["reason"] != RUNON]) for t, r in zip(texts, json.loads(out.read_text(encoding="utf-8")))]
        path.write_text(json.dumps(got), encoding="utf-8")
        return got

    url, server = None, None
    if tier == "12b":
        from nitpicky_model.test_voice12b_parity import stand_in
        if answers is None:
            saved = {r["i"]: r["out"] for r in map(json.loads, Path(f"runs/llm-probe-gemma4-12b.{bench}.progress.jsonl").read_text(encoding="utf-8").splitlines()) if r}
            assert all(i in saved for i in range(len(inputs))), "a line without a saved 12B answer"
            # max.py correct()'s answer line: the first line, whitespace collapsed, the input when empty
            answers = Answers({t: " ".join(saved[i].strip().split("\n")[0].split()) or t for i, t in enumerate(inputs)})
        server, asked = stand_in(answers)
        app_run.asked = asked
        url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        return _run_all(run, inputs, chunk, workers)
    finally:
        if server:
            missed = len(set(asked) - set(inputs))
            print(f"12b stand-in: {len(asked)} prompts, {missed} not a whole line (those came back unchanged)", flush=True)
            server.shutdown()


def _run_all(run, inputs, chunk, workers):
    import shutil
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from nitpicky_model.rust_engine import CLI
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        binary = tmp / "cli.exe"
        shutil.copy(CLI, binary)  # a rebuild elsewhere can't change it mid-run
        parts = [(k, inputs[i:i + chunk]) for k, i in enumerate(range(0, len(inputs), chunk))]
        with ThreadPoolExecutor(workers) as pool:
            return [o for got in pool.map(lambda p: run(p[0], p[1], binary, tmp), parts) for o in got]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    dev = "--dev" in argv
    tier = argv[argv.index("--tier") + 1] if "--tier" in argv else "light"
    assert tier in ("light", "standard", "thorough", "12b"), tier
    bench = "bea19-dev" if dev else "bea19-test"
    lines = lines_of(bench)
    inputs = [detok(s) for s in lines]
    scoring_rules()  # the spelling-dialect fix off, as every benchmark score is made
    if tier == "light":
        light2_run("light", [bench], texts_of=lambda name: inputs, variant="light-ship")
        got = json.loads(Path(f"runs/port-light2.light-ship.{bench}.json").read_text(encoding="utf-8"))["noflags"]
    else:
        answers = saved_answers(argv[argv.index("--answers") + 1]) if "--answers" in argv else None
        got = app_run(tier, f"clean-{bench}" if answers else bench, inputs, workers=2 if tier == "thorough" else 4, answers=answers)  # Thorough holds about 5 GB a process
    assert len(got) == len(lines), (len(got), len(lines))
    final = [line if m.split() == s.split() else transplant(line, m) for line, s, m in zip(lines, inputs, got)]
    changed = sum(a != b for a, b in zip(final, lines))
    if dev:
        print(f"{tier} on BEA dev, official path: {official(lines, final):.4f} ({changed} of {len(final)} changed); the card's built Light score is 55.26")
        return
    out = Path(f"runs/{tier}{'-clean' if '--answers' in argv else ''}-built.bea19-test.txt")
    out.write_text("\n".join(final) + "\n", encoding="utf-8", newline="\n")
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out, arcname=out.name)
    print(f"Wrote {out} and {out.with_suffix('.zip')}: {len(final)} sentences, {changed} changed ({changed / len(final):.1%})")


if __name__ == "__main__":
    main()
