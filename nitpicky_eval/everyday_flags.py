"""Cheap spelling fixes (nitpicky_model.spell.FLAGS) scored alone and as a bundle.

Everyday dev runs on the Python tier as everyday_diagnose reads it (the extension's sentence cut, merge with the
document's counts and the typo guard, the voice filters, the run-on flags); the main and easy taggers' outputs are cached per
sentence in runs/everyday-tags.<half>.json, since no flag changes them. Benchmarks and style use b1's reproduction of the tier.
Knobs: spell's MARGIN, CONTEXT_MARGIN, CONTEXT_WEIGHT, CONTEXT_PAIRS, RELAXED_RATIO, plus flag_min (run-on flags) and
possessive_t (the possessive head), tuned on dev only. Every result goes to runs/everyday-flags.jsonl.

uv run --extra models python -m nitpicky_eval.everyday_flags dev '{"flags": ["lower_guard"], "knobs": {}}'
uv run --extra models python -m nitpicky_eval.everyday_flags bench '{"flags": [...], "knobs": {...}}'
uv run --extra models python -m nitpicky_eval.everyday_flags test '{"flags": [...], "knobs": {...}}'   (once, after adoption)
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from . import easy_merge as em
from .everyday_diagnose import EASY, MAIN, SHIPPED, VERBS, sentences, shift, with_flags

TEST_SHA = "3980fd88e41326e12f190517623678639c327108b80e54b56895f469aa38a78c"
LOG = Path("runs/everyday-flags.jsonl")
STYLE_SETS = ("bea19-dev", "conll14", "voice", "casual")
norm = lambda s: " ".join(s.split())
STOP = re.compile(r"[.!?]\s+$")  # the text before a sentence ends with a stop


LABELS = Path("runs/everyday-labels.json")  # spell.LABEL_CACHE for every half's sentences, so tuning runs skip the model pass


def load_labels():
    from nitpicky_model import spell
    if not spell.LABEL_CACHE and LABELS.exists():
        spell.LABEL_CACHE.update({s: (w, {int(k): {int(i): p for i, p in d.items()} for k, d in f.items()})
                                  for s, (w, f) in json.loads(LABELS.read_text(encoding="utf-8")).items()})
    return len(spell.LABEL_CACHE)


def save_labels(before):
    from nitpicky_model import spell
    if len(spell.LABEL_CACHE) > before and not os.environ.get("EVERYDAY_NO_SAVE"):  # parallel jobs on the GPU machine don't write it
        LABELS.write_text(json.dumps(spell.LABEL_CACHE), encoding="utf-8")


def configure(flags, knobs):
    from nitpicky_model import spell
    spell.FLAGS.update({f: f in flags for f in spell.FLAGS})
    # Every knob at its old value, so a config names exactly what it changes.
    defaults = {"MARGIN": 2.0, "CONTEXT_MARGIN": 2.0, "CONTEXT_WEIGHT": 1.0, "CONTEXT_PAIRS": 0, "RELAXED_RATIO": 3, "CHANNEL_MARGIN": 2.0,
                "FREQ_WEIGHT": 1.0, "LONG_EDITS_AT": 8, "KEEP_GATE": 1.01, "CHANNEL_COMMON_MIN_LEN": 4, "SPELL_FIRST": "all"}
    for k, v in defaults.items():
        setattr(spell, k, knobs.get(k, v))
    spell.CHAT_EXTRA = set(knobs.get("chat_extra", []))  # Slang candidates for flag 8's skip, measured before adding
    channel_file = knobs.get("channel_file", "data/spell_channel.json")
    if spell.FILES["channel"][-1] != channel_file:
        spell.FILES["channel"] = ["spell_channel.json", channel_file]
        spell.channel.cache_clear()
    em.runons().flag_min = knobs.get("flag_min", 0.6)
    em.POSSESSIVE_T.clear()  # the shipped head threshold unless the config names one
    em.POSSESSIVE_T["t"] = knobs.get("possessive_t", em.head_possessive_t())


def prepare(rows, half):
    """Sentences, the taggers' outputs per sentence (cached), and the heads' candidates."""
    from nitpicky_model.edits import apply_edits
    em.WEAK_KINDS["on"] = True
    texts = [r["text"] for r in rows]
    path = Path(f"runs/everyday-tags.{half}.json")
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # The cut needs node (llm-engine.js's splitter); a cache made from the same texts skips it.
    cut = [[tuple(x) for x in t] for t in cached["cut"]] if cached.get("texts") == texts else sentences(texts)
    flat = [s for t in cut for _, s in t]
    if cached.get("flat") != flat or cached.get("texts") != texts:
        from nitpicky_model.tagger import Tagger
        out = lambda tagger: [apply_edits(s, sorted(e, key=lambda x: x["start"])) for s, e in
                              zip(flat, tagger.correct(flat, keep_confidence=SHIPPED[0], min_error_prob=SHIPPED[1]))]
        if cached.get("flat") != flat:
            cached = {"flat": flat, "main": out(Tagger(MAIN, VERBS)), "easy": out(Tagger(EASY, VERBS, max_length=128))}
        cached.update(texts=texts, cut=cut)
        path.write_text(json.dumps(cached), encoding="utf-8")
    return {"texts": texts, "cut": cut, "flat": flat, "main": cached["main"], "easy": cached["easy"], "name": f"everyday-{half}",
            "sound": em.sound_edits(f"everyday-{half}", flat)}


def outputs(prep):
    """{text index: output} with every suggestion applied, as the extension's check gives them."""
    from nitpicky_model.edits import apply_edits, suggestions
    poss = em.possessive_edits(prep["name"], prep["flat"])
    k, outs = 0, []
    for text, cut in zip(prep["texts"], prep["cut"]):
        doc, final = em.document([text]), []
        for start, s in cut:
            merged = em.merge(s, prep["main"][k], prep["easy"][k], True, True, quote_guard=True, sound=prep["sound"][k],
                              possessive=poss[k], doc=doc, spell_guard=True, after_stop=bool(STOP.search(text[:start])))
            flagged = em.case_rules(with_flags(merged, em.runons().flags), bool(doc[1]), bool(STOP.search(text[:start])), em.tidy_caps(text))
            fixes = suggestions(s, merged)
            same = lambda a, b: (a["start"], a["end"], a["replacement"]) == (b["start"], b["end"], b["replacement"])
            flags = [e for e in suggestions(s, flagged) if not any(same(e, f) or e["start"] < f["end"] and f["start"] < e["end"] for f in fixes)]
            final += shift(fixes + flags, start)
            k += 1
        outs.append(apply_edits(text, sorted(final, key=lambda e: e["start"])))
    return outs


def summary(rows, outs):
    from .everyday import KINDS, TWIN_CAP, score
    by_id = {r["id"]: o for r, o in zip(rows, outs)}
    got, no_wiki = score(by_id, rows), score(by_id, [r for r in rows if r["source"] != "wikipedia"])
    keep = ("fixed", "wrong", "false_alarm", "score")
    styles = {s: [norm(by_id[r["id"]]) != norm(r["text"]) for r in rows if r.get("style") == s] for s in TWIN_CAP}
    return {**{k: round(got[k], 2) for k in keep}, "no_wiki": {k: round(no_wiki[k], 2) for k in keep},
            "kinds": {k: {x: round(got["kinds"][k][x], 1) for x in ("fixed", "wrong", "false_alarm")} for k in KINDS},
            "styles": {s: round(100 * sum(v) / len(v), 1) for s, v in styles.items() if v},
            "owner": {r["id"]: by_id[r["id"]] for r in rows if r["source"] == "owner" and norm(by_id[r["id"]]) != norm(r["text"])}}


def log(entry):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    watch(entry)


def watch(entry):
    """One plain line per result in $EVERYDAY_JOB_LOG, for the console page's watch mode on the GPU machine."""
    path = os.environ.get("EVERYDAY_JOB_LOG")
    if not path:
        return
    name = str(entry.get("name", entry.get("flags", ""))).replace(" ", "_")
    if entry.get("half") == "dev":
        text = (f"flag={name} score={entry['score']} fixed={entry['fixed']} wrong={entry['wrong']} fa={entry['false_alarm']} "
                f"no_wiki={entry['no_wiki']['score']}")
    elif entry.get("half") == "bench":
        text = f"flag={name} " + " ".join(f"{k}={v}" for k, v in entry.items() if isinstance(v, float))
    elif entry.get("half") == "test":
        text = f"flag={name} " + " ".join(f"{k}_score={v['score']} {k}_fixed={v['fixed']} {k}_fa={v['false_alarm']}"
                                          for k, v in entry.items() if isinstance(v, dict) and "score" in v)
    elif entry.get("half") == "error":
        text = f"flag={name} error={entry.get('error', '')[:200]}"
    else:
        text = str(entry.get("text", ""))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def line(s):
    w = s["no_wiki"]
    return (f"fixed {s['fixed']:.1f} wrong {s['wrong']:.1f} FA {s['false_alarm']:.1f} score {s['score']:.2f} | no-wiki {w['score']:.2f} | "
            + " ".join(f"{k} {v['fixed']:.0f}/{v['false_alarm']:.0f}" for k, v in s["kinds"].items()))


_PREP = {}


def dev(config):
    rows = [json.loads(l) for l in Path("data/everyday/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    if "dev" not in _PREP:
        _PREP["dev"] = prepare(rows, "dev")
    configure(config["flags"], config.get("knobs", {}))
    t, n = time.time(), load_labels()
    outs = outputs(_PREP["dev"])
    s = summary(rows, outs)
    save_labels(n)
    if config.get("save"):  # per-item outputs, for counting which earlier losses are now fixed
        Path(f"runs/everyday-out.{config['save']}.json").write_text(json.dumps({r["id"]: o for r, o in zip(rows, outs)}), encoding="utf-8")
    log({"half": "dev", **config, **s, "seconds": round(time.time() - t)})
    print(f"{config.get('name', config['flags'])}: {line(s)}", flush=True)
    return s


def bench(config):
    from . import b1
    configure(config["flags"], config.get("knobs", {}))
    n = load_labels()
    s = {k: round(v, 3) for k, v in b1.scores(em.BASE, tuple(config.get("sets", STYLE_SETS))).items()}
    save_labels(n)
    log({"half": "bench", **config, **s})
    print(f"{config.get('name', config['flags'])}: " + "  ".join(f"{k} {v:.2f}" for k, v in s.items()), flush=True)
    return s


def test(config):
    path = Path("data/everyday/test.jsonl")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TEST_SHA, "the test half changed"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    prep = prepare(rows, "test")
    out = {}
    for name, flags in (("shipped", []), ("adopted", config["flags"])):
        configure(flags, config.get("knobs", {}) if flags else {})
        out[name] = summary(rows, outputs(prep))
        out[name].pop("owner")
        print(f"test, {name}: {line(out[name])}", flush=True)
    log({"half": "test", **config, **out})


def channel_pairs(generated=True, clean=False):
    """(typo, word) pairs from the typo datasets' TRAINING shares: no pair, misspelling or correct word that data/everyday/heldout.json
    holds (dev and test), no FCE essay it holds. torinriley's machine-made pairs only with generated. clean: no
    FCE (non-commercial) and no Birkbeck list (no stated licence)."""

    from .everyday import SRC, fce_essay_ids, word_lists
    held = json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))
    bad_typo, bad_word, essays = set(held["misspellings"]), set(held["words"]), set(held["fce_essays"])
    bad_typo |= {p[0] for p in held["pairs"]}
    bad_word |= {p[1] for p in held["pairs"]}
    pairs = [p for name, source in word_lists().items() if not (clean and "birkbeck" in name.lower()) for p in source]
    if generated:
        pairs += [(r["misspelled"], r["correct"]) for r in map(json.loads, (SRC / "hf-spell-correction/dataset.jsonl").open(encoding="utf-8"))]
    path = SRC / "fce/fce/m2/fce.train.gold.bea19.m2"
    for essay, block in () if clean else zip(fce_essay_ids(path), path.read_text(encoding="utf-8").strip().split("\n\n")):
        if essay is None or f"fce:{essay}" in essays:
            continue
        toks = block.split("\n")[0][2:].split()
        for line in block.split("\n")[1:]:
            span, kind, fix = line[2:].split("|||")[:3]
            a, b = map(int, span.split())
            if kind == "R:SPELL" and b == a + 1 and " " not in fix:
                pairs.append((toks[a], fix))
    word = re.compile(r"[a-z][a-z']*")
    out = []
    for typo, right in pairs:
        typo, right = typo.strip().lower(), right.strip().lower()
        if typo != right and word.fullmatch(typo) and word.fullmatch(right) and typo not in bad_typo and right not in bad_word:
            out.append((typo, right))
    return out


def build_channel(generated=True, path="data/spell_channel.json", clean=False):
    """data/spell_channel.json for spell.channel_logp: edit counts over the pairs' alignments (3 edits at most), letter and pair
    counts over their intended words."""
    from collections import Counter

    from nitpicky_model.spell import align, opportunity
    edits, chars, used = Counter(), Counter(), 0
    for typo, right in channel_pairs(generated, clean):
        ops = align(typo, right)
        if len(ops) > 3:
            continue
        used += 1
        edits.update(f"{op}|{a}|{b}" for op, a, b in ops)
        w = "^" + right
        chars.update(w[i] for i in range(len(w)))
        chars.update(w[i:i + 2] for i in range(len(w) - 1))
    Path(path).write_text(json.dumps({"pairs": used, "edits": edits, "chars": chars}), encoding="utf-8")
    print(f"{path}: {used} pairs, {len(edits)} kinds of edit")


def spelling(config, show=False):
    """The dictionary step alone on dev (seconds, for tuning the layer): per error item with a gold edit on a word missing from
    SCOWL, whether the layer makes it (fixed), changes the word another way (wrong) or not (missed); per twin, whether it changes
    anything (false alarm). Items lost at the dictionary step are counted apart ("lost": 196, plus edits blocked by the
    models)."""
    from nitpicky_model.edits import span_edits
    from nitpicky_model.spell import known

    from .everyday_diagnose import covers, touches
    rows = [json.loads(l) for l in Path("data/everyday/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    if "dev" not in _PREP:
        _PREP["dev"] = prepare(rows, "dev")
    configure(config["flags"], config.get("knobs", {}))
    n = load_labels()
    stage = {r["id"]: r["stage"] or "" for r in json.loads(Path("runs/everyday-diagnosis.json").read_text(encoding="utf-8"))["rows"]}
    lost = lambda i: stage.get(i, "").startswith("dictionary") or "span taken" in stage.get(i, "")
    out, results = {"fixed": 0, "wrong": 0, "missed": 0, "lost": 0, "lost_fixed": 0, "twins": 0, "false_alarm": 0}, []
    for r, cut in zip(rows, _PREP["dev"]["cut"]):
        doc = em.document([r["text"]])
        edits = [e for start, s in cut for e in shift(em.spelling_edits(s, [], doc=doc, guard=True), start)]
        if r["text"] == r["fixed"]:
            out["twins"] += 1
            out["false_alarm"] += bool(edits)
            if edits and show:
                results.append(("FA", r["id"], [(r["text"][e["start"]:e["end"]], e["replacement"]) for e in edits]))
            continue
        gold = [g for g in span_edits(r["text"], r["fixed"]) if any(not known(w) for w in re.findall(r"[A-Za-z']+", r["text"][g["start"]:g["end"]]))]
        if not gold:
            continue
        verdict = "fixed" if all(covers(r["text"], edits, g) for g in gold) else "wrong" if any(touches(e, g) for e in edits for g in gold) else "missed"
        out[verdict] += 1
        out["lost"] += lost(r["id"])
        out["lost_fixed"] += lost(r["id"]) and verdict == "fixed"
        if show and verdict != "fixed":
            g = gold[0]
            results.append((verdict + ("/lost" if lost(r["id"]) else ""), r["id"], r["text"][g["start"]:g["end"]], g["replacement"],
                            [e["replacement"] for e in edits if touches(e, g)], stage.get(r["id"], "")))
    save_labels(n)
    print(f"{config.get('name', config['flags'])}: " + "  ".join(f"{k} {v}" for k, v in out.items()), flush=True)
    for x in results:
        print("   ", *x)
    return out


def _job(job):
    import torch
    torch.set_num_threads(1)
    try:
        {"dev": dev, "bench": bench, "spelling": spelling}[job["mode"]](job["config"])
    except Exception as error:  # one failed job doesn't stop the rest
        log({"half": "error", **job, "error": repr(error)})
        print("ERROR", job["config"].get("name"), repr(error), flush=True)


def jobs(path, workers):
    """Runs the [{mode, config}] list in `path` across `workers` processes (the GPU machine), each appending to LOG."""
    import multiprocessing
    todo = json.loads(Path(path).read_text(encoding="utf-8"))
    with multiprocessing.get_context("spawn").Pool(int(workers), maxtasksperchild=4) as pool:
        for _ in pool.imap_unordered(_job, todo):
            pass
    failed = sum('"half": "error"' in line for line in LOG.read_text(encoding="utf-8").splitlines())
    watch({"text": "DONE" if not failed else f"FAILED ({failed} of {len(todo)} jobs)"})
    print("ALL JOBS DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        jobs(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "build_channel":
        build_channel(True)
    else:
        {"dev": dev, "bench": bench, "test": test, "spelling": spelling}[sys.argv[1]](json.loads(sys.argv[2]))
