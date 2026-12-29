"""Recover LG1's run-on drag. Three arms scored against the pass rule (LG1's rule unchanged, p < 0.05 / 3). DEV SETS ONLY.

Arm R: the reference's split edits grafted onto LG1's final texts.      python -m nitpicky_eval.lg1b R
Arm T: SE2's split edits added to LG1's main-tagger edits, then the whole stack.   (prepare T, then the mc2_score steps with MC2_NAME=lg1bt, then finish)
Arm G: the large tagger's split gate lowered to tau (0.45, 0.3), tau chosen by 2-fold CV.   (tagger_g, prepare, steps, then G)

`split_edit` is the one definition all arms use.
"""
import json
import os
import re
import sys
from pathlib import Path

from nitpicky_model.edits import apply_edits, span_edits

from . import lg1
from . import mc2_score as m2
from . import mc9

P_BAR = 0.05 / 3
MARK = re.compile(r"[.?!]")
norm = lambda s: " ".join(s.split())


def split_edit(src, e):
    """An edit that adds a sentence mark (more of .?! than the span it replaces) and does not end the sentence."""
    return len(MARK.findall(e["replacement"])) > len(MARK.findall(src[e["start"]:e["end"]])) and bool(src[e["end"]:].strip())


def overlaps(e, f):
    return e["start"] < f["end"] and f["start"] < e["end"] or e["start"] == f["start"]


def graft(src, base, donor):
    """base's text with the donor's split edits added where no base edit overlaps; (text, status) with status 'same' / 'added' / 'no round trip'."""
    mine = span_edits(src, base)
    if norm(apply_edits(src, mine)) != norm(base):
        return base, "no round trip"
    add = [e for e in span_edits(src, donor) if split_edit(src, e) and not any(overlaps(e, f) for f in mine)]
    if not add:
        return base, "same"
    return apply_edits(src, sorted(mine + add, key=lambda e: (e["start"], e["end"]))), "added"


def finish(arm, label):
    """Score runs/mc2-final.<arm>.<set>.json by the LG1 rule at p < 0.05/3; the reference reproduced first."""
    from .pf import score as pf_score
    lg1.P_BAR = P_BAR
    res_ref, memo, res_new = mc9.ref_scores(), {}, {}
    for name in m2.SETS:
        res_new[name] = pf_score(name, m2.pairs_of("ref", name), mc9.final(arm, name), memo)
        print(label, name, json.dumps(res_new[name]), flush=True)
    b, c, p, n = lg1.mcnemar_items(arm, mc9.REF)
    items, guards, v = lg1.verdict(res_new, res_ref, b, c, p)
    runon = {n_: {a: r[n_]["kinds"].get("runon") for a, r in (("ref", res_ref), (label, res_new))} for n_ in ("dev", "kinds-dev")}
    out = {"p_bar": P_BAR, "scores_ref": res_ref, "scores_arm": res_new, "everyday_dev_mcnemar": {"newly_fixed": b, "newly_lost": c, "p": p, "error_items": n},
           "runon_kind": runon, "items": items, "guards": guards, "verdict": v}
    Path(f"runs/lg1b-{label}.json").write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")
    print("McNemar b/c/p:", b, c, round(p, 4), "\nrun-on kind:", runon, "\nitems:", items, "\nguards:", guards, "\nverdict:", v)
    return out


def armR():
    stats = {}
    for name in m2.SETS:
        pairs = m2.pairs_of("ref", name)
        ref, lg = mc9.final(mc9.REF, name), mc9.final("LG1T", name)
        out, st = [], {"same": 0, "added": 0, "no round trip": 0}
        for (src, _), r, l in zip(pairs, ref, lg):
            t, s = graft(src, l, r)
            out.append(t)
            st[s] += 1
        Path(f"runs/mc2-final.LG1R.{name}.json").write_text(json.dumps(out), encoding="utf-8")
        stats[name] = st
        print(name, st, flush=True)
    return finish("LG1R", "R")


# --- the pipeline for arms T and G: shim files so mc2_score (MC2_NAME=<name>) runs LG1's stack on a changed main-tagger output -------------

EVERYDAY = ("dev", "casual-real-dev", "kinds-dev")
BENCH = ("bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual")
LG1_LABEL = "gector-ft-debertabase-lg1-e1"
OWN = {"mlm": Path("runs/lg1b-mlm.json"), "rw": Path("runs/lg1b-rw.json"), "parts": Path("runs/lg1b-score-parts.json"), "mc8": Path("runs/lg1b-mc8-cache.json"),
       "cs2p": Path("runs/lg1b-cs2-props.json"), "cs2j": Path("runs/lg1b-cs2-judge.json")}
SHARED = {"mlm": "runs/mc2-mlm.json", "rw": "runs/mc2-rw.json", "parts": "runs/mc2-score-parts.json", "mc8": "runs/mc8-cache.json", "cs2p": "runs/cs2-props.json", "cs2j": "runs/cs2-judge.json"}


def own_files():
    """This job's own copies of the caches other workers also write (the MLM, detector, MC8, CS2 and score-part files): copied once, never the shared ones afterwards."""
    import shutil
    for k, dst in OWN.items():
        if not dst.exists():
            shutil.copy(SHARED[k], dst)
    m2.MLM_CACHE, m2.RW_CACHE = OWN["mlm"], OWN["rw"]
    from . import cs2, mc8
    cs2.PROPS, cs2.JUDGED, mc8.CACHE = OWN["cs2p"], OWN["cs2j"], OWN["mc8"]


from .__main__ import read_lines  # noqa: E402  (the project's own: only the newline ends a line)


def write_lines(path, lines):
    Path(path).write_text(chr(10).join(lines) + chr(10), encoding="utf-8", newline=chr(10))


def shim(name, main):
    """Everything register() / std() look for under the arm's name, for a main tagger whose raw outputs are `main`: {everyday set: [outputs per sentence]},
    {bench: [filtered outputs per input]}. The context model, labels and heads are LG1's (the junction, a hard link and copies)."""
    import shutil
    import subprocess
    link = Path(f"data/job-gector/out/{name}-best")
    if not link.exists():
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link).replace("/", "\\"), str(Path("data/job-gector/out/lg1-best").resolve())], check=True, capture_output=True)
    lab = Path(f"runs/consolidate-labels.{name}.json")
    if not lab.exists():
        os.link("runs/consolidate-labels.lg1.json", lab)
    label = f"gector-ft-debertabase-{name}-e1"
    stub = Path(f"runs/{label}.cweb-tune.progress.jsonl")
    if not stub.exists():
        shutil.copy(f"runs/{LG1_LABEL}.cweb-tune.progress.jsonl", stub)
    for s in EVERYDAY:
        tags = json.loads(Path(f"runs/everyday-tags.{s}.lg1.json").read_text(encoding="utf-8"))
        assert len(main[s]) == len(tags["flat"])
        Path(f"runs/everyday-tags.{s}.{name}.json").write_text(json.dumps({**tags, "main": main[s]}), encoding="utf-8")
        for kind in ("soundalike", "possessive"):
            src, dst = Path(f"runs/{kind}-cands.everyday-{s}.lg1.hd1.json"), Path(f"runs/{kind}-cands.everyday-{s}.{name}.hd1.json")
            if not dst.exists():
                shutil.copy(src, dst)
    for b in BENCH:
        inputs = read_lines(f"runs/{LG1_LABEL}.{b}.filtered.input.txt")
        assert len(main[b]) == len(inputs)
        write_lines(f"runs/{label}.{b}.filtered.input.txt", inputs)
        write_lines(f"runs/{label}.{b}.filtered.txt", main[b])


def lg1_main():
    return {**{s: json.loads(Path(f"runs/everyday-tags.{s}.lg1.json").read_text(encoding="utf-8"))["main"] for s in EVERYDAY},
            **{b: read_lines(f"runs/{LG1_LABEL}.{b}.filtered.txt") for b in BENCH}}


def sources():
    return {**{s: json.loads(Path(f"runs/everyday-tags.{s}.lg1.json").read_text(encoding="utf-8"))["flat"] for s in EVERYDAY},
            **{b: read_lines(f"runs/{LG1_LABEL}.{b}.filtered.input.txt") for b in BENCH}}


def prepareT():
    """Arm T's main outputs: LG1's with SE2's split edits added per sentence."""
    src, lg = sources(), lg1_main()
    se2 = {**{s: json.loads(Path(f"runs/everyday-tags.{s}.se2.json").read_text(encoding="utf-8"))["main"] for s in EVERYDAY},
           **{b: read_lines(f"runs/gector-ft-debertabase-se2-e1.{b}.filtered.txt") for b in BENCH}}
    out, n = {}, {}
    for k in lg:
        assert read_lines(f"runs/gector-ft-debertabase-se2-e1.{k}.filtered.input.txt") == src[k] if k in BENCH else True
        got = [graft(s, l, d) for s, l, d in zip(src[k], lg[k], se2[k])]
        out[k] = [t for t, _ in got]
        n[k] = {st: sum(x == st for _, x in got) for st in ("same", "added", "no round trip")}
        print("T", k, n[k], flush=True)
    shim("lg1bt", out)


SPLIT_LABEL = re.compile(r"^\$(APPEND|REPLACE)_[.?!]")
TAUS = (0.6, 0.45, 0.3)
G_PART = "runs/lg1b-g.{}.json"


def gate_tagger():
    """The LG1 tagger with arm G's split gate: split labels need sentence error >= tau, tag probability >= tau and p > p($KEEP) - (0.6 - tau); the rest is as shipped."""
    from nitpicky_model.tagger import Tagger

    class GateTagger(Tagger):
        tau = 0.6

        def tag(self, batch_tokens, keep_confidence, min_error_prob, label_min):
            out = []
            for sentence_error, words in self.scores(batch_tokens):
                labels = []
                for p_keep, other, p_other in words:
                    lab = self.config.id2label[other]
                    if SPLIT_LABEL.match(lab):
                        t = self.tau
                        ok = p_other > p_keep + keep_confidence - (0.6 - t) and sentence_error >= t and p_other >= max(t, label_min(lab))
                    else:
                        ok = p_other > p_keep + keep_confidence and sentence_error >= min_error_prob and p_other >= max(min_error_prob, label_min(lab))
                    labels.append(lab if ok else "$KEEP")
                    if ok:
                        self.fired[lab] += 1
                out.append(labels)
            return out
    from .everyday_diagnose import VERBS
    import torch
    torch.set_num_threads(6)
    return GateTagger("data/job-gector/out/lg1-best", VERBS)


def tagger_g(budget=500, chunk=150):
    """The large tagger's raw outputs for every tau of the grid on every set (resumable, saved per set); the first set unfinished decides where the next call starts."""
    import time
    t0, T = time.time(), None
    src = sources()
    for k in (*EVERYDAY, *BENCH):
        path = Path(G_PART.format(k))
        got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {str(t): [] for t in TAUS}
        while len(got[str(TAUS[0])]) < len(src[k]):
            if time.time() - t0 > float(budget):
                return print("budget spent in", k, len(got[str(TAUS[0])]), "of", len(src[k]), "; run again")
            T = T or gate_tagger()
            n = len(got[str(TAUS[0])])
            xs = src[k][n:n + chunk]
            T.cache = {}
            for t in TAUS:
                T.tau = t
                got[str(t)] += [apply_edits(x, sorted(e, key=lambda y: y["start"])) for x, e in zip(xs, T.correct(xs, 0.0, 0.6, batch_size=32))]
            path.write_text(json.dumps(got), encoding="utf-8")
        print(k, "done", len(src[k]), flush=True)
    print("tagger_g done")


def bench_filter(inputs, outs):
    """baselines.main's `--filter` step on raw outputs: the voice filters, one line each."""
    from nitpicky_model.edits import decode, suggestions
    return [" ".join(apply_edits(i, suggestions(i, decode(i, o, "rewrite"))).split()) for i, o in zip(inputs, outs)]


def prepareG():
    """Per tau, runs/everyday-tags + bench files for the shim; checks that tau 0.6 reproduces LG1's own outputs."""
    src, lg = sources(), lg1_main()
    raw = {k: json.loads(Path(G_PART.format(k)).read_text(encoding="utf-8")) for k in (*EVERYDAY, *BENCH)}
    for t in TAUS:
        main = {k: (raw[k][str(t)] if k in EVERYDAY else bench_filter(src[k], raw[k][str(t)])) for k in raw}
        if t == 0.6:
            for k in main:
                same = sum(a == b for a, b in zip(main[k], lg[k]))
                print("tau 0.6 vs LG1's outputs", k, f"{same} of {len(lg[k])} equal", flush=True)
            continue
        for k in main:
            print(f"tau {t}", k, "sentences changed vs LG1:", sum(a != b for a, b in zip(main[k], lg[k])), "of", len(lg[k]), flush=True)
        shim(f"lg1bg{int(round(t * 100))}", main)


def step(what, *a):
    """One stage of the stack for the arm named by MC2_NAME: std <set> | mlm | score | layer."""
    own_files()
    if what == "std":
        import time
        t0 = time.time()
        for s in m2.SETS:
            if not Path(f"runs/mc2-std.{m2.ARM}.{s}.json").exists():
                if time.time() - t0 > float(a[0] if a else 400):
                    return print("budget spent; run again")
                m2.std(m2.ARM, s, 10 ** 7)
        print("std done")
    elif what == "mlm":
        m2.mlm(float(a[0]) if a else 500)
    elif what == "score":
        res = m2.scores(m2.SETS, float(a[0]) if a else 500, parts=OWN["parts"])
        print("scores", "done" if res else "run again")
    elif what == "layer":
        layer(float(a[0]) if a else 500)


def layer(budget):
    """MC8's layer on the arm's final texts (as lg1.armT), then the rule."""
    import time

    from . import mc8
    t0, cache = time.time(), mc8.read(mc8.CACHE)
    for name in m2.SETS:
        outs = mc9.final(m2.ARM, name)
        for x in [x for x in dict.fromkeys(outs) if x not in cache]:
            if time.time() - t0 > budget:
                mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
                return print(f"budget spent in {name}; run again")
            cache[x] = mc8.proposals(x)
        mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
        new = [mc8.apply(x, cache[x], **mc8.ADOPTED_KW) for x in outs]
        Path(f"runs/mc2-final.{m2.ARM}T.{name}.json").write_text(json.dumps(new), encoding="utf-8")
        print(name, "MC8 edits:", sum(a != b for a, b in zip(outs, new)), flush=True)


VARIANT = {0.6: "LG1T", 0.45: "LG1BG45T", 0.3: "LG1BG30T"}  # runs/mc2-final.<this>.<set>.json: the full stack at each tau of arm G


def armG():
    """Arm G as frozen: tau by 2-fold CV on everyday dev + kinds-dev rows (the pooled everyday score of the full stack on the other fold), ties to the higher tau;
    casual-real dev, the benchmarks and the style sets take the tau picked on both folds."""
    from .mc import fold_of
    from .mc1 import judge_one
    from .pf import rows_of
    fin = {t: {n: mc9.final(a, n) for n in m2.SETS} for t, a in VARIANT.items()}
    rows = {n: rows_of(n) for n in ("dev", "kinds-dev")}

    def net(t, fold):
        fixed = alarm = errs = twins = 0
        for n, rs in rows.items():
            for r, o in zip(rs, fin[t][n]):
                if fold is not None and fold_of(r) != fold:
                    continue
                if r["text"] != r["fixed"]:
                    errs += 1
                    fixed += judge_one(o, r["text"], r["fixed"])
                else:
                    twins += 1
                    alarm += judge_one(o, r["text"], r["fixed"])
        return 100 * fixed / errs - 100 * alarm / twins
    table = {t: [round(net(t, f), 3) for f in (0, 1, None)] for t in VARIANT}
    pick = lambda fold: max(VARIANT, key=lambda t: (round(net(t, fold), 6), t))
    use = {0: pick(1), 1: pick(0), None: pick(None)}
    print("pooled everyday score per tau on fold 0 / fold 1 / both:", table, "- tau used for fold 0 rows", use[0], "fold 1 rows", use[1], "everything else", use[None], flush=True)
    for n in m2.SETS:
        out = [fin[use[fold_of(r)] if n in rows else use[None]][n][i] for i, r in enumerate(rows[n])] if n in rows else fin[use[None]][n]
        Path(f"runs/mc2-final.LG1BGX.{n}.json").write_text(json.dumps(out), encoding="utf-8")
    res = finish("LG1BGX", "G")
    res["cv"] = {"net_by_tau_fold0_fold1_all": {str(t): v for t, v in table.items()}, "tau_for_fold0_rows": use[0], "tau_for_fold1_rows": use[1], "tau_shipped": use[None]}
    Path("runs/lg1b-G.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")


def selftest():
    s = "I had the same problem I think it works."
    assert [split_edit(s, e) for e in span_edits(s, "I had the same problem. I think it works.")] == [True]
    assert not any(split_edit("Hello world", e) for e in span_edits("Hello world", "Hello world."))  # a final stop is no split
    assert not any(split_edit(s, e) for e in span_edits(s, "I had the same problem I think it works"))
    s2 = "We had teh same problem I think it works."
    t, st = graft(s2, "We had the same problem I think it works.", "We had teh same problem. I think it works.")
    assert st == "added" and t == "We had the same problem. I think it works.", (t, st)  # the donor's split joins the base's own edit
    t, st = graft(s, "I had the same problem. I think it works.", "I had the same problem. I think it works.")
    assert st == "same"
    print("lg1b selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "R": armR, "prepareT": prepareT, "tagger_g": tagger_g, "prepareG": prepareG, "step": step, "finish": finish, "G": armG}[sys.argv[1]](*sys.argv[2:])
