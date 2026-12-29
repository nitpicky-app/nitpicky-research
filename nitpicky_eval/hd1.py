"""Standard's heads (sound-alike, punctuation, possessive) retrained on SE2's frozen encoder, scored by the pass rule.

Inside the Python Standard tier as se2_score scores it (SE2 main, everyday_t6.CONFIG with PF1's parts, + MLM CHOSEN); only the heads
change. "ref" = SE2's tier with the heads on G8's encoder (recomputed here); "HD" = the same with data/heads-se2/'s heads, whose
candidate caches carry a ".hd1" suffix (runs/soundalike-cands.<name>.hd1.json, runs/possessive-cands.<name>.hd1.json). The MLM pass
runs on every (source, Standard output) not cached yet (pf.mlm_cache, runs/se2-mlm.json read only; new ones in runs/hd1-mlm.json).

uv run --extra models python -m nitpicky_eval.hd1 calibrate [seconds]     (sound-alike real-text thresholds; resumable, then
                                                                          NITPICKY_SOUND_HEAD=data/heads-se2/soundalike-se2/head
                                                                          python -m nitpicky_eval.soundalike_calibrate)
uv run --extra models python -m nitpicky_eval.hd1 prep <set> [seconds]    (new heads' candidates, resumable)
uv run --extra models python -m nitpicky_eval.hd1 pairs ref|HD <set>
uv run --extra models python -m nitpicky_eval.hd1 mlm [seconds]
uv run --extra models python -m nitpicky_eval.hd1 score
uv run --extra models python -m nitpicky_eval.hd1 heads                   (each head's own metric, new vs G8)
"""
import json
import sys
import time
from pathlib import Path

from . import everyday_flags as ef
from . import everyday_t6 as t6
from . import se2_score as s2

ENCODER = str(s2.PATH)
SOUND, PUNCT, POSS = (Path("data/heads-se2") / k / "head" for k in ("soundalike-se2", "punct", "possessive"))
EVERYDAY = ("dev", "casual-real-dev", "kinds-dev", *s2.TESTS, "v6", "v6-probe")  # kinds-dev: the consolidation
PAIRS, CACHE, RESULT = Path("runs/hd1-pairs.json"), Path("runs/hd1-mlm.json"), Path("runs/hd1-score.json")


def threads():
    import torch
    torch.set_num_threads(6)


def heads():
    """The three new heads on one SE2 encoder."""
    from nitpicky_model.possessive import Possessive
    from nitpicky_model.punct_head import PunctHead
    from nitpicky_model.soundalike import SoundAlike
    sa = SoundAlike(head=str(SOUND), model=ENCODER)
    return sa, Possessive(head=str(POSS), tagger=sa.tagger), PunctHead(head=str(PUNCT), tagger=sa.tagger)


def texts_of(name):
    """(cache name, sentences) as the tier hands them to the heads."""
    from . import easy_merge as em
    from .__main__ import read_lines
    if name in EVERYDAY:
        return f"everyday-{name}{s2.TAG}", json.loads(Path(f"runs/everyday-tags.{name}{s2.TAG}.json").read_text(encoding="utf-8"))["flat"]
    return name, read_lines(Path(f"runs/{em.BASE}.{name}.filtered.input.txt"))


def prep(name, budget=480, chunk=200):
    assert name not in s2.TESTS or s2.adopted() and RESULT.exists() and json.loads(RESULT.read_text(encoding="utf-8"))["verdict"] == "ADOPTED"
    threads()
    cname, flat = texts_of(name)
    part = Path(f"runs/hd1-prep.{name}.json")
    got = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {}
    if got.get("texts") != flat:
        got = {"texts": flat, "sound": [], "poss": []}
    t0, models = time.time(), {}

    def model(kind):  # each head only when needed (the sound-alike pass can run before the possessive head exists)
        from nitpicky_model.possessive import Possessive
        from nitpicky_model.soundalike import SoundAlike
        if kind not in models:
            models[kind] = SoundAlike(head=str(SOUND), model=ENCODER) if kind == "sound" else Possessive(head=str(POSS), model=ENCODER)
        return models[kind]
    for kind in ("sound", "poss"):
        while len(got[kind]) < len(flat) and time.time() - t0 < float(budget) and (kind == "sound" or (POSS / "head.pt").exists()):
            lo = len(got[kind])
            got[kind] += model(kind).candidates(flat[lo:lo + chunk])
            part.write_text(json.dumps(got), encoding="utf-8")
            print(f"{name} {kind}: {len(got[kind])} of {len(flat)} ({time.time() - t0:.0f} s)", flush=True)
    if any(len(got[k]) < len(flat) for k in ("sound", "poss")):
        print("not finished; run again")
        return
    Path(f"runs/soundalike-cands.{cname}.hd1.json").write_text(json.dumps({"texts": flat, "cands": got["sound"]}), encoding="utf-8")
    Path(f"runs/possessive-cands.{cname}.hd1.json").write_text(json.dumps({"texts": flat, "cands": got["poss"]}), encoding="utf-8")
    print(name, "ready")


def install():
    """The new heads into the tier: candidate caches under '<name>.hd1', the sound-alike thresholds and the run-on scorer."""
    from nitpicky_model.runons import RunOns
    from . import easy_merge as em
    from . import soundalike_eval
    if getattr(em, "HD1_INSTALLED", False):  # once per process: the cache-name wrappers below must not stack
        return
    em.HD1_INSTALLED = True
    sa, poss, punct = heads()
    soundalike_eval.HEAD[:] = [sa]
    em.POSSESSIVE[:] = [poss]
    em.RUNONS[:] = [RunOns(scorer=punct, flag_min=0.6)]
    em.HEAD_THRESHOLDS.clear()
    em.HEAD_THRESHOLDS.update({int(a): b for a, b in json.loads((SOUND / "head.json").read_text(encoding="utf-8"))["thresholds"].items()})
    sound, possessive = em.sound_edits, em.possessive_edits
    em.sound_edits = lambda name, texts: sound(name + ".hd1", texts)
    em.possessive_edits = lambda name, texts: possessive(name + ".hd1", texts)


def pairs(arm, name):
    from . import b1
    from .__main__ import read_lines
    from . import easy_merge as em
    assert arm in ("ref", "HD") and (name not in s2.TESTS or json.loads(RESULT.read_text(encoding="utf-8"))["verdict"] == "ADOPTED")
    threads()
    s2.register()
    if arm == "HD":
        cname = texts_of(name)[0]
        assert Path(f"runs/soundalike-cands.{cname}.hd1.json").exists(), "run prep first"
        install()
    main = t6.setup(s2.ARM)
    n, t0 = ef.load_labels(), time.time()
    if name in EVERYDAY:
        t6.shared_heads(name, s2.TAG)
        p = ef.prepare(s2.rows_of(name), name + s2.TAG)
        ps = list(zip(p["texts"], ef.outputs(p)))
    else:
        inputs = read_lines(Path(f"runs/{em.BASE}.{name}.filtered.input.txt"))
        ps = [list(x) for x in zip(inputs, b1.tier_with(main, name, inputs))]
    ef.save_labels(n)
    got = json.loads(PAIRS.read_text(encoding="utf-8")) if PAIRS.exists() else {}
    got.setdefault(arm, {})[name] = [list(x) for x in ps]
    got["config"] = t6.CONFIG
    PAIRS.write_text(json.dumps(got), encoding="utf-8")
    print(f"{arm} {name}: {len(ps)} outputs, {sum(a != b for a, b in ps)} changed, {time.time() - t0:.0f} s", flush=True)


def differ(got):
    """(src, std) of both arms wherever their Standard outputs differ: the only texts the MLM is run on (PF1's and SE2's method)."""
    out = [tuple(p) for name in got.get("HD", {}) if name in got.get("ref", {})
           for a, b in zip(got["ref"][name], got["HD"][name]) if a[1] != b[1] for p in (a, b)]
    return list(dict.fromkeys(out))


def cache(got=None):
    """pf.mlm_cache + runs/se2-mlm.json, + this run's passes on the differing texts only (an early run also passed agreeing texts;
    those are left out, so the reference's absolute numbers stay SE2's recorded ones, as PF1's floor method gives them)."""
    from . import everyday_mlm as m
    done = s2.cache()
    if CACHE.exists():
        mine = json.loads(CACHE.read_text(encoding="utf-8"))
        keys = {m.key(*p) for p in differ(got or json.loads(PAIRS.read_text(encoding="utf-8")))}
        done.update({k: v for k, v in mine.items() if k in keys})
    return done


def todo(got, done):
    from . import everyday_mlm as m
    return [p for p in differ(got) if m.key(*p) not in done]


def mlm(budget=480):
    from . import everyday_mlm as m
    got, done = json.loads(PAIRS.read_text(encoding="utf-8")), cache()
    left, new, t0 = todo(got, done), {}, time.time()
    m.mlm()[2].set_num_threads(6)
    save = lambda: CACHE.write_text(json.dumps({**(json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}), **new}), encoding="utf-8")
    for src, std in left:
        if time.time() - t0 > float(budget):
            break
        words, gaps = m.free_spans(src, std)
        new[m.key(src, std)] = m.propose(std, words, gaps, has_caps=any(c.isupper() for c in std))
        if len(new) % 100 == 0:
            save()
    save()
    print(f"MLM: {len(new)} passed in {time.time() - t0:.0f} s; {len(left) - len(new)} left", flush=True)


def score():
    from . import everyday_mlm as m
    from .pf import score as pf_score
    got, done = json.loads(PAIRS.read_text(encoding="utf-8")), cache()
    assert not todo(got, done), "MLM pass not finished"
    out = lambda src, std: m.apply_decisions(std, done[m.key(src, std)], m.CHOSEN) if m.key(src, std) in done else std  # PF1's floor
    res, memo = {}, {}
    for arm in ("ref", "HD"):
        for layer in ("standard", "+mlm"):
            r = {}
            for name in s2.SETS:
                ps = got[arm][name]
                s = pf_score(name, ps, [o if layer == "standard" else out(src, o) for src, o in ps], memo)
                r[name] = s["score"] if name == "dev" else s
            r["mean"] = round(sum(r[b] for b in s2.RULE_SETS) / 3, 2)
            res[f"{arm} {layer}"] = r
            print(f"{arm} {layer}: " + json.dumps(r), flush=True)
    a, b = res["ref +mlm"], res["HD +mlm"]
    e = 1e-9
    checks = {"dev -0.3": b["dev"] >= a["dev"] - 0.3 - e, "bea -0.5": b["bea19-dev"] >= a["bea19-dev"] - 0.5 - e,
              "conll -0.5": b["conll14"] >= a["conll14"] - 0.5 - e, "mean -0.3": b["mean"] >= a["mean"] - 0.3 - e,
              "fiction <= 5": b["voice"] <= 5.0 + e, "casual <= 5": b["casual"] <= 5.0 + e,
              "casual-real +1.0": b["casual-real-dev"]["all"] <= a["casual-real-dev"]["all"] + 1.0 + e}
    verdict = "ADOPTED" if all(checks.values()) else "NOT ADOPTED"
    print("HD1 rule:", checks, "->", verdict)
    RESULT.write_text(json.dumps({"config": got["config"], "scores": res, "checks": checks, "verdict": verdict}, indent=1), encoding="utf-8")


def test():
    """Once, after an ADOPTED verdict: the everyday test half and casual-real test, reference and HD, Standard and + MLM."""
    from . import everyday_mlm as m
    from .pf import score as pf_score
    out_path = Path("runs/hd1-test.json")
    assert json.loads(RESULT.read_text(encoding="utf-8"))["verdict"] == "ADOPTED" and not out_path.exists(), "once, after ADOPTED"
    got = json.loads(PAIRS.read_text(encoding="utf-8"))
    done = cache(got)
    assert not todo(got, done), "MLM pass not finished"
    out = lambda src, std: m.apply_decisions(std, done[m.key(src, std)], m.CHOSEN) if m.key(src, std) in done else std
    res = {f"{arm} {layer}": {name: pf_score(name, got[arm][name], [o if layer == "standard" else out(s, o) for s, o in got[arm][name]], {})
                              for name in s2.TESTS} for arm in ("ref", "HD") for layer in ("standard", "+mlm")}
    print(json.dumps(res, indent=1))
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")


def calibrate(budget=480, chunk=320):
    """soundalike_calibrate's model pass for the new head on SE2's encoder, in resumable slices; its threshold step then reads the
    finished calibration.raw.json (run it with NITPICKY_SOUND_HEAD pointing at the new head)."""
    import torch

    from nitpicky_data.soundalike import find
    from nitpicky_model.soundalike import SoundAlike
    from .soundalike_calibrate import sentences
    threads()
    part = Path("runs/hd1-calibrate.json")
    got = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {"done": {}, "flags": {}}
    pools, sa, t0 = sentences(), None, time.time()
    for name, texts in pools.items():
        while got["done"].get(name, 0) < len(texts) and time.time() - t0 < float(budget):
            sa = sa or SoundAlike(head=str(SOUND), model=ENCODER)
            lo = got["done"].get(name, 0)
            for s in range(lo, min(lo + chunk, len(texts)), 32):  # soundalike_calibrate.main's loop, unchanged
                part_texts = texts[s:s + 32]
                words = [sa.tagger.words(t) for t in part_texts]
                enc = sa.tagger.tok([["$START"] + [w[0] for w in ws] for ws in words], return_tensors="pt", max_length=80, padding="longest",
                                    truncation=True, is_split_into_words=True, add_special_tokens=not sa.tagger.config.is_official_model)
                with torch.no_grad():
                    hidden = sa.tagger.model.bert(enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
                    for i, ws in enumerate(words):
                        ids = enc.word_ids(i)
                        for pos, shown in find([w[0] for w in ws]):
                            j = next((j for j, w in enumerate(ids) if w == pos + 1), None)
                            if j is None:
                                continue
                            sid = sa.members.index(shown)
                            k = sa.set_of[sid]
                            allowed = sa.sets[k]
                            probs = torch.softmax(sa.head(hidden[i, j])[allowed], -1)
                            other = max(float(p) for m, p in zip(allowed, probs) if m != sid)
                            got["flags"].setdefault(str(k), []).append((other, name))
            got["done"][name] = min(lo + chunk, len(texts))
            part.write_text(json.dumps(got), encoding="utf-8")
        print(name, got["done"].get(name, 0), "of", len(texts), f"({time.time() - t0:.0f} s)", flush=True)
    if all(got["done"].get(n, 0) >= len(t) for n, t in pools.items()):
        (SOUND / "calibration.raw.json").write_text(json.dumps(got["flags"]), encoding="utf-8")
        print("raw ready: now run soundalike_calibrate with NITPICKY_SOUND_HEAD=" + SOUND.as_posix())
    else:
        print("not finished; run again")


def own():
    """Each head's own metric, new vs G8: the training runs' dev reports, and the possessive head on held-back Wikinews half B at
    the tier's 0.8."""
    from nitpicky_model.possessive import Possessive
    from .easy_merge import POSSESSIVE_ADOPTED
    from .possessive_eval import heldout_scores
    threads()
    old = {"soundalike": Path("data/soundalike/head"), "punct": Path("data/punct/head"), "possessive": Path("data/possessive/head")}
    new = {"soundalike": SOUND, "punct": PUNCT, "possessive": POSS}
    out = {}
    for k in old:
        a, b = (json.loads((d[k] / "head.json").read_text(encoding="utf-8")) for d in (old, new))
        if k == "punct":
            flat = lambda m: m["dev"].get("dev", m["dev"])  # the newer trainer nests the dev report under its set's name
            out[k] = {"G8": flat(a), "SE2": flat(b), "mean F1": [a["mean_f1"], b["mean_f1"]]}
            continue
        tot = lambda m, key: [sum(int(v[key].split("/")[i]) for v in m["report"].values()) for i in (0, 1)]
        out[k] = {w: {"slips fixed": tot(m, "slips caught and fixed"), "false alarms": tot(m, "false alarms on correct use"),
                      "wrong fix": sum(v["wrong fix"] for v in m["report"].values()),
                      "sets off (calibrated)": sum(v >= 1.01 for v in m["thresholds"].values())} for w, m in (("G8", a), ("SE2", b))}
    rows = [json.loads(line) for line in Path("data/possessive/heldout.jsonl").read_text(encoding="utf-8").splitlines()]
    for w, kw in (("G8", {}), ("SE2", {"head": str(POSS), "model": ENCODER})):
        head = Possessive(**kw)
        for r in rows:
            r["stripped"] = " ".join(r["tokens"])
            r["words"] = head.tagger.words(r["stripped"])
        keep = [r for r in rows if [x for x, _, _ in r["words"]] == r["tokens"]]
        half = keep[len(keep) // 2:]
        out["possessive"][w]["heldout B at 0.8"] = heldout_scores(half, head.candidates([r["stripped"] for r in half]), POSSESSIVE_ADOPTED)
    print(json.dumps(out, indent=1))
    Path("runs/hd1-heads.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"calibrate": calibrate, "prep": prep, "pairs": pairs, "mlm": mlm, "score": score, "heads": own, "test": test}[sys.argv[1]](*sys.argv[2:])
