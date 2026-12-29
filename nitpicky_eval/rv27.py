"""Long-text mode for the rewriter. A document is split into paragraphs, long paragraphs into sentence chunks, each
chunk rewritten (with its neighbours as context when the model was trained with Context lines), then stitched back; scored per chunk
(gate rv1) and per document (paragraphs dropped or merged, content kept, term consistency, names, reference breaks, latency).

  python -m nitpicky_eval.rv27 gen MODEL MODE [--ids ID ...] [--limit N]   laptop llama.cpp, resumable; MODE: para-ctx | chunks | whole
  python -m nitpicky_eval.rv27 score MODEL.MODE                           -> runs/rv27/MODEL.MODE.dev.score.json

MODEL as rvt names it (LLAMA_SERVER picks the build; -bNNNNN names check it), e.g. nitpicky-rewriter-1.7b-b12855.
The test half (data/rv/long/test.jsonl) is read once, at adoption: --half test --adoption, and only then.
"""
import argparse
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from nitpicky_data.rewrite_set import ABBREVIATION
from nitpicky_data.rv_filters import context_of

from . import baselines, rv

SET = Path("data/rv/long")
RUNS = Path("runs/rv27")
WHOLE_MAX, CHUNK_OVER, CHUNK_MAX = 300, 120, 90
# models trained with "Context: prev [*] next" lines (RV13's context rows); every other model runs para-ctx without context
CONTEXT_MODELS = ("nitpicky-rewriter-1.7b-rv13",)
_port = baselines.free_port
rv.free_port = lambda: next(p for p in iter(_port, None) if p != 8080)  # never port 8080 (another service's)


# ---------------------------------------------------------------- splitting and stitching

def split_paras(text):
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]


BREAK = re.compile(r'(?:(?<=[.?!"])|(?<=[.?!]\)))\s+(?=[("A-Z])')  # SENTENCE_BREAK, plus "(Aside.)" sentences


def sentences(para):
    """Sentence pieces (SENTENCE_BREAK plus bracketed sentences), re-joined where a piece ends in an abbreviation ("Mr. Smith")."""
    out = []
    for piece in BREAK.split(para):
        if out and ABBREVIATION.search(out[-1]):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return out


def words(text):
    return len(text.split())


def chunk_para(para, over=CHUNK_OVER, cap=CHUNK_MAX):
    """One chunk up to `over` words; else sentence chunks of <= `cap` words, filled greedily (a longer sentence is its own chunk)."""
    if words(para) <= over:
        return [para]
    done, cur = [], []
    for s in sentences(para):
        if cur and words(" ".join(cur)) + words(s) > cap:
            done.append(" ".join(cur))
            cur = []
        cur.append(s)
    return done + [" ".join(cur)] if cur else done


def units(text, mode, context=False):
    """The pieces one model call each gets: {para, text, context, did_not_fit}. mode whole: a paragraph of <= WHOLE_MAX words in
    one call (longer ones chunked and flagged); chunks / para-ctx: chunk_para's chunks; context only for para-ctx and a context model,
    from the original text (RV13's training format, rv_filters.context_of over the document's chunks)."""
    out = []
    for i, p in enumerate(split_paras(text)):
        if mode == "whole" and words(p) <= WHOLE_MAX:
            out.append({"para": i, "text": p, "context": "", "did_not_fit": False})
        else:
            out += [{"para": i, "text": c, "context": "", "did_not_fit": mode == "whole"} for c in chunk_para(p)]
    if mode == "para-ctx" and context:
        texts = [u["text"] for u in out]
        for k, u in enumerate(out):
            u["context"] = context_of(texts, k)
    return out


def stitch(us, outs):
    """Outputs joined by a space within a paragraph, paragraphs by a blank line; an empty paragraph disappears (a drop)."""
    paras = {}
    for u, o in zip(us, outs):
        paras.setdefault(u["para"], []).append(o.strip())
    return "\n\n".join(p for p in (" ".join(x for x in v if x) for v in paras.values()) if p)


# ---------------------------------------------------------------- document metrics

WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")


def content_words(text):
    return {w for w in WORD.findall(text.lower()) if len(w) >= 4}  # ponytail: length as a stopword list; fine for overlap


def align(src_paras, out_paras):
    """Per input paragraph: (best output paragraph, its recall of the input's content words); ties go to the nearest position."""
    found = []
    for i, a in enumerate(src_paras):
        cw = content_words(a)
        scores = [(len(cw & content_words(b)) / max(len(cw), 1), -abs(i - j), j) for j, b in enumerate(out_paras)]
        best = max(scores, default=(0.0, 0, None))
        found.append((best[2], best[0]))
    return found


def lost_paragraphs(src, out, min_recall=0.3):
    a, b = split_paras(src), split_paras(out)
    found = align(a, b)
    dropped = [i for i, (j, r) in enumerate(found) if j is None or r < min_recall]
    kept = [i for i in range(len(a)) if i not in dropped]
    merged = sorted(i for i in kept if sum(found[k][0] == found[i][0] for k in kept) > 1)
    shrunk = [i for i in kept if i not in merged and words(b[found[i][0]]) < 0.5 * words(a[i])]
    return {"in": len(a), "out": len(b), "dropped": dropped, "merged": merged, "shrunk": shrunk}


def _tokens(text):
    """(token, sentence-initial) per word, possessive 's dropped."""
    for para in split_paras(text):
        for s in sentences(para):
            for k, m in enumerate(WORD.finditer(s)):
                yield re.sub(r"'s?$", "", m.group()), k == 0


US = [(r"(?<=\w{3})our$", "or"), (r"is(e|ed|es|ing|ation|ations)$", r"iz\1"), (r"ys(e|ed|es|ing)$", r"yz\1"), (r"tre(s?)$", r"ter\1"),
      (r"ll(ed|ing)$", r"l\1"), (r"ogue$", "og")]


PARTICLES = {"up", "off", "out", "in", "on", "down", "over", "back", "away"}


def term_groups(text):
    """Terms written in more than one way: case or hyphen/space variants of a word (or an adjacent pair joined), British/American
    pairs when both occur, capitalised names one edit apart (not a plural or other ending). Sentence-initial words are skipped."""
    toks = list(_tokens(text))
    forms = {}
    for t, initial in toks:
        if not initial:
            forms.setdefault(t.lower().replace("-", ""), set()).add(t)
    for (t1, i1), (t2, i2) in zip(toks, toks[1:]):
        k = (t1 + t2).lower().replace("-", "")
        if not i2 and not i1 and k in forms and t2.lower() not in PARTICLES:  # "take off" (verb) vs "takeoff" (noun) is fine
            forms[k].add(f"{t1} {t2}")
    groups = [sorted(v) for v in forms.values() if len(v) > 1]
    for k in list(forms):
        for pat, rep in US:
            us = re.sub(pat, rep, k)
            if us != k and us in forms:
                groups.append(sorted(forms[k] | forms[us]))
    caps = sorted({t for t, initial in toks if not initial and t[:1].isupper() and len(t) >= 5})
    for x in caps:
        for y in caps:
            if x < y and x.lower() != y.lower() and Levenshtein.distance(x, y) == 1 and not (y.startswith(x) or x.startswith(y)):
                groups.append([x, y])
    return groups


def inconsistencies(text):
    return len(term_groups(text))


def names(text):
    return {t for t, initial in _tokens(text) if not initial and t[:1].isupper()}


def names_kept(src, out):
    want = names(src)
    have = {t for t, _ in _tokens(out)}
    return len(want & have) / len(want) if want else 1.0


PRONOUNS = {"he", "she", "they", "it", "him", "her", "them", "his", "its", "their", "this", "these", "those"}


def reference_breaks(src_units, out_units):
    """At each chunk start after the first: the first sentence trades a name for a pronoun, or a pronoun for a name. A name =
    a word written capitalised mid-sentence somewhere in either text ("Hence" at a sentence start is not one)."""
    known = names(" ".join(src_units + out_units))

    def count(sentence):
        toks = [t for t, _ in _tokens(sentence)]
        return (sum(t in known and t.lower() not in PRONOUNS for t in toks),
                sum(t.lower() in PRONOUNS for t in toks))
    found = {"name_to_pronoun": 0, "pronoun_to_name": 0, "chunk_starts": 0}
    for s, o in list(zip(src_units, out_units))[1:]:
        (ns, ps), (no, po) = count(sentences(s)[0]), count(sentences(o)[0] if o.strip() else "")
        found["chunk_starts"] += 1
        found["name_to_pronoun"] += no < ns and po > ps
        found["pronoun_to_name"] += no > ns and po < ps
    return found


def content_kept(src, out):
    """Per original sentence (rw1.sentences): entailed by its aligned output paragraph at the gate's NLI bar (rw1.MEANING_MIN)."""
    from . import rw1
    a, b = split_paras(src), split_paras(out)
    premises, hyps, ok = [], [], []
    for (j, r), para in zip(align(a, b), a):
        for s in rw1.sentences(para) or [para]:
            if j is None or r < 0.3:
                ok.append(False)
            else:
                premises.append(b[j]), hyps.append(s), ok.append(None)
    probs = iter(rw1._entail(premises, hyps)) if premises else iter(())
    return [x if x is not None else next(probs) >= rw1.MEANING_MIN for x in ok]


# ---------------------------------------------------------------- generation (laptop llama.cpp, CPU)

def rows(half="dev", adoption=False):
    if half == "test" and not adoption:
        raise SystemExit("the RV27 test half is read once, at adoption: pass --adoption")
    return [json.loads(l) for l in (SET / f"{half}.jsonl").read_text(encoding="utf-8").splitlines()]


def ask_ctx(post, cfg, text, context, samp):
    if not context:
        return rv.ask(post, cfg, text, samp)
    from nitpicky_model.edits import PROMPTS
    prompt = f"Context: {context}\n" + PROMPTS[cfg["format"]].format(text)  # RV13's order: Context, then Change, then the ask
    out = post("/completion", {**samp, "prompt": prompt, "n_predict": max(64, len(text)), "stop": ["\n"]})["content"]
    return baselines.clean_reply(out).strip()


def one_retry(post, cfg, u):
    """The shipped system per unit: greedy; the seed-14 sample where greedy fails rewrite.passes (shown only if it passes)."""
    began = time.perf_counter()
    first = ask_ctx(post, cfg, u["text"], u["context"], rv.sampling(cfg, "first"))
    if rv.passes(u["text"], first):
        return {**u, "out": first, "tries": 1, "s": time.perf_counter() - began}
    again = ask_ctx(post, cfg, u["text"], u["context"], rv.sampling(cfg, "s14"))
    return {**u, "first": first, "retry": again, "out": again if rv.passes(u["text"], again) else first, "tries": 2,
            "s": time.perf_counter() - began}


def setup(model):
    from . import rvt
    rvt.register()
    rvt.build_alias(model, rv.server_build())
    rv.CACHE = rv.RUNS / "checks.rv27.jsonl"  # its own check cache: no two workers append to one file
    return rv.MODELS[model]


def gen(model, mode, half="dev", adoption=False, ids=None, limit=None):
    cfg = setup(model)
    context = mode == "para-ctx" and model.startswith(CONTEXT_MODELS)
    path = RUNS / f"{model}.{mode}.{half}.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    todo = [r for r in rows(half, adoption) if r["id"] not in done and (not ids or r["id"] in ids)][:limit]
    RUNS.mkdir(parents=True, exist_ok=True)
    with rv.serve(cfg["path"]) as post, ThreadPoolExecutor(4) as pool, open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in todo:
            us = units(r["text"], mode, context)
            began = time.perf_counter()
            got = list(pool.map(lambda u: one_retry(post, cfg, u), us))
            wall = time.perf_counter() - began
            f.write(json.dumps({"id": r["id"], "kind": r["kind"], "model": model, "mode": mode, "context": context, "units": got,
                                "out": stitch(us, [g["out"] for g in got]), "wall_s": wall, "words": words(r["text"])},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(r["id"], r["kind"], len(us), "units", f"{wall:.1f}s", flush=True)


# ---------------------------------------------------------------- scoring

def score(name, half="dev", adoption=False):
    model = name.rsplit(".", 1)[0]
    setup(model)
    data = {r["id"]: r for r in rows(half, adoption)}
    run = [json.loads(l) for l in (RUNS / f"{name}.{half}.jsonl").read_text(encoding="utf-8").splitlines()]
    def para_pairs(g):  # stitched paragraphs against the originals, when the count is unchanged
        a, b = split_paras(data[g["id"]]["text"]), split_paras(g["out"])
        return list(zip(a, b)) if len(a) == len(b) else []
    pairs = [(u["text"], u["out"]) for g in run for u in g["units"]] + [p for g in run for p in para_pairs(g)]
    checks = dict(zip(pairs, rv.checks(pairs)))
    per = []
    for g in run:
        r = data[g["id"]]
        src_units, out_units = [u["text"] for u in g["units"]], [u["out"] for u in g["units"]]
        lost = lost_paragraphs(r["text"], g["out"])
        paras = para_pairs(g)
        kept = content_kept(r["text"], g["out"])
        per.append({"id": g["id"], "kind": r["kind"], "slice": r["slice"], "source": r["source"], "words": g["words"],
                    "units": len(g["units"]), "did_not_fit": sum(u["did_not_fit"] for u in g["units"]),
                    "unit_usable": [rv.usable(u["text"], u["out"], checks[u["text"], u["out"]]) for u in g["units"]],
                    "para_usable": [rv.usable(a, b, checks[a, b]) for a, b in paras],
                    "lost": lost, "sentences_kept": sum(kept), "sentences": len(kept),
                    "terms_src": inconsistencies(r["text"]), "terms_out": inconsistencies(g["out"]), "term_groups_out": term_groups(g["out"]),
                    "names_kept": names_kept(r["text"], g["out"]), "refs": reference_breaks(src_units, out_units),
                    "s_per_1000w": g["wall_s"] / g["words"] * 1000})
    flat = lambda key: [x for p in per for x in p[key]]
    share = lambda xs: sum(xs) / max(len(xs), 1)
    summary = {"items": len(per), "docs": sum(p["kind"] == "doc" for p in per), "units": len(flat("unit_usable")),
               "unit_usable": share(flat("unit_usable")), "para_usable": share(flat("para_usable")),
               "unit_usable_by_kind": {k: share([x for p in per if p["kind"] == k for x in p["unit_usable"]]) for k in ("para", "doc")},
               "unit_usable_by_slice": {s: share([x for p in per if p["slice"] == s for x in p["unit_usable"]]) for s in sorted({p["slice"] for p in per})},
               "items_with_lost_paragraph": sum(bool(p["lost"]["dropped"] or p["lost"]["merged"]) for p in per),
               "paragraphs_dropped": sum(len(p["lost"]["dropped"]) for p in per), "paragraphs_merged": sum(len(p["lost"]["merged"]) for p in per),
               "paragraphs_shrunk": sum(len(p["lost"]["shrunk"]) for p in per), "count_changed": sum(p["lost"]["in"] != p["lost"]["out"] for p in per),
               "sentences_kept": sum(p["sentences_kept"] for p in per) / max(sum(p["sentences"] for p in per), 1),
               "items_all_kept": share([p["sentences_kept"] == p["sentences"] for p in per]),
               "items_terms_worse": sum(p["terms_out"] > p["terms_src"] for p in per),
               "terms_src": sum(p["terms_src"] for p in per), "terms_out": sum(p["terms_out"] for p in per),
               "names_kept": statistics.mean(p["names_kept"] for p in per),
               **{k: sum(p["refs"][k] for p in per) for k in ("name_to_pronoun", "pronoun_to_name", "chunk_starts")},
               "did_not_fit": sum(p["did_not_fit"] for p in per),
               "median_s_per_1000w": statistics.median(p["s_per_1000w"] for p in per),
               "total_s_per_1000w": sum(g["wall_s"] for g in run) / sum(g["words"] for g in run) * 1000}
    ref = rv.RUNS / f"{model}.retry1.dev.score.json"  # RV1 dev, same model and runtime, one retry
    rv1 = json.loads(ref.read_text(encoding="utf-8"))["summary"]["usable"] if ref.exists() else None
    usable = summary["para_usable"] if name.endswith(".whole") else summary["unit_usable"]
    summary["rule"] = {"rv1_dev_usable": rv1, "no_lost_paragraph": summary["items_with_lost_paragraph"] == 0,
                       "terms_not_worse": summary["items_terms_worse"] == 0,
                       "usable_within_3": None if rv1 is None else usable >= rv1 - 0.03}
    out = RUNS / f"{name}.{half}.score.json"
    out.write_text(json.dumps({"summary": summary, "per": per}, indent=1) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rv27", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("gen", "score"))
    ap.add_argument("name")
    ap.add_argument("mode", nargs="?", choices=("para-ctx", "chunks", "whole"))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--half", default="dev", choices=("dev", "test"))
    ap.add_argument("--adoption", action="store_true", help="the one test-half read, at adoption")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        gen(a.name, a.mode, a.half, a.adoption, a.ids, a.limit)
    else:
        print(json.dumps(score(a.name, a.half, a.adoption), indent=1))


if __name__ == "__main__":
    main()
