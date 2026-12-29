"""Where each everyday miss is lost, on the Python tier, where every stage is visible.

The tier as the extension runs it (grammar-engine.js correct() + llm-engine.js answer(), parity-tested against the engine CLI that
scored the baseline): the text cut into sentences by llm-engine.js's sentencesOf (run in node, for Intl.Segmenter); per sentence the
main tagger (G8) and the easy model (G25, weak kinds on) at keep 0.0 / minimum 0.6 with their raw edits, the sound-alike and
possessive heads, the dictionary layer with the document's counts and the typo guard, the contraction list, tidy, the run-on fixer and
its flags (easy_merge.merge with quote_guard); then the voice filters (nitpicky_model.edits.suggestions: the 30% / 6-character share
cap, AI tells, formalizing, swapped words) and the run-on flags as optional suggestions. Every suggestion is applied, as the baseline.
PyTorch fp32 here; the CLI runs the fp16 ONNX export.

Each gold edit (span_edits(text, fixed)) is checked against what each source proposes on its own ("covers": that source's edits at
the gold span, applied alone, give the gold text there). An item that isn't fixed is lost at the first gold edit the output misses:
  filter: ...          a source proposed it at the shipped settings, and a named step dropped it
  dictionary: ...      the old word is not in SCOWL and no source proposed the fix: why the dictionary layer gave no fix or another
  fixed differently    the output changed that span another way (by the source named)
  below threshold      only the main or easy model at a low setting (keep -0.3, minimum 0.1) or the sound-alike head under its
                       set's threshold proposes it
  never tagged         nobody proposes it, even so
  extra change         every gold edit is made, but another edit (by the source named) changed the text too
A correct twin that was changed is a false alarm, put on the source of its first edit.
The shipped models have no $SPELL tag (G8's spell-tag model was not shipped), so the dictionary path is the spelling layer
(spell.candidates via easy_merge.spelling_edits), not spell.correct.

uv run --extra models python -m nitpicky_eval.everyday_diagnose selftest   (our sentences)
uv run --extra models python -m nitpicky_eval.everyday_diagnose            -> runs/everyday-diagnosis.{md,json} (dev only)
"""
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

OWNER = Path("eval_sets/everyday_owner.jsonl")
DEV = Path("data/everyday/dev.jsonl")
MAIN, EASY = "data/job-gector/out/debertabase-g8-best", "data/job-gector/out/debertabase-g25-web3hg25-best"
VERBS = "data/gector/verb-form-vocab.txt"
SHIPPED, LOW = (0.0, 0.6), (-0.3, 0.1)  # (keep_confidence, min_error_prob)
ORDER = ("main", "sound head", "possessive head", "easy", "dictionary", "contractions", "run-on fixer", "run-on flag")
GROUPS = ("filter", "dictionary", "fixed differently", "below threshold", "never tagged", "extra change", "false alarm")
norm = lambda s: " ".join(s.split())

# llm-engine.js's own sentencesOf (no rich-editor breaks), loaded from the extension: the one cut every tier uses (changed
# it; the copy that stood here would have drifted). Positions come out in characters, as Python counts them.
SENTENCES_JS = r"""
const fs = require("fs");
for (const f of ["ai-tells.js", "rules.js", "rules-new.js", "llm-engine.js", "writing-tools.js"]) require(process.argv[2] + "/" + f);
const { sentencesOf } = globalThis.NitpickyLLM;
const chars = (t, i) => Array.from(t.slice(0, i)).length;
const texts = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
fs.writeFileSync(process.argv[4], JSON.stringify(texts.map((t) => sentencesOf(t).map((p) => [chars(t, p.start), p.text]))));
"""


def sentences(texts, engine=None):
    """[[(start, sentence)]] per text, as the extension cuts it. engine: the folder holding llm-engine.js (default: extension/public)."""
    engine = Path(engine or Path(__file__).resolve().parent.parent / "extension" / "public")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "s.js").write_text(SENTENCES_JS, encoding="utf-8")
        (tmp / "in.json").write_text(json.dumps(texts), encoding="utf-8")
        subprocess.run(["node", str(tmp / "s.js"), str(engine), str(tmp / "in.json"), str(tmp / "out.json")], check=True, timeout=120)
        return [[tuple(p) for p in t] for t in json.loads((tmp / "out.json").read_text(encoding="utf-8"))]


def with_flags(text, flags):
    """grammar-engine.js withFlags: each run-on flag's mark at its offset, a capital after a full stop or question mark."""
    for f in sorted(flags, key=lambda f: -f["at"]):
        rest = text[f["at"]:]
        if f["mark"] != ",":
            rest = re.sub(r"^(\s+)([a-z])", lambda m: m[1] + m[2].upper(), rest)
        text = text[:f["at"]] + f["mark"] + rest
    return text


def capped(src, hyp):
    """suggestions()' share cap: the whole output dropped as too big a change."""
    from rapidfuzz.distance import Levenshtein

    from nitpicky_model.edits import MAX_SHARE, MIN_ALLOWED
    s, h = norm(src), norm(hyp)
    return Levenshtein.distance(s, h) > max(MIN_ALLOWED, MAX_SHARE * len(s))


def touches(e, g):
    return e["start"] <= g["end"] and g["start"] <= e["end"]


def covers(src, edits, g):
    """True if the edits at g's span, applied alone, give the gold text there."""
    from nitpicky_model.edits import apply_edits
    near = [e for e in edits if touches(e, g)]
    return bool(near) and norm(apply_edits(src, near)) == norm(apply_edits(src, [g]))


def run_tier(texts, name):
    """Per text: its sentences, and per sentence every source's edits (on the sentence) plus the merged and final outputs."""
    from nitpicky_model.edits import apply_edits, span_edits, suggestions
    from nitpicky_model.tagger import Tagger

    from . import easy_merge as em
    em.WEAK_KINDS["on"] = True
    cut = sentences(texts)
    flat = [s for t in cut for _, s in t]
    docs = [em.document([t]) for t, c in zip(texts, cut) for _ in c]
    main, easy = Tagger(MAIN, VERBS), Tagger(EASY, VERBS, max_length=128)
    main.cache, easy.cache = {}, {}
    out = lambda tagger, setting: [apply_edits(s, sorted(e, key=lambda x: x["start"])) for s, e in
                                   zip(flat, tagger.correct(flat, keep_confidence=setting[0], min_error_prob=setting[1]))]
    print(f"{len(texts)} texts, {len(flat)} sentences: tagging", flush=True)
    m_out, e_out, m_low, e_low = out(main, SHIPPED), out(easy, SHIPPED), out(main, LOW), out(easy, LOW)
    sound, poss = em.sound_edits(name, flat), em.possessive_edits(name, flat)
    rows = []
    for k, s in enumerate(flat):
        doc, cands = docs[k], [c for c in sound[k] if "p" in c]
        merged = em.merge(s, m_out[k], e_out[k], True, True, quote_guard=True, sound=sound[k], possessive=poss[k], doc=doc, spell_guard=True)
        flagged = with_flags(merged, em.runons().flags)
        fixes = suggestions(s, merged)
        same = lambda a, b: (a["start"], a["end"], a["replacement"]) == (b["start"], b["end"], b["replacement"])
        flags = [e for e in suggestions(s, flagged) if not any(same(e, f) or e["start"] < f["end"] and f["start"] < e["end"] for f in fixes)]
        alone = em.runons().fix(s)
        alone_flagged = with_flags(alone, em.runons().flags)
        edits = lambda hyp: span_edits(s, hyp, keep_spacing=True)
        rows.append({
            "sentence": s, "merged": merged, "final": fixes + flags, "flag_edits": flags,
            "main": edits(m_out[k]), "easy": edits(e_out[k]), "main low": edits(m_low[k]), "easy low": edits(e_low[k]),
            "sound head": [c for c in cands if c["p"] >= em.head_threshold(c["set"])], "sound low": cands,
            "possessive head": poss[k], "dictionary": em.spelling_edits(s, [], doc=doc, guard=True),
            "contractions": em.contraction_edits(s, []), "run-on fixer": edits(alone), "run-on flag": edits(alone_flagged),
            "merged edits": edits(merged), "doc": doc})
    it = iter(rows)
    return [[(start, next(it)) for start, _ in c] for c in cut]


def shift(edits, by):
    return [{**e, "start": e["start"] + by, "end": e["end"] + by} for e in edits]


def item_edits(sents, key):
    return [e for start, r in sents for e in shift(r[key], start)]


def sentence_at(sents, g):
    """The sentence holding gold edit g, and g on that sentence."""
    for start, r in reversed(sents):
        if start <= g["start"]:
            return start, r, shift([g], -start)[0]
    return sents[0][0], sents[0][1], g


def dictionary_reason(s, g, want, doc):
    """Why the dictionary layer gave no fix, or another one, for the unknown word in s[g] whose fix is `want`."""
    from rapidfuzz.distance import DamerauLevenshtein

    from nitpicky_model import spell
    from nitpicky_model.spell import candidates, counts, dictionary, known, one_edit, sound_key, two_edits

    from . import easy_merge as em
    words = list(em.WORD.finditer(s))
    k = next((i for i, m in enumerate(words) if m.start() < g["end"] and g["start"] < m.end() and not known(m.group())), None)
    if k is None:
        return "no word the dictionary layer reads (digits, symbols)"
    m, w = words[k], words[k].group()
    before, after = s[max(0, m.start() - 1):m.start()], s[m.end():m.end() + 2]
    if before and (before in "@#/\\.:_-" or before.isdigit()) or after[:1].isdigit() or after[:1] in "_" and after[:1] or (
            after[:1] in "@/.-" and after[1:2].isalnum()):
        return "next to a symbol or digit (names, paths)"
    if not w.isascii():
        return "non-ASCII"
    if s[m.end():m.end() + 1] in ("'", "’"):
        return "apostrophe after it (dialect)"
    seen, capitalized = doc
    if seen[w.lower()] > 1 and w.lower() in capitalized:
        return "repeated in the text and capitalized somewhere (name guard)"
    if len(w) < 3:
        return "shorter than 3 letters"
    if not w.islower():
        return "capitalized (taken for a name)"
    if w in spell.INFORMAL_PIECES:
        return "informal piece"
    want = (want or "").lower()
    lower, uni = dictionary()[1], counts()
    apostrophe = [w[:i] + "'" + w[i:] for i in range(1, len(w)) if w[:i] + "'" + w[i:] in lower and uni.get(w[:i] + "'" + w[i:], 0) >= spell.APOSTROPHE_MIN]
    if apostrophe:
        return "apostrophe form picked", max(apostrophe, key=lambda c: uni.get(c, 0))
    if spell.COMMON_RULE and len(w) >= spell.COMMON_MIN_LEN and uni.get(w, 0) >= spell.COMMON_UNKNOWN and w not in spell.misspellings():
        return "common on the web, taken as a real word"
    found = {c for c in two_edits(w) if sound_key(c) == sound_key(w)} if len(w) <= spell.LONG_WORD else set()
    found |= {c for c in one_edit(w) if c in lower and not (spell.FIRST_LETTER_RULE and c == w[1:] and w[0] != w[1])}
    if want and want not in found and " " not in want:
        d = DamerauLevenshtein.distance(w, want)
        if "'" in want and want.replace("'", "") != w:
            return "out of reach: apostrophe plus another edit"
        if want not in lower:
            return "fix not in the dictionary"
        if d == 1:
            return "first-letter rule"
        if d == 2:
            return "two edits that don't sound alike" if len(w) <= spell.LONG_WORD else "two edits on a long word"
        return "more than two edits"
    got = candidates(w, words[k - 1].group() if k else "", words[k + 1].group() if k + 1 < len(words) else "")
    if not found and not got:
        return "no dictionary word within reach"
    if got is None:
        return "fix not 20x commoner than the word"
    first = got["words"][0].lower()
    if got["sure"]:
        return ("ranking: another word picked", first) if first != want else "dictionary gives it (lost elsewhere)"
    return "not sure: right word among the choices" if want in [x.lower() for x in got["words"]] else ("ranking: not among the choices", f"{first} first")


def filter_reason(text, sents, g, proposers):
    """The named step that dropped gold edit g, proposed by `proposers` at the shipped settings."""
    from nitpicky_eval.voice import added_tells
    from nitpicky_model.edits import formalizes, swaps_words

    from . import easy_merge as em
    start, r, lg = sentence_at(sents, g)
    s = r["sentence"]
    if covers(s, r["merged edits"], lg):  # made by the tier, dropped by the voice filters
        if capped(s, r["merged"]):
            return "filter: share cap (30% / 6 characters)"
        for e in r["merged edits"]:
            if touches(e, lg):
                old = s[e["start"]:e["end"]]
                if added_tells(old, e["replacement"]):
                    return "filter: AI-tell"
                if formalizes(old, e["replacement"]):
                    return "filter: formalizes casual text"
                if swaps_words(old, e["replacement"]):
                    return "filter: swaps a word"
        return "filter: after merge (other)"
    src = proposers[0]
    mine = [e for e in r[src] if touches(e, lg)]
    taken = lambda: next((f"filter: span taken by another edit ({o})" for o in ("main", "sound head", "possessive head", "easy")
                          if o != src and any(e["start"] < lg["end"] and lg["start"] < e["end"] or e["start"] == lg["start"] for e in r[o])), None)
    if src in ("main", "easy") and any(em.quotes(s[e["start"]:e["end"]]) != em.quotes(e["replacement"]) for e in mine):
        return "filter: quote guard"
    if src == "sound head" and not all(em.sound_ok(s, e) for e in mine):
        return "filter: sound-alike name/hyphen guard"
    if src == "easy":
        before = lambda e: (re.findall(r"[\w']+", s[:e["start"]]) or [""])[-1]
        if not all(em.easy_kind(s[e["start"]:e["end"]], e["replacement"], before(e)) for e in mine):
            return "filter: easy-kind filter"
    if src == "run-on flag":
        return "filter: run-on flag dropped (overlaps a fix, or voice filter)"
    if src == "run-on fixer":
        return "filter: run-on fixer, other edits changed its context"
    return taken() or f"filter: merge (other, {src})"


def source_of(text, item, e):
    """The source whose own edits make edit e, else tidy (spacing, capitals after a new stop)."""
    return next((name for name in ORDER if covers(text, item[name], e)), "tidy")


def attribute(row, sents):
    """(stage, detail) for one row, or (None, "") when nothing was lost."""
    from nitpicky_model.edits import apply_edits, span_edits
    from nitpicky_model.spell import known

    from .github_typo import verdict
    text = row["text"]
    item = {name: item_edits(sents, name) for name in ORDER + ("main low", "easy low", "sound low", "final")}
    output = apply_edits(text, sorted(item["final"], key=lambda e: e["start"]))
    row.update(output=output, verdict=verdict(output, text, row["fixed"]) if text != row["fixed"] else None)
    # The cost side of loosening a step: what each source would add on this text if that step let it through.
    from . import easy_merge as em
    key = lambda e: (e["start"], e["end"], e["replacement"])
    kind = lambda e: em.easy_kind(text[e["start"]:e["end"]], e["replacement"], (re.findall(r"[\w']+", text[:e["start"]]) or [""])[-1])
    row["whatif"] = {"easy kinds widened": any(not kind(e) for e in item["easy"]),
                     "main at low setting": bool({key(e) for e in item["main low"]} - {key(e) for e in item["main"]}),
                     "easy at low setting": any(kind(e) and key(e) not in {key(x) for x in item["easy"]} for e in item["easy low"])}
    if text == row["fixed"]:
        if norm(output) == norm(text):
            return None, ""
        e = span_edits(text, output, keep_spacing=True)[0]
        return f"false alarm: {source_of(text, item, e)}", f"{text[e['start']:e['end']]!r} -> {e['replacement']!r}"
    if row["verdict"] == "fixed":
        return None, ""
    for g in span_edits(text, row["fixed"], keep_spacing=True):
        if covers(text, item["final"], g):
            continue
        detail = f"{text[g['start']:g['end']]!r} -> {g['replacement']!r}"
        proposers = [n for n in ORDER if covers(text, item[n], g)]
        if proposers:
            return filter_reason(text, sents, g, proposers), detail + f" (from {proposers[0]})"
        old = re.findall(r"[A-Za-z']+", text[g["start"]:g["end"]])
        if any(not known(w) for w in old):
            start, r, lg = sentence_at(sents, g)
            new = re.findall(r"[A-Za-z']+", g["replacement"])
            want = new[[known(w) for w in old].index(False)] if len(new) == len(old) else " ".join(new)
            why = dictionary_reason(r["sentence"], lg, want, r["doc"])
            why, note = why if isinstance(why, tuple) else (why, "")
            return "dictionary: " + why, detail + (f" (dictionary: {note})" if note else "")
        changed = [e for e in item["final"] if touches(e, g)]
        if changed:
            return f"fixed differently: {source_of(text, item, changed[0])}", detail + f", made {text[changed[0]['start']:changed[0]['end']]!r} -> {changed[0]['replacement']!r}"
        low = [n for n, key in (("main", "main low"), ("easy", "easy low"), ("sound head", "sound low")) if covers(text, item[key], g)]
        if low:
            return f"below threshold: {low[0]}", detail
        return "never tagged", detail
    extra = [e for e in span_edits(text, output, keep_spacing=True) if not any(touches(e, g) for g in span_edits(text, row["fixed"], keep_spacing=True))]
    e = extra[0] if extra else span_edits(text, output, keep_spacing=True)[0]
    return f"extra change: {source_of(text, item, e)}", f"{text[e['start']:e['end']]!r} -> {e['replacement']!r}"


def diagnose(rows, name):
    from .everyday import score
    tier = run_tier([r["text"] for r in rows], name)
    out = []
    for r, sents in zip(rows, tier):
        r = dict(r)
        r["stage"], r["detail"] = attribute(r, sents)
        out.append(r)
    return {"rows": out, "score": score({r["id"]: r["output"] for r in out}, out)}


def selftest():
    """Our sentences: every lost fix and every false alarm gets exactly one stage, and a fixed item none."""
    rows = [json.loads(l) for l in OWNER.read_text(encoding="utf-8").splitlines()]
    got = {r["id"]: r for r in diagnose(rows, "everyday-selftest")["rows"]}
    assert any(r["stage"] for r in got.values()), "the owner's sentences lose fixes today"
    for r in got.values():
        lost = r["verdict"] != "fixed" if r["text"] != r["fixed"] else norm(r["output"]) != norm(r["text"])
        assert isinstance(r["stage"], (str, type(None))) and bool(r["stage"]) == lost, r
        assert not r["stage"] or r["stage"].split(":")[0] in GROUPS, r["stage"]
    # "Literaly" opens the sentence with a capital, and the dictionary step skips capitalized words (names)
    assert got["owner-2"]["stage"] == "dictionary: capitalized (taken for a name)", got["owner-2"]
    print("selftest ok:", {i: r["stage"] for i, r in got.items() if r["stage"]})


def report(got, baseline):
    """runs/everyday-diagnosis.md: the Python vs CLI scores, loss counts by stage and kind, 10 examples per cell."""
    from .everyday import KINDS, score
    rows, s = got["rows"], got["score"]
    # The CLI baseline may be from another dev build: both are compared on the rows the two builds share (same id and text).
    cli = {(r["id"], r["text"]): r["output"] for r in baseline["rows"]}
    common = [r for r in rows if (r["id"], r["text"]) in cli]
    py_c = score({r["id"]: r["output"] for r in common}, common)
    b = score({r["id"]: cli[r["id"], r["text"]] for r in common}, common)
    same = sum(norm(cli[r["id"], r["text"]]) == norm(r["output"]) for r in common)
    lines = ["# Everyday dev: where each miss is lost", "",
             f"Python tier on this dev ({len(rows)} rows): fixed {s['fixed']:.1f}%, false alarms {s['false_alarm']:.1f}%, score {s['score']:.1f}.", "",
             f"Against the CLI baseline (runs/everyday-baseline.json) on the {len(common)} rows both dev builds share: Python fixed "
             f"{py_c['fixed']:.1f}%, false alarms {py_c['false_alarm']:.1f}%, score {py_c['score']:.1f}; CLI fixed {b['fixed']:.1f}%, "
             f"false alarms {b['false_alarm']:.1f}%, score {b['score']:.1f}. Same output on {same} of {len(common)} rows.", "",
             "| kind (shared rows) | Python fixed / FA | CLI fixed / FA |", "|---|---|---|"]
    s = py_c
    lines += [f"| {k} | {s['kinds'][k]['fixed']:.1f} / {s['kinds'][k]['false_alarm']:.1f} | {b['kinds'][k]['fixed']:.1f} / {b['kinds'][k]['false_alarm']:.1f} |" for k in KINDS]
    cells = defaultdict(list)
    for r in rows:
        if r["stage"]:
            cells[r["stage"], r["kind"]].append(r)
    stages = sorted({st for st, _ in cells}, key=lambda st: (GROUPS.index(st.split(":")[0]), -sum(len(cells[st, k]) for k in KINDS)))
    lines += ["", "## Losses by stage and kind (errors: missed, wrong or partly; twins: false alarms)", "",
              "| stage | " + " | ".join(KINDS) + " | total |", "|---|" + "---|" * (len(KINDS) + 1)]
    for st in stages:
        lines.append(f"| {st} | " + " | ".join(str(len(cells[st, k]) or "") for k in KINDS) + f" | {sum(len(cells[st, k]) for k in KINDS)} |")
    groups = Counter()
    for (st, _), v in cells.items():
        groups[st.split(":")[0]] += len(v)
    lines += ["", "Totals by group: " + ", ".join(f"{g} {groups[g]}" for g in GROUPS if groups[g]), "",
              "## The cost side: correct twins each loosened step would touch (an upper bound on new false alarms)", "",
              "| step loosened | twins touched (of %d) | errors it would also touch (of %d) |" % (
                  sum(r["text"] == r["fixed"] for r in rows), sum(r["text"] != r["fixed"] for r in rows)), "|---|---|---|"]
    for w in rows[0]["whatif"]:
        lines.append(f"| {w} | {sum(r['whatif'][w] for r in rows if r['text'] == r['fixed'])} | "
                     f"{sum(r['whatif'][w] for r in rows if r['text'] != r['fixed'])} |")
    styled = [r for r in rows if r.get("style")]
    if styled:
        styles = list(dict.fromkeys(r["style"] for r in styled))
        alarms = Counter((r["stage"], r["style"]) for r in styled if r["stage"])
        case = Counter(r["style"] for r in styled if r["stage"] and norm(r["output"]).lower() == norm(r["text"]).lower())
        lines += ["", "## Casual twins (correct as written): false alarms by style and stage", "",
                  "| stage | " + " | ".join(styles) + " |", "|---|" + "---|" * len(styles)]
        for st in sorted({st for st, _ in alarms}, key=lambda st: -sum(alarms[st, y] for y in styles)):
            lines.append(f"| {st} | " + " | ".join(str(alarms[st, y] or "") for y in styles) + " |")
        n = Counter(r["style"] for r in styled)
        lines += ["| **changed / all** | " + " | ".join(f"{sum(alarms[st, y] for st, _ in alarms if _ == y)} / {n[y]}" for y in styles) + " |",
                  "| of which only letter case changed | " + " | ".join(str(case[y]) for y in styles) + " |"]
    lines += ["", "## Examples (up to 10 per cell)"]
    for st in stages:
        for k in KINDS:
            if cells[st, k]:
                lines += ["", f"### {st} / {k} ({len(cells[st, k])})", ""]
                for r in cells[st, k][:10]:
                    lines.append(f"- `{r['id']}` {r['detail']}: {r['text']!r} -> got {r['output']!r}" + (f", want {r['fixed']!r}" if r["text"] != r["fixed"] else ""))
    return "\n".join(lines) + "\n", cells


def main():
    rows = [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines()]
    got = diagnose(rows, "everyday-dev")
    Path("runs/everyday-diagnosis.json").write_text(json.dumps({"score": got["score"], "rows": got["rows"]}, indent=1), encoding="utf-8")
    write_report()


def write_report():
    """runs/everyday-diagnosis.md from the saved diagnosis and the current CLI baseline (no model run)."""
    got = json.loads(Path("runs/everyday-diagnosis.json").read_text(encoding="utf-8"))
    md, _ = report(got, json.loads(Path("runs/everyday-baseline.json").read_text(encoding="utf-8")))
    Path("runs/everyday-diagnosis.md").write_text(md, encoding="utf-8")
    print(md.split("## Examples")[0])


if __name__ == "__main__":
    {"selftest": selftest, "main": main, "report": write_report}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
