"""The Python reference's answer for each rule's example, with the rule on and with it off.

extension/public/rules.json holds, per rule, an example {"text", "on", "off"}. `text` is written by hand; `on` and `off` are never written by
hand: `fill` runs the desk tier (and, for a rule both apps have, the browser tier) of the Python reference on the text with nitpicky_model.rules.apply
({id: True}) and ({id: False}) and writes what comes out. The browser tier's output must equal the desk tier's for such a rule, or the example is
changed (the apps' tests compare their own output with the file).
Where the models overlap (several layers fix the same slip, so switching one rule off changes nothing), an example may carry "isolate": ids of the
layers switched off in both runs, so the rule's own part shows. The apps' tests apply the same list. "browser": {text, on, off, isolate, fed} is the browser tier's own example for a rule whose example does not hold there (context: the browser's
masked-LM fixes the word either way, so its example switches the layers that would fix it); the apps' browser tests use it. "tier": "thorough" runs the large
model's merge stage instead (see thorough()). "fed": a main-model proposal for a one-sentence text, used in place of the SE2 answer, for the voice
filters whose edits the shipped models almost never propose (formal tone, size limit, spelling-first): the engines feed the same proposal through their
careful-stage merge (grammar.rs merge_careful, the JS careful path).

The path is `ship build`'s stack for one text at a time: the extension's sentence cut, the SE2 main model and the easy model, the heads, the
spelling layer, the run-on fixer, the voice filters, then the masked-LM check, CAP1 and (desk) MC8, then the text rules (rules_new.apply_text),
with the References cut (rules.split_references) in front. Label probabilities and MLM passes for these few sentences are made here, in memory
(no cache file of the shipped references is read or written; MC8 and the tagger / head caches are this job's own, runs/rules-examples-*).

uv run --extra models python -m nitpicky_eval.rules_examples fill [id,id,...]       (rewrites the examples' on / off in rules.json)
uv run --extra models python -m nitpicky_eval.rules_examples ids                        (rewrites shared/fixtures/rule-ids.json: each example's on-run suggestions with their rule ids)
uv run --extra models python -m nitpicky_eval.rules_examples try "<text>" [id,id,...] (prints the text under each rule on and off; no file written)
"""
import json
import os
import re
import sys
from pathlib import Path

from nitpicky_model import provenance, rules, rules_new

TAG = "rules-examples.se2"
STOP = re.compile(r"[.!?][\"')\]]*\s+$")


class Session:
    """The desk and browser tiers of the Python reference, models loaded once, for a pool of texts (and the bodies of those with a References list)."""

    def __init__(self, texts):
        os.environ["EVERYDAY_NO_SAVE"] = "1"  # label probabilities for these sentences stay in memory
        from nitpicky_model import spell

        from . import consolidate as c
        from . import easy_merge as em
        from . import everyday_flags as ef
        from . import everyday_mlm as m
        from . import everyday_t6 as t6
        from . import mc8, ship
        self.c, self.em, self.ef, self.m, self.mc8, self.ship, self.spell, self.t6 = c, em, ef, m, mc8, ship, spell, t6
        mc8.CACHE = Path("runs/rules-examples-mc8.json")
        self.at = {}  # (text, References rule on) -> (index of the text actually run, tail to put back)
        pool = []
        for t in texts:
            body, tail = rules.split_references(t)
            for key, (run, rest) in (((t, True), (body, tail)), ((t, False), (t, ""))):
                if run not in pool:
                    pool.append(run)
                self.at[key] = (pool.index(run), rest)
        self.tier = None
        self.use("desk")
        self.p = ef.prepare([{"text": t} for t in pool], TAG)
        self.poss = em.possessive_edits(self.p["name"], self.p["flat"])
        self.first = [0]
        for cut in self.p["cut"]:
            self.first.append(self.first[-1] + len(cut))
        self.props, self.rw = {}, {}

    def use(self, tier):
        """The tier's stack (consolidate.setup / ship.configure's switches, without the 1.3 GB label files)."""
        if tier == self.tier:
            return
        self.tier = tier
        self.ship.configure(tier)
        self.t6.adopted(browser=tier == "browser")
        self.mc8.CACHE = Path("runs/rules-examples-mc8.json")

    def sentence_stage(self, t, fed=None):
        """ef.outputs for the pool's text t (easy_merge.merge per sentence, the voice filters, the run-on flags), under the switches as set."""
        from nitpicky_model.edits import apply_edits, suggestions

        from .everyday_diagnose import shift, with_flags
        em, p = self.em, self.p
        text, doc, final = p["texts"][t], self.em.document([p["texts"][t]]), []
        for j, (start, s) in enumerate(p["cut"][t]):
            k = self.first[t] + j
            after = bool(STOP.search(text[:start]))
            trace = provenance.Trace(s)
            merged = em.merge(s, p["main"][k] if fed is None else fed, p["easy"][k], True, True, quote_guard=True, sound=p["sound"][k], possessive=self.poss[k], doc=doc,
                              spell_guard=True, after_stop=after, trace=trace)
            flagged = em.case_rules(with_flags(merged, em.runons().flags), bool(doc[1]), after)
            fixes = suggestions(s, merged, trace.owners())
            same = lambda a, b: (a["start"], a["end"], a["replacement"]) == (b["start"], b["end"], b["replacement"])
            flags = [{**e, "rule": "long-sentences"} for e in suggestions(s, flagged)
                     if not any(same(e, f) or e["start"] < f["end"] and f["start"] < e["end"] for f in fixes)]
            final += shift(fixes + flags, start)
        final.sort(key=lambda e: e["start"])
        return apply_edits(text, final), text, final

    def run(self, text, tier, overrides, fed=None):
        """The final text for `text` on the tier with the overrides applied."""
        return self.traced(text, tier, overrides, fed)[0]

    def traced(self, text, tier, overrides, fed=None):
        """(final text, suggestions) for `text` on the tier with the overrides applied: the suggestions are the diff from the writer's text to the
        text before the References list is put back, each with "rule", the id of the layer that made it (provenance.py)."""
        from nitpicky_model.edits import span_edits
        self.use(tier)
        with rules.apply(overrides):
            index, tail = self.at[(text, rules.ON["references"])]
            out, src, fixes = self.sentence_stage(index, fed)
            trace = provenance.Trace(src)
            trace.edits(fixes)
            m = self.m
            k = m.key(src, out)
            if k not in self.props:
                self.props[k] = m.propose(out, *m.free_spans(src, out), has_caps=any(ch.isupper() for ch in out))
            if k not in self.rw:
                spans = [(it["s"], it["e"]) for it in self.props[k]["real"] if it["cls"] == "real" and it["cands"]]
                self.rw[k] = {f"{a},{b}": q for (a, b), q in m.rw_probs(out, spans).items()} if spans else {}
            pairs = [(src, out)]
            with rules.apply({"missing-words": False}):  # the MLM's replacements, then its inserts: two rules
                replaced = self.c.with_mlm(pairs, self.props, self.rw)
            trace.step(replaced[0], "real-words")
            inserted = self.c.with_mlm(pairs, self.props, self.rw)
            trace.step(inserted[0], "missing-words")
            final = self.c.final(tier, pairs, inserted)
            trace.step(final[0], "cap1")
            if tier == "desk":
                final = self.mc8.stack(final)
                trace.step(final[0], "missing-words")
            done = rules_new.apply_text(src, final[0], trace=trace)
            owners = trace.owners()
            self.rules_made = trace.rules()  # every layer whose change is in the text: what the apps' separate suggestions carry between them
            return done + tail, [{**e, "rule": provenance.rule_of(owners, e["start"], e["end"])} for e in span_edits(src, done, keep_spacing=True)]


def thorough(session, text, overrides):
    """The Thorough tier's main stage for one text, for a rule whose example says "tier": "thorough" ("dialect", which only that tier has; also rules the Standard stack never gets to show,
    because its models propose no such edit): the large model (G22) proposes, easy_merge.merge
    runs with voice_guard=True as consolidate.setup("thorough") makes it, then the voice filters. No heads, no spelling layer, no text stage: the rule
    acts inside merge, on the main model's own edits."""
    from nitpicky_model.edits import apply_edits, suggestions
    from nitpicky_model.tagger import Tagger

    from . import consolidate as c
    from .everyday_diagnose import sentences, shift
    if not hasattr(session, "g22"):
        session.g22 = Tagger(c.G22, session.ef.VERBS)
    em, doc, final = session.em, session.em.document([text]), []
    with rules.apply(overrides):
        for start, s in sentences([text])[0]:
            edits = session.g22.correct([s], keep_confidence=session.ef.SHIPPED[0], min_error_prob=session.ef.SHIPPED[1])[0]
            base = apply_edits(s, sorted(edits, key=lambda e: e["start"]))
            merged = em.merge(s, base, None, False, False, quote_guard=True, voice_guard=True, doc=doc, after_stop=bool(STOP.search(text[:start])))
            final += shift(suggestions(s, merged), start)
    return apply_edits(text, sorted(final, key=lambda e: e["start"]))


def example_for(rule, tier):
    """The example's keys for a tier: the file's example, with the optional "browser" part laid over it on the browser tier (a rule whose
    example does not hold there, e.g. context, gets its own text, on / off and keys)."""
    ex = rule.get("example", {})
    base = {k: v for k, v in ex.items() if k != "browser"}
    return {**base, **ex.get("browser", {})} if tier == "browser" else base


def texts_of(rule):
    ex = rule["example"]
    return [ex["text"]] + ([ex["browser"]["text"]] if "text" in ex.get("browser", {}) else [])


def both(session, text, rule):
    """{tier: (on, off)} for one rule on the tiers it is in: the desk tier's, and the browser tier's too when it is in the browser. `text` is the
    desk text; the browser tier runs its own text if the example has a "browser" part (else the same text; the two must agree)."""
    i = rule["id"]
    got = {}
    if rule.get("example", {}).get("tier") == "thorough":
        alone = {j: False for j in rule["example"].get("isolate", [])}
        res = (thorough(session, text, {**alone, i: True}), thorough(session, text, {**alone, i: False}))  # one merge stage, the same in both apps
        return {"desk": res, **({"browser": res} if "browser" in rule["apps"] else {})}
    for tier in ("desk", "browser"):
        if tier == "browser" and "browser" not in rule["apps"]:
            continue
        ex = example_for(rule, tier)
        alone = {j: False for j in ex.get("isolate", [])}  # layers that would fix the same thing, switched off so this rule's part shows
        t = ex["text"] if tier == "browser" and "browser" in rule.get("example", {}) else text
        got[tier] = (session.run(t, tier, {**alone, i: True}, ex.get("fed")), session.run(t, tier, {**alone, i: False}, ex.get("fed")))
    return got


IDS_JSON = Path("shared/fixtures/rule-ids.json")


def ids_of(session, rule):
    """{tier: {"suggestions": [[start, end, replacement, rule id], ...], "rules": [id, ...]}}: the suggestions of the rule's example with the rule on
    (and the example's isolate and fed keys applied), on each tier the rule is in, and every rule that made a change in it (the apps' suggestions
    are one per layer where the reference's diff joins them, so the JS and Rust tests compare the sorted ids). The Thorough tier's one example
    (dialect) is a merge stage with no text stage; it has no entry."""
    if rule["example"].get("tier") == "thorough":
        return {}
    got = {}
    for tier in ("desk", "browser"):
        if tier == "browser" and "browser" not in rule["apps"]:
            continue
        ex = example_for(rule, tier)
        alone = {j: False for j in ex.get("isolate", [])}
        t = ex["text"] if tier == "browser" and "browser" in rule.get("example", {}) else rule["example"]["text"]
        _, found = session.traced(t, tier, {**alone, rule["id"]: True}, ex.get("fed"))
        got[tier] = {"suggestions": [[e["start"], e["end"], e["replacement"], e["rule"]] for e in found], "rules": session.rules_made}
    return got


def fill_ids():
    allr = rules.load()
    session = Session([t for r in allr for t in texts_of(r)])
    out = {r["id"]: ids_of(session, r) for r in allr}
    IDS_JSON.parent.mkdir(exist_ok=True)
    IDS_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for i, v in out.items():
        print(i, {t: e["rules"] for t, e in v.items()})


def fill(only=None):
    got = rules.load()
    chosen = [r for r in got if not only or r["id"] in only]
    session = Session([t for r in chosen for t in texts_of(r)])
    for r in chosen:
        res = both(session, r["example"]["text"], r)
        on, off = res["desk"]
        flag = "" if on != off else "   SAME on and off"
        if "browser" in res and "browser" not in r["example"] and res["browser"] != res["desk"]:
            flag += f"   BROWSER differs: {res['browser']}"
        print(f"{r['id']:16s} on  {on!r}\n{'':16s} off {off!r}{flag}", flush=True)
        r["example"]["on"], r["example"]["off"] = on, off
        if "browser" in r["example"]:  # the browser tier's own example
            r["example"]["browser"]["on"], r["example"]["browser"]["off"] = res["browser"]
    if not only or len(chosen) == len(got):
        pass
    rules.RULES_JSON.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def show(text, ids):
    got = {r["id"]: r for r in rules.load()}
    session = Session([text])
    base = session.run(text, "desk", {})
    print("default      ", repr(base))
    for i in ids or sorted(got):
        rule = got.get(i) or {"id": i, "apps": ["browser", "desktop"]}
        rule = {**rule, "example": {k: v for k, v in rule.get("example", {}).items() if k != "browser"}}  # try: one text, whatever the tier
        res = both(session, text, rule)
        for tier, (on, off) in res.items():
            print(f"{i:16s} {tier:7s} on  {on!r}\n{'':24s} off {off!r}" + ("   <- differs" if on != off else ""), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ids":
        fill_ids()
    elif cmd == "fill":
        fill(set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None)
    elif cmd == "try":
        show(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else [])
