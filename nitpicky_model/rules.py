"""The Python side of "Customize rules". extension/public/rules.json lists every rule the apps show, in display order;
each id maps to the switch the Python reference already has (a spelling flag, a guard, a layer), or to one of ON's, the switches this
module added where the reference had none. An override is {id: bool}; a rule's effective value is overrides[id] ?? default; an id the file
doesn't have (a rule removed or renamed since the setting was stored) is ignored.

    load()                list of rule dicts, in display order
    effective(overrides)  {id: bool} for every rule
    apply(overrides)      context manager: sets the switches named in overrides (only those, so no overrides = today's behaviour) and
                          puts every one back on exit
    PY_SWITCHES           {id: set(bool)}  (inside apply() they are restored on exit; outside it they stay set)
    PY_VALUES             {id: get() -> bool}
    split_references(t)   the References cut's Python reference (llm-engine.js and check.rs cut there; ship.py has no such cut)

Nothing heavy is imported here: a switch imports the module it sets when it is first used.
"""
import json
from contextlib import contextmanager
from pathlib import Path

RULES_JSON = Path(__file__).resolve().parent.parent / "extension" / "public" / "rules.json"

# Switches the reference lacked, True = the shipped behaviour. Read by easy_merge (merge, spelling_edits), spell.candidates, runons,
# everyday_mlm (apply_decisions, skipped), mc8.stack and edits.suggestions.
ON = {k: True for k in (
    "grammar-model", "easy-model", "soundalike", "possessive", "spelling", "spacing", "real-words", "missing-words", "run-ons", "long-sentences",
    "chat-words", "inline-code", "identifiers", "names", "repeated-terms", "dropped-g", "quote-marks", "dialect", "references",
    "change-limit", "ai-words", "formal-tone", "word-swaps")}


def load():
    return json.loads(RULES_JSON.read_text(encoding="utf-8"))


def effective(overrides):
    """{id: bool} for every rule: the override if it is a bool, else the default. Unknown ids are dropped."""
    return {r["id"]: overrides[r["id"]] if isinstance(overrides.get(r["id"]), bool) else r["default"] for r in load()}


# ---------------------------------------------------------------------------------------------------------------- the switches
_undo = None  # inside apply(): the restore steps, last in first out


def _keep(container):
    """Remember a dict or set so apply() can put it back as it was."""
    if _undo is not None:
        old = container.copy()
        _undo.append(lambda: (container.clear(), container.update(old)))


def _keep_attr(module, name):
    if _undo is not None:
        old = getattr(module, name)
        _undo.append(lambda: setattr(module, name, old))


SWITCHES = {}  # id -> (get, set)


def _add(i, get, put):
    SWITCHES[i] = (get, put)


def _dict_cell(i, load_dict, key):
    def put(v):
        d = load_dict()
        _keep(d)
        d[key] = v
    _add(i, lambda: bool(load_dict()[key]), put)


def _spell():
    from nitpicky_model import spell
    return spell


def _rules_new():
    from nitpicky_model import rules_new
    return rules_new.RULES


def _em():
    from nitpicky_eval import easy_merge
    return easy_merge


for i in ON:
    _dict_cell(i, lambda: ON, i)

# spell.FLAGS: the adopted spelling flags (PF1)
for i, flag in (("lower-guard", "lower_guard"), ("final-stop", "final_stop"), ("quoted", "quoted"), ("affix", "affix"), ("risky", "risky"),
                ("context", "context"), ("channel", "channel"), ("spell-first", "spell_first"), ("capitals", "capitals")):
    _dict_cell(i, lambda: _spell().FLAGS, flag)

# rules_new.RULES: the rules of rules_new.py and gates
for i, name in (("bracket", "bracket"), ("title", "title"), ("overreg", "overreg"), ("semi", "semi"), ("contractions-missing-apostrophe", "contractions_missing_apostrophe"), ("phrases", "phrases"), ("name-capitals", "name_capitals"), ("split", "split"), ("too", "too"),
                ("dup", "dup"), ("than", "than"), ("spelling-dialect", "spelling_dialect"), ("oxford-comma", "oxford_comma"), ("no-oxford-comma", "no_oxford_comma"), ("gate-cap", "gate_cap"), ("gate-an", "gate_an"), ("gate-repeat", "gate_repeat"),
                ("gate-comma", "gate_comma")):
    _dict_cell(i, _rules_new, name)

# easy_merge's own switches
_dict_cell("split-stops", lambda: _em().SPLIT_STOPS, "on")
_dict_cell("stray-quote", lambda: _em().QUOTE_TRAIL, "on")


def _contractions(v):
    _keep_attr(_em(), "FIX_CONTRACTIONS")
    _em().FIX_CONTRACTIONS = v


_add("contractions", lambda: _em().FIX_CONTRACTIONS, _contractions)


def _sp_part(i, part, also=None):
    """spell.SP holds the spelling layer's precision parts (a set); `also` is a second switch set with it (FLAGS key)."""
    def put(v):
        sp = _spell().SP
        _keep(sp)
        (sp.add if v else sp.discard)(part)
        if also:
            _keep(_spell().FLAGS)
            _spell().FLAGS[also] = v
    _add(i, (lambda: _spell().FLAGS[also]) if also else (lambda: part in _spell().SP), put)


_sp_part("web-words", "common")
_sp_part("abbreviations", "vowelless")
_sp_part("foreign", "foreign_text", also="foreign")  # the flag (a sentence in another language) and the whole-message check


def _cap1(v):
    """CAP1's part "i_start" in consolidate.final's set (OVERRIDE["CAP"] over spell.CAP1 | CAP2)."""
    from nitpicky_eval import consolidate as c
    spell = _spell()
    _keep(c.OVERRIDE)
    parts = set(c.OVERRIDE.get("CAP", spell.CAP1 | spell.CAP2))
    c.OVERRIDE["CAP"] = (parts | {"i_start"}) if v else (parts - {"i_start"})


def _cap1_value():
    from nitpicky_eval import consolidate as c
    spell = _spell()
    return "i_start" in c.OVERRIDE.get("CAP", spell.CAP1 | spell.CAP2)


_add("cap1", _cap1_value, _cap1)

PY_SWITCHES = {i: put for i, (get, put) in SWITCHES.items()}
PY_VALUES = {i: get for i, (get, put) in SWITCHES.items()}


@contextmanager
def apply(overrides):
    """The overrides' switches set for the block (unknown ids and non-bool values are ignored), and put back after it, also on an error."""
    global _undo
    outer, _undo = _undo, []
    try:
        for i, v in overrides.items():
            if i in PY_SWITCHES and isinstance(v, bool):
                PY_SWITCHES[i](v)
        yield
    finally:
        for undo in reversed(_undo):
            undo()
        _undo = outer


# ---------------------------------------------------------------------------------------------------------------- the References cut
def split_references(text):
    """(body, tail): the tail starts at the first sentence that is just "References" (llm-engine.js checkParts, check.rs checked_parts and
    stage_text: a reference list is never read, by the sentence stage or the text stage); no tail when the rule is off or there is none.
    The cut is the extension's own sentence cut, run in node."""
    if not ON["references"]:
        return text, ""
    from nitpicky_eval.everyday_diagnose import sentences
    for start, s in sentences([text])[0]:
        if s.lower() == "references":
            return text[:start], text[start:]
    return text, ""
