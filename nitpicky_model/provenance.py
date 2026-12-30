"""Which rule (rules.json id) made a suggestion.

A check is a chain of text steps (the models' edits, spacing, the run-on fixer, the masked-LM check, CAP1, the text rules ...). A Trace follows
the original text through the chain and remembers, for every region that some step changed, the rule of the FIRST step that changed it
(`marks`: [start, end, rule] in the current text; a later step that touches a marked region joins it and keeps its rule, so the suggestion
belongs to the layer it grew from). A change no step claims (a tidy-up of whitespace) is the grammar model's: DEFAULT.

    t = Trace(src)
    t.edits(tagged)          edits {start, end, replacement, rule} on the current text, applied together
    t.step(new, rule)        the text became `new`, by this rule (found by a token diff)
    t.owners()               [(start, end, rule)]: each change from src to the text now, with its rule
    rule_of(owners, s, e)    the rule of the first owner inside [s, e]: how a suggestion (a widened diff of the same texts) finds its rule

The same algorithm is in extension/public/provenance.js and desktop/engine/src/provenance.rs; the three agree on the examples in rules.json.
Nothing here changes any text.
"""
import re
from difflib import SequenceMatcher

DEFAULT = "grammar-model"
_TOKEN = re.compile(r"\s+|\w+(?:['’-]\w+)*|.", re.S)


def diff_groups(src, hyp):
    """[(a, b, c, d)]: src[a:b] became hyp[c:d]. A token diff (whitespace is exact), changes side by side are one group, nothing is widened."""
    a = [m.span() for m in _TOKEN.finditer(src)]
    b = [m.span() for m in _TOKEN.finditer(hyp)]
    a_off = lambda i: a[i][0] if i < len(a) else len(src)
    b_off = lambda j: b[j][0] if j < len(b) else len(hyp)
    matcher = SequenceMatcher(None, [src[s:e] for s, e in a], [hyp[s:e] for s, e in b], autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        g = (a_off(i1), a_off(i2), b_off(j1), b_off(j2))
        if out and out[-1][1] == g[0]:  # next to the one before: one change
            out[-1] = (out[-1][0], g[1], out[-1][2], g[3])
        else:
            out.append(g)
    return out


class Trace:
    def __init__(self, text):
        self.src = self.text = text
        self.marks = []

    def _move(self, new, groups):
        """groups: [((a, b, c, d), rule)] taking self.text to `new`; marks and groups that touch become one mark (the first mark's rule)."""
        items = sorted([(m[0], m[1], m[2], None) for m in self.marks] + [(g[0], g[1], r, g) for g, r in groups], key=lambda i: (i[0], i[1]))
        clusters = []
        for it in items:
            if clusters and it[0] <= clusters[-1][1]:
                clusters[-1][1] = max(clusters[-1][1], it[1])
                clusters[-1][2].append(it)
            else:
                clusters.append([it[0], it[1], [it]])
        out, delta = [], 0
        for a, b, members in clusters:
            grown = sum((g[3] - g[2]) - (g[1] - g[0]) for *_, g in members if g)
            rule = next((m[2] for m in members if m[3] is None), members[0][2])
            out.append([a + delta, b + delta + grown, rule])
            delta += grown
        self.marks, self.text = out, new

    def step(self, new, rule=None):
        if new != self.text:
            self._move(new, [(g, rule or DEFAULT) for g in diff_groups(self.text, new)])

    def edits(self, tagged):
        edits = sorted(tagged, key=lambda e: e["start"])
        out, at, delta, groups = [], 0, 0, []
        for e in edits:
            out += [self.text[at:e["start"]], e["replacement"]]
            c = e["start"] + delta
            groups.append(((e["start"], e["end"], c, c + len(e["replacement"])), e.get("rule") or DEFAULT))
            delta += len(e["replacement"]) - (e["end"] - e["start"])
            at = e["end"]
        self._move("".join(out) + self.text[at:], groups)

    def owners(self):
        # a word that goes leaves a space, which may be on the mark's other side
        at = lambda c, d, near: next((m[2] for m in self.marks if m[0] <= d + near and c <= m[1] + near), None)
        # a word the table took away beside another fix ("reevrt back" -> "revert back" -> "revert"): one change, the table's
        gone = lambda c, d: "phrases" if any(m[2] == "phrases" and m[0] == m[1] and c <= m[0] <= d + 1 for m in self.marks) else None
        return [(a, b, gone(c, d) or at(c, d, 0) or at(c, d, int(c == d)) or DEFAULT) for a, b, c, d in diff_groups(self.src, self.text)]


    def rules(self):
        """The rules of every region that still differs from the first text, sorted: what the apps' suggestions (one per sentence layer or stage
        layer; a layer's edit touching another's is one suggestion) carry between them."""
        spans = diff_groups(self.src, self.text)
        return sorted({r for s, e, r in self.marks if any(s <= d and c <= e for _, _, c, d in spans)})


class _Null:
    """The trace nobody asked for."""
    def step(self, *args): pass
    def edits(self, *args): pass


NULL = _Null()


def rule_of(owners, start, end):
    # the first owner inside the span, else the first it overlaps: a word that goes takes the space before it or the one after
    owners = owners or ()
    return next((r for a, b, r in owners if start <= a and b <= end), None) or next((r for a, b, r in owners if start < b and a < end), DEFAULT)
