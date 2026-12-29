"""Blind preference test: our edit against another system's on the same sentence, in random order, for a person to judge.

Takes sentences where the two systems' outputs differ (at least one changed something), from web text, error-dense text, fiction and
casual writing, and writes a self-contained page: for each, the original and versions A and B; the reader picks "A reads right",
"B reads right", "both fine" or "neither". Choices stay in the page's local storage; "Copy results" puts them on the clipboard as JSON.
The key (which letter was which system) is a separate file, so the page itself never tells.

uv run python -m nitpicky_eval.blind --ours gector-ft-debertabase-g8-e1 --theirs gector-roberta
then open runs/blind_test.html; paste the copied results into runs/blind_results.json and run with --score.
"""
import argparse
import html
import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

from .__main__ import read_lines
from .baselines import BENCHMARKS

SETS = {"cweb-tune": 15, "gmeg-wiki-dev": 10, "voice": 8, "casual": 7}


TOK = re.compile(r"\w+|[^\w\s]")
CLOSE = ",.!?;:%)]"


def tidy(text):
    """Token-joined text ("it 's", "laser - induced", "word ,") back to normal spacing."""
    text = re.sub(r" (?=[,.!?;:%)\]])|(?<=[(\[$]) ", "", text)
    text = re.sub(r" (?=n't\b|'(?:s|re|ve|ll|d|m)\b)", "", text)
    return re.sub(r"(?<=\w) - (?=\w)", "-", text)


def respace(src, out):
    """The other system's edits put back into the source's own spacing: unchanged tokens keep the source's text exactly, changed
    ones take the output's words, tidied. The GECToR port rebuilds text from tokens, so without this its versions give it away."""
    a, b = list(TOK.finditer(src)), list(TOK.finditer(out))
    res, pos = "", 0
    for op, i1, i2, j1, j2 in SequenceMatcher(None, [m.group() for m in a], [m.group() for m in b], autojunk=False).get_opcodes():
        if op == "equal":
            res, pos = res + src[pos:a[i2 - 1].end()], a[i2 - 1].end()
            continue
        start = a[i1].start() if i1 < len(a) else len(src)
        gap = src[pos:start]
        new = tidy(out[b[j1].start():b[j2 - 1].end()]) if j2 > j1 else ""
        if new and new[0] in CLOSE:
            gap = ""
        if i2 > i1:  # replaced or deleted: the source's spacing after them comes with the next part
            res, pos = res + (gap + new if new else ""), a[i2 - 1].end()
        else:  # inserted before token i1
            res, pos = res + gap + new + (" " if new and new[-1] not in "([" and start < len(src) and src[start:start + 1] not in CLOSE
                                           and (gap or new[0] in CLOSE) else ""), start
    return res + src[pos:]


def outputs(model, bench):
    return read_lines(Path(f"runs/{model}.{bench}.filtered.txt"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--score", action="store_true", help="score runs/blind_results.json against the key")
    args = ap.parse_args(argv)
    key_path = Path("runs/blind_test_key.json")
    if args.score:
        key = json.loads(key_path.read_text(encoding="utf-8"))
        picks = json.loads(Path("runs/blind_results.json").read_text(encoding="utf-8"))
        tally = {"ours": 0, "theirs": 0, "both fine": 0, "neither": 0}
        for item, pick in picks.items():
            tally[{"A": key[item]["A"], "B": key[item]["B"]}.get(pick, pick)] += 1
        print(f"{len(picks)} judged: {tally}")
        return
    rng = random.Random(31)
    items, key = [], {}
    for bench, wanted in SETS.items():
        src = read_lines(Path(BENCHMARKS[bench]).with_suffix(".raw.txt")) if bench not in ("voice", "casual") else None
        ours, theirs = outputs(args.ours, bench), outputs(args.theirs, bench)
        if src is None:
            src = read_lines(Path(f"runs/{args.ours}.{bench}.filtered.input.txt"))
        norm = lambda s: " ".join(s.split())
        # An output that differs from the source only in spacing ("3-3" -> "3 - 3", an artifact of the GECToR port rebuilding text
        # from tokens) counts as unchanged, so the test compares grammar decisions, not formatting.
        same = lambda s, o: s.replace(" ", "") == o.replace(" ", "")
        ours = [s if same(s, o) else o for s, o in zip(src, ours)]
        theirs = [s if same(s, o) else respace(s, o) for s, o in zip(src, theirs)]
        candidates = [k for k, (s, a, b) in enumerate(zip(src, ours, theirs)) if not same(a, b) and (norm(a) != norm(s) or norm(b) != norm(s))]
        for k in rng.sample(candidates, min(wanted, len(candidates))):
            item = f"{bench}-{k}"
            pair = [("ours", ours[k]), ("theirs", theirs[k])]
            rng.shuffle(pair)
            key[item] = {"A": pair[0][0], "B": pair[1][0]}
            items.append((item, src[k], pair[0][1], pair[1][1]))
    rng.shuffle(items)
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    rows = "\n".join(
        f'<section data-item="{html.escape(i)}"><p class="n">{n + 1} of {len(items)}</p><p class="orig">{html.escape(s)}</p>'
        f'<p><b>A</b> {html.escape(a)}</p><p><b>B</b> {html.escape(b)}</p><div class="pick">'
        + "".join(f'<button data-v="{v}">{label}</button>' for v, label in (("A", "A reads right"), ("B", "B reads right"),
                                                                            ("both fine", "Both fine"), ("neither", "Neither")))
        + "</div></section>" for n, (i, s, a, b) in enumerate(items))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind test</title><style>
:root{{--bg:#f6f6f3;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e4e4df;--on:#1f7a4d}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141413;--fg:#ececea;--muted:#9a9a94;--card:#1e1e1c;--line:#31312d;--on:#5fc48f}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}}main{{max-width:760px;margin:0 auto;padding:20px 16px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:12px 0}}
.n{{color:var(--muted);font-size:13px;margin:0}}.orig{{color:var(--muted)}}button{{margin:4px 6px 0 0;padding:6px 10px;border-radius:8px;
border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}}button.on{{border-color:var(--on);color:var(--on);font-weight:600}}
</style></head><body><main><h1>Which version reads right?</h1>
<p>Each sentence shows the original (grey) and two corrected versions in random order. Pick the one that fixes it best while still
sounding like the writer. Your picks are saved in this browser; when done, press <b>Copy results</b> and send them back.</p>
{rows}<p><button id="copy">Copy results</button> <span id="count"></span></p></main><script>
const saved = (() => {{ try {{ return JSON.parse(localStorage.getItem('blind') || '{{}}'); }} catch (e) {{ return {{}}; }} }})();
function show() {{ document.querySelectorAll('section').forEach(s => s.querySelectorAll('button').forEach(b =>
  b.classList.toggle('on', saved[s.dataset.item] === b.dataset.v)));
  document.getElementById('count').textContent = Object.keys(saved).length + ' of {len(items)} judged'; }}
document.querySelectorAll('section button').forEach(b => b.onclick = () => {{ saved[b.closest('section').dataset.item] = b.dataset.v;
  try {{ localStorage.setItem('blind', JSON.stringify(saved)); }} catch (e) {{}} show(); }});
document.getElementById('copy').onclick = () => navigator.clipboard.writeText(JSON.stringify(saved));
show();</script></body></html>"""
    Path("runs/blind_test.html").write_text(page, encoding="utf-8")
    print(f"runs/blind_test.html: {len(items)} sentences; key in {key_path}")


def demo():
    assert respace("A laser-induced fire, it's said.", "A laser - induced fire , it 's said .") == "A laser-induced fire, it's said."
    assert respace("I went home we ate.", "I went home . We ate .") == "I went home. We ate."
    assert respace("Again we tried it.", "Again , we tried it .") == "Again, we tried it."
    assert respace("He go to the the shop.", "He goes to the shop .") == "He goes to the shop."
    assert respace("its a (big) deal", "it 's a ( big ) deal") == "it's a (big) deal"
    print("respace self-check passed")


if __name__ == "__main__":
    main()
