"""spaCy's English tokenizer rules (en_core_web_sm 3.8, the tagger's word splitter) as JSON for the extension.

Writes extension/tokenizer-rules.json: the prefix, suffix, infix and URL patterns, converted from Python's regex syntax to
JavaScript's (u flag): \\UXXXXXXXX escapes, Unicode \\w and \\d, identity escapes JavaScript rejects, and the inline (?u) flag; plus the
1,347 special cases ("don't" -> "do" "n't"). extension/word-split.js applies them with spaCy's documented algorithm, and
nitpicky_model/test_wordsplit_parity.py checks the result against spaCy itself.

uv run --extra models python -m nitpicky_model.export_tokenizer
"""
import json
from pathlib import Path

from nitpicky_eval.grammar import annotator

OUT = Path("extension/public/tokenizer-rules.json")
SYNTAX = set("^$\\.*+?()[]{}|/")


def to_js(pattern):
    """A Python regex as a JavaScript one for the u flag."""
    out, i, in_class = [], 0, False
    pattern = pattern.replace("(?u)", "")
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            nxt = pattern[i + 1]
            if nxt == "U":  # \U0001F600
                out.append("\\u{" + pattern[i + 2:i + 10].lstrip("0") + "}")
                i += 10
                continue
            if nxt == "u":
                out.append(pattern[i:i + 6])
                i += 6
                continue
            if nxt == "w":
                out.append("\\p{L}\\p{N}_" if in_class else "[\\p{L}\\p{N}_]")
            elif nxt == "d":
                out.append("\\p{Nd}" if in_class else "\\p{Nd}")
            elif nxt in "sSWDbB" or nxt.isdigit():
                out.append(pattern[i:i + 2])
            elif nxt in SYNTAX or (nxt == "-" and in_class):
                out.append(pattern[i:i + 2])
            else:  # \' \! \" and \- outside a class: plain characters in JavaScript's u mode
                out.append(nxt)
            i += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
        elif ch == "]" and in_class:
            in_class = False
        out.append(ch)
        i += 1
    return "".join(out)


def main():
    tok = annotator().nlp.tokenizer
    rules = {text: [t[65] for t in pieces] for text, pieces in tok.rules.items()}  # 65 is ORTH
    data = {"prefix": to_js(tok.prefix_search.__self__.pattern), "suffix": to_js(tok.suffix_search.__self__.pattern),
            "infix": to_js(tok.infix_finditer.__self__.pattern), "url": to_js(tok.url_match.__self__.pattern), "rules": rules,
            "source": "spaCy 3.8 en_core_web_sm tokenizer rules (MIT License, Explosion AI)"}
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{OUT}: {len(rules)} special cases, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
