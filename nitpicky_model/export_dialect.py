"""Copies shared/dialect.json (the spelling-dialect table, built by dialect_build.py) into extension/public/rules-new.js as one
line between its BEGIN / END dialect table markers, and the same way phrases.json (the rules phrases and name-capitals) and, into spell.js, words.json. The Rust engine reads them itself (include_str), so nothing else is copied.

python -m nitpicky_model.export_dialect
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JS = ROOT / "extension" / "public" / "rules-new.js"


def export():
    table = json.dumps(json.loads((ROOT / "shared" / "dialect.json").read_text(encoding="utf-8")), separators=(",", ":"), ensure_ascii=False)
    assert "`" not in table and "\\" not in table and "${" not in table  # it sits in a JS template literal
    s = JS.read_text(encoding="utf-8")
    new = re.sub(r"(// BEGIN dialect table\n).*?(\n\s*// END dialect table)", lambda m: f"{m[1]}  const DIALECT_JSON = `{table}`;{m[2]}", s, flags=re.S)
    phrases = json.dumps(json.loads((ROOT / "shared" / "phrases.json").read_text(encoding="utf-8")), separators=(",", ":"), ensure_ascii=False)
    assert "`" not in phrases and "\\" not in phrases and "${" not in phrases
    new = re.sub(r"(// BEGIN phrases table\n).*?([^\S\n]*// END phrases table)", lambda m: f"{m[1]}  const PHRASES_JSON = `{phrases}`;\n{m[2]}", new, flags=re.S)
    JS.write_text(new, encoding="utf-8", newline="")
    words = json.dumps(json.loads((ROOT / "shared" / "words.json").read_text(encoding="utf-8")), separators=(",", ":"), ensure_ascii=False)
    assert "`" not in words and "\\" not in words and "${" not in words
    spell = JS.with_name("spell.js")
    new = re.sub(r"(// BEGIN words table\n).*?([^\S\n]*// END words table)", lambda m: f"{m[1]}  const WORDS_JSON = `{words}`;\n{m[2]}", spell.read_text(encoding="utf-8"), flags=re.S)
    spell.write_text(new, encoding="utf-8", newline="")
    print(f"{JS}: {len(table) // 1024} KB table")


if __name__ == "__main__":
    export()
