"""Independent test: real typo fixes from the GitHub Typo Corpus (Hagiwara and Mita 2020), English prose lines
only (Markdown, reStructuredText, text and README files; code-like lines dropped). Test only: never trained on (DATA_LICENSES.md).

Each pair is the line before and after a commit marked as a typo fix, with 1-3 words changed; the fixed line is the correct twin.
  fixed:        the output matches the human fix
  partly:       closer to the fix than the input was
  wrong:        changed, but no closer
  missed:       left as it was
  false alarm:  the fixed line was changed (it may still hold other slips, so this overcounts a little)
A word-level spelling report (as the extension would show it) runs on every prose typo fix in the corpus.

uv run --extra models python -m nitpicky_eval.github_typo build    -> data/github-typo/prose.jsonl
uv run --extra models python -m nitpicky_eval.github_typo          -> scores
"""
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

CORPUS = Path("data/github-typo/github-typo-corpus.v1.0.0.jsonl.gz")
PROSE = Path("data/github-typo/prose.jsonl")
PROSE_FILES = re.compile(r"(?i)(\.(md|markdown|rst|txt)$|(^|/)(readme|changelog|contributing|license|authors)[^/]*$)")
MARKUP = re.compile(r"^\s*(?:[#>*+-]+|\d+[.)])\s+")
CODE = re.compile(r"[`{}<>|=\\_\[\]~@$^*#]|https?:|www\.|::|\.\w+\(|\w\.\w+\.\w|--")


def prose(text):
    """The line without list or heading markers, or None if it doesn't read as a sentence of prose."""
    t = MARKUP.sub("", text.strip())
    words = t.split()
    if not (6 <= len(words) <= 50) or not t.isascii() or CODE.search(t) or not t[:1].isalpha():
        return None
    if sum(bool(re.fullmatch(r"[a-z]+[,.;:!?]?", w)) for w in words) < 0.6 * len(words):  # mostly ordinary lowercase words
        return None
    return " ".join(words)


def kind(src, tgt):
    from nitpicky_model.spell import known

    from .easy_merge import SOUND
    a, b = src.split(), tgt.split()
    ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    old = " ".join(" ".join(a[i1:i2]) for _, i1, i2, _, _ in ops)
    new = " ".join(" ".join(b[j1:j2]) for _, _, _, j1, j2 in ops)
    strip = lambda s: re.sub(r"[^a-z' ]", "", s.lower()).strip()
    if old.lower() == new.lower():
        return "capital"
    if re.sub(r"[^\w\s]", "", old) == re.sub(r"[^\w\s]", "", new):
        return "punctuation"
    if any(strip(old) in g and strip(new) in g for g in SOUND) or strip(old).replace("'", "") == strip(new).replace("'", ""):
        return "sound-alike"
    if len(ops) == 1 and len(old.split()) == 1 and old.isalpha() and not known(old) and all(known(w) for w in re.findall(r"[A-Za-z']+", new)):
        return "spelling"
    return "word"


def build(n=3000, per_repo=2):
    rng = random.Random(41)
    seen, per, rows = set(), Counter(), []
    with gzip.open(CORPUS, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            for e in c["edits"]:
                if not e.get("is_typo") or e["src"].get("lang") != "eng" or not PROSE_FILES.search(e["src"]["path"]):
                    continue
                src, tgt = prose(e["src"]["text"]), prose(e["tgt"]["text"])
                if not src or not tgt or src == tgt or src in seen or per[c["repo"]] >= per_repo:
                    continue
                a, b = src.split(), tgt.split()
                changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal")
                if not 1 <= changed <= 3:
                    continue
                seen.add(src)
                per[c["repo"]] += 1
                rows.append({"wrong": src, "right": tgt, "repo": c["repo"]})
    rng.shuffle(rows)
    rows = rows[:n]
    for r in rows:
        r["kind"] = kind(r["wrong"], r["right"])
    PROSE.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(seen)} usable prose fixes, kept {len(rows)}: {Counter(r['kind'] for r in rows)} -> {PROSE}")


def gector(texts, name="gector-roberta"):
    """Grammarly's GECToR (the gotutiyan port, as in baselines), on spaCy tokens, put back in the text's own spacing, voice filter on."""
    return gector_loader(name)(texts)


def gector_loader(name="gector-roberta", batch_size=32):
    """Loads GECToR once; returns texts -> corrected texts (nitpicky_eval.speed times it a sentence at a time)."""
    import importlib

    import spacy
    import torch
    from gector.modeling import GECToR
    from transformers import AutoTokenizer

    from nitpicky_model.edits import apply_edits, suggestions

    from .baselines import MODELS
    from .blind import respace
    cfg = MODELS[name]
    run = importlib.import_module("gector.predict")
    import gector.modeling
    from transformers import AutoConfig, AutoModel
    load = gector.modeling.AutoModel.from_pretrained  # build the encoder from its config; the checkpoint holds every weight
    gector.modeling.AutoModel.from_pretrained = lambda n, **kw: AutoModel.from_config(AutoConfig.from_pretrained(n), **kw)
    try:
        model = GECToR.from_official_pretrained(cfg["path"], special_tokens_fix=cfg["special_tokens_fix"], transformer_model=cfg["transformer"],
                                                vocab_path=cfg["vocab"]).eval()
    finally:
        gector.modeling.AutoModel.from_pretrained = load
    tok = AutoTokenizer.from_pretrained(cfg["transformer"], add_prefix_space=True)
    tok.add_special_tokens({"additional_special_tokens": ["$START"]})
    model.config.max_length = 80
    encode, decode = run.load_verb_dict(cfg["verbs"])
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer", "tagger", "attribute_ruler"])

    def correct(texts):
        tokenized = [" ".join(t.text for t in nlp(x)) for x in texts]
        with torch.inference_mode():
            outs = run.predict(model, tok, tokenized, encode, decode, keep_confidence=cfg["keep_confidence"], min_error_prob=cfg["min_error_prob"],
                               batch_size=batch_size, n_iteration=cfg["n_iteration"])
        outs = [x if t.replace(" ", "") == o.replace(" ", "") else respace(x, o) for x, t, o in zip(texts, tokenized, outs)]
        return [" ".join(apply_edits(x, suggestions(x, o)).split()) for x, o in zip(texts, outs)]
    return correct


def verdict(out, wrong, right):
    """fixed / missed / partly / wrong for one output, spacing ignored."""
    from rapidfuzz.distance import Levenshtein
    norm = lambda s: " ".join(s.split())
    dist = lambda x: Levenshtein.distance(norm(x), norm(right))
    return ("fixed" if norm(out) == norm(right) else "missed" if norm(out) == norm(wrong) else
            "partly" if dist(out) < dist(wrong) else "wrong")


def tally(rows, outs):
    norm = lambda s: " ".join(s.split())
    k = defaultdict(Counter)
    for r, w, c in zip(rows, outs[:len(rows)], outs[len(rows):]):
        v = verdict(w, r["wrong"], r["right"])
        for kind_ in (r["kind"], "ALL"):
            k[kind_][v] += 1
            k[kind_]["alarm"] += norm(c) != norm(r["right"])
            k[kind_]["n"] += 1
    return k


def main():
    from nitpicky_model.tagger import Tagger

    from .easy_merge import COMMA_PATH, merge
    from .switch import outputs
    rows = [json.loads(line) for line in PROSE.read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    st = {"keep_confidence": 0.0, "min_error_prob": 0.6}
    verbs = "data/gector/verb-form-vocab.txt"
    cache_path = Path("runs/github-typo.taggers.json")  # model outputs, so a change to the merge or spelling rules rescores in seconds
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    makers = {"base": lambda: outputs(Tagger("data/job-gector/out/debertabase-g8-best", verbs), texts, st),
              "easy": lambda: outputs(Tagger("data/job-gector/out/debertabase-g8-easybig-best", verbs, max_length=128), texts, st),
              "comma": lambda: outputs(Tagger(COMMA_PATH, verbs), texts, st), "gector": lambda: gector(texts), "gector2024": lambda: gector(texts, "gector-2024")}
    for name, make in makers.items():
        if len(cache.get(name, [])) != len(texts):
            cache[name] = make()
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    base, easy, comma = cache["base"], cache["easy"], cache["comma"]
    systems = {"browser model": base, "full browser tier": [merge(t, b, e, True, True, c) for t, b, e, c in zip(texts, base, easy, comma)],
               "Grammarly GECToR": cache["gector"], "GECToR-2024": cache["gector2024"]}
    Path("runs/github-typo.outputs.json").write_text(json.dumps({"rows": rows, **systems}), encoding="utf-8")
    kinds = ["ALL"] + [k for k, _ in Counter(r["kind"] for r in rows).most_common()]
    for name, outs in systems.items():
        k = tally(rows, outs)
        a = k["ALL"]
        print(f"{name:<18} fixed {a['fixed'] / a['n']:.1%}  partly {a['partly'] / a['n']:.1%}  wrong {a['wrong'] / a['n']:.1%}  "
              f"missed {a['missed'] / a['n']:.1%}  false alarms {a['alarm'] / a['n']:.1%}")
        print("   " + " | ".join(f"{kk} {k[kk]['fixed']}/{k[kk]['n']} fixed" for kk in kinds[1:]))
    spelling_report()


def spelling_report():
    """The spelling layer's suggestions against every single-word prose typo fix (nitpicky_eval.spellcheck's measure)."""
    from .spellcheck import report, typos
    pairs = []
    with gzip.open(CORPUS, "rt", encoding="utf-8") as f:
        for line in f:
            for e in json.loads(line)["edits"]:
                if e.get("is_typo") and e["src"].get("lang") == "eng" and PROSE_FILES.search(e["src"]["path"]):
                    src, tgt = prose(e["src"]["text"]), prose(e["tgt"]["text"])
                    if src and tgt:
                        pairs.append((src, tgt))
    report("GitHub Typo Corpus prose typos (independent)", list(typos(pairs)))


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else main()
