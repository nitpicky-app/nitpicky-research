"""The spelling layer's data for the extension: SCOWL's US and British large lists, web counts, web word pairs and
Wikipedia's common misspellings, as one spelling.json next to the model (about 35 MB; loaded by extension/spell.js). The settings
travel with it, so the extension uses exactly the Python layer's (nitpicky_model/spell.py). So do "Everyday mistakes"' adopted
flags (spell.PORTED, each as spell.FLAGS has it), the chat abbreviations flag 8 skips, and flag 13's error model (data/spell_channel.json:
`uv run python -m nitpicky_eval.everyday_flags build_channel`), which adds about 40 KB. `use` (spell.uses(), data/spell_use.json: scripts/spell_real.py) and `listed` add about 2.6 MB, 1 MB compressed.

With --sp1 the file also carries SP1 and BF1, which an older folder (browser2-heads) must not get, since they change
the answers: `sp` (spell.SP1, the desktop's) and `sp_browser` (spell.SP_BROWSER, the extension's), each {part: on}, with `sp_common` and
`sp_foreign_min`, and `bf` ({agree_case, keep_rerank, rerank_order: on, k, w, clamp}: BF1 and its rerank constants). The engines read
the set of their own tier; a file without these keys is SP0 and BF off, as before.

uv run python -m nitpicky_model.export_spelling data/onnx/browser2-heads
uv run python -m nitpicky_model.export_spelling data/onnx/se2-heads --sp1

With --mlm the folder also gets mlm.json (what the Rust / JS engines
cannot rebuild from spelling.json: the skip list, the sound-alike groups, SCOWL's US-only and British-only words) and mlm-tokenizer.json
(RoBERTa's vocabulary: distilroberta-base's, the same as the detector's). The graphs themselves (mlm.f16.onnx / mlm.onnx,
detector.f16.onnx / detector.onnx) are copied by hand: data/onnx/bm2 (fp16), data/onnx/mlm/model.onnx and data/onnx/bm1/detector.onnx (fp32).
uv run --no-sync python -m nitpicky_model.export_spelling data/onnx/se2-heads --mlm
"""
import json
import sys
from pathlib import Path

from . import spell


def export(out, sp1=False):
    words = sorted(set(spell.find("us").read_text(encoding="utf-8").split()) | set(spell.find("gb").read_text(encoding="utf-8").split()))
    doc = {"words": words, "counts": spell.counts(), "pairs": spell.pairs(), "misspellings": sorted(spell.misspellings()),
           "settings": {k: getattr(spell, k) for k in ("SPLIT_PAIR_MIN", "TWO_EDIT_EXTRA", "TWO_EDIT_MIN_COUNT", "SOUND_BONUS", "RATIO_MIN",
                                                        "CHOICE_MIN_COUNT", "APOSTROPHE_MIN", "COMMON_RULE", "COMMON_MIN_LEN",
                                                        "FIRST_LETTER_RULE", "COMMON_UNKNOWN", "LEXICON_MIN", "LONG_EDITS_AT",
                                                        "CHANNEL_COMMON_MIN_LEN", "FREQ_WEIGHT", "CONTEXT_WEIGHT", "CONTEXT_FLOOR",
                                                        "RISKY_GAP", "FOREIGN_MIN", "FOREIGN_SHARE", "START_USE")},  # PF1
           "informal": sorted(spell.INFORMAL_PIECES), "flags": {f: spell.FLAGS[f] for f in sorted(spell.PORTED)}, "chat": sorted(spell.CHAT)}
    # What spell.js and spell.rs port is the adopted setting of each knob; another value would need porting first.
    assert spell.SPELL_FIRST == "nonword" and spell.CHANNEL_MARGIN == 0 and spell.CONTEXT_PAIRS == 0, "only the adopted knobs are ported"
    assert not {f for f, on in spell.FLAGS.items() if on} - spell.PORTED, "a flag that is on isn't ported"  # ratio, margin, starts...
    assert spell.KEEP_GATE > 1 and not spell.CHAT_EXTRA, "the keep gate and trial slang aren't ported"
    if sp1:
        parts = ("common", "vowelless", "foreign_text", "listed_caps", "real", "starts", "used", "listed", "terms", "ending", "closer", "inflect", "irregular", "mined")  # "derived" and "repeat" were measured, not adopted, and are not ported
        assert not (set(spell.SP1) | set(spell.SP_BROWSER)) - set(parts) and set(spell.BF1) <= {"agree_case", "keep_rerank", "rerank_order"}
        doc["sp"], doc["sp_browser"] = ({p: p in s for p in parts} for s in (spell.SP1, spell.SP_BROWSER))
        if {"real", "starts", "used", "terms"} & (spell.SP1 | spell.SP_BROWSER):
            doc["use"] = json.loads(spell.find("use").read_text(encoding="utf-8"))
        if "listed" in spell.SP1 | spell.SP_BROWSER:
            doc["listed"] = spell.listed()
        if "mined" in spell.SP1 | spell.SP_BROWSER:
            doc["mined"] = json.loads(spell.find("mined").read_text(encoding="utf-8"))
        doc["sp_common"], doc["sp_foreign_min"] = spell.SP_COMMON, spell.SP_FOREIGN_MIN
        doc["bf"] = {**{f: f in spell.BF1 for f in ("agree_case", "keep_rerank", "rerank_order")},
                     "k": spell.RERANK_K, "w": spell.RERANK_W, "clamp": spell.RERANK_CLAMP}
    if doc["flags"]["channel"]:
        channel = spell.channel()
        doc["channel"] = {"edits": channel["edits"], "chars": channel["chars"]}
    path = Path(out) / "spelling.json"
    # A new file, not a write through it: model folders elsewhere (a trial setup, tests) may be hard links to the old one.
    tmp = path.with_suffix(".json.new")
    tmp.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
    print(f"{path}: {path.stat().st_size / 2**20:.1f} MB, {len(words)} words, {len(doc['counts'])} counts, {len(doc['pairs'])} pairs")


def export_mlm(out):
    import shutil

    from nitpicky_eval import everyday_mlm as m
    from nitpicky_eval.easy_merge import SOUND
    us, gb = m.dialects()
    doc = {"skip": sorted(m.SKIP), "sound": [sorted(g) for g in SOUND], "us_only": sorted(us), "gb_only": sorted(gb)}
    path = Path(out) / "mlm.json"
    path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    shutil.copyfile(m.RW_HEAD / "tokenizer.json", Path(out) / "mlm-tokenizer.json")
    print(f"{path}: {path.stat().st_size / 2**10:.0f} KB, {len(doc['skip'])} skip words, {len(us)} US-only, {len(gb)} GB-only")


if __name__ == "__main__":
    if "--mlm" in sys.argv:
        export_mlm(sys.argv[1])
    else:
        export(sys.argv[1], "--sp1" in sys.argv)
