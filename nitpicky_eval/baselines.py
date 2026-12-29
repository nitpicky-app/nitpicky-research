"""Run a baseline over a benchmark and score it. Progress is saved, so a stopped run resumes.

uv run python -m nitpicky_eval.baselines --model coedit-large --benchmark conll14
"""
import argparse
import ctypes
import json
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from nitpicky_model.edits import PROMPTS, apply_edits, decode, parse_edit_lines, suggestions

from .__main__ import main as evaluate, read_lines
from .grammar import read_m2

BENCHMARKS = {
    "conll14": "data/conll14/conll14st-test-data/noalt/official-2014.combined.m2",
    "bea19-dev": "data/wi_locness/wi+locness/m2/ABCN.dev.gold.bea19.m2",
    "casual": "data/style_sources/casual_nochange.m2",  # the same idea on modern casual writing; see nitpicky_data/casual_set.py
    "voice": "eval_sets/voice_nochange.m2",  # intentional style that should come back unchanged
    # Held out: score final candidates only, once (nitpicky_eval/cweb.py). Website text with few errors.
    "cweb-test": "data/heldout/cweb/cweb-test.m2",
    "gmeg-wiki": "data/heldout/gmeg/gmeg-wiki-test.m2",  # held out too: native formal text, four annotators
    # For tuning: 2,000 CWEB dev sentences. Its other 4,729 are training data (data/cweb-train.jsonl).
    "cweb-tune": "data/heldout/cweb/cweb-tune.m2",
    "gmeg-wiki-dev": "data/heldout/gmeg/gmeg-wiki-dev.m2",  # error-dense tuning set (Wikipedia, four annotators)
}
# Token limits are above each model card's example so long sentences aren't cut off and scored as deletions.
MODELS_BASE_RESTRAINT = {"kind": "tagger", "path": "data/job-gector/out/deberta-restraint", "verbs": "data/gector/verb-form-vocab.txt",
                         "keep_confidence": 0.0, "min_error_prob": 0.6}
MODELS = {
    "coedit-large": {
        "kind": "t5", "repo": "grammarly/coedit-large", "revision": "5637bcdf9d8d4419f97c8cfea36f7d35c79232b6",
        "prefix": "Fix grammatical errors in this sentence: ", "generate": {"max_new_tokens": 512},
    },
    "gec-t5-small": {
        "kind": "t5", "repo": "Unbabel/gec-t5_small", "revision": "c958d53bfbce19c87342b69fc6bcaba7303d076f",
        "prefix": "gec: ", "generate": {"max_new_tokens": 512, "num_beams": 5, "early_stopping": True},
    },
    "loqira-0.8b": {
        "kind": "gguf", "repo": "loqira/Qwen3.5-0.8B-GEC-KAZ-RUS-ENG", "revision": "ced469768d40dffc899fe459efb66a4a07aeabee",
        "file": "Qwen3.5-0.8B-GEC-KAZ-RUS-ENG.Q4_0.gguf",
        "system": "Отформатируй текст голосового ввода: расставь пунктуацию и заглавные буквы, разбей на абзацы, "
                  "исправь опечатки и орфографические ошибки. Сохрани язык, слова и смысл, ничего не добавляй от себя.",
    },
    # Our own runs, downloaded from the private repo that training/train.py publishes to.
    "nitpicky-rewrite-final": {"kind": "gguf", "path": "data/models/nitpicky-rewrite.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-edits-final": {"kind": "gguf", "path": "data/models/nitpicky-edits.Q8_0.gguf", "format": "edits"},
    "nitpicky-rewrite-best": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-best.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-edits-best": {"kind": "gguf", "path": "data/models/nitpicky-edits-best.Q8_0.gguf", "format": "edits"},
    "nitpicky-v2": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-v2.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-1.7b-v2": {"kind": "gguf", "path": "data/models/nitpicky-1.7b-rewrite-v2.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-v3": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-v3.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-learner": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-learner.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-mix": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-mix.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-c4": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-c4.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-mixfix": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-mixfix.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-learnerfix": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-learnerfix.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-learnerclean": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-learnerclean.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-scale-a-ft": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-scale-a-ft.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-full-wi": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-full-wi.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-full-wi-low": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-full-wi-low.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-full": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-full.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-scale-a": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-scale-a.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-distill": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-distill.Q8_0.gguf", "format": "rewrite"},  # scale A, vote targets
    "nitpicky-scale-b": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-scale-b.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-learnertarget": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-learnertarget.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-mixclean": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-mixclean.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-open": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-open.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-c4mix": {"kind": "gguf", "path": "data/models/nitpicky-rewrite-c4mix.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-1.7b-learner": {"kind": "gguf", "path": "data/models/nitpicky-1.7b-rewrite-learner.Q8_0.gguf", "format": "rewrite"},
    "nitpicky-dpo": {"kind": "gguf", "path": "data/models/nitpicky-dpo-1.Q8_0.gguf", "format": "rewrite"},
    # Grammarly research's GECToR (Omelianchuk et al. 2020), their official RoBERTa checkpoint with its README's settings, run through
    # the gotutiyan/gector port. It reads the benchmark's own tokens, as in the paper, and its output is detokenized like the input.
    "gector-roberta": {
        "kind": "gector", "path": "data/gector/roberta_1_gectorv2.cpu.th", "transformer": "roberta-base", "special_tokens_fix": 1,
        "vocab": "data/gector/output_vocabulary", "verbs": "data/gector/verb-form-vocab.txt",
        "keep_confidence": 0.2, "min_error_prob": 0.5, "n_iteration": 5,
    },
    # Grammarly research's GECToR-2024 (Pillars of GEC, Omelianchuk et al. 2024): RoBERTa-large, same 5,002 labels, settings from
    # their EVALUATION_GUIDE (min error probability 0.65, additional confidence 0.1). Its own outputs score 56.2 / 66.0 (G17).
    "gector-2024": {
        "kind": "gector", "path": "data/pillars/gector-2024/gector-2024-roberta-large.cpu.th", "transformer": "roberta-large", "special_tokens_fix": 1,
        "vocab": "data/pillars/gector-2024/output_vocabulary", "verbs": "data/gector/verb-form-vocab.txt",
        "keep_confidence": 0.1, "min_error_prob": 0.65, "n_iteration": 5,
    },
    # Open models trained by gotutiyan, scored locally as candidates to fine-tune from. T5 on cLang-8 (a reproduction of Rothe et al. 2021,
    # CC BY-NC-SA) takes the raw sentence with no prefix, with its own repo's 5-beam settings. The GECToR one is the port's own DeBERTa-large,
    # trained through W&I and tuned on BEA-2019 dev, with the settings its README lists (keep confidence 0.0, min error probability 0.6).
    # QLoRA LLMs trained and run on a GPU (training/remote_llm.py); outputs come in through import_outputs only.
    **{f"llm-{run}-{name}": {"kind": "imported", "repo": repo} for run in ("bakeoff", "probe", "full")
       for name, repo in (("qwen35-9b", "Qwen/Qwen3.5-9B-Base"), ("gemma4-12b", "google/gemma-4-12B"))},
    "llm-probe-gemma4-12b-nohyphen": {"kind": "imported", "repo": "google/gemma-4-12B"},  # L1b: the probe with hyphen joins dropped
    # 20k-pair Gemma students that differ from the bake-off Gemma only in the labels of its 10,000 vote rows.
    **{f"llm-{arm}-gemma4-12b": {"kind": "imported", "repo": "google/gemma-4-12B"} for arm in ("armA", "armB", "armA2")},
    "llm-full-gate-gemma4-12b": {"kind": "imported", "repo": "google/gemma-4-12B"},  # L4: the full run's BEA dev at the gate
    "llm-full-anneal-gemma4-12b": {"kind": "imported", "repo": "google/gemma-4-12B"},  # L4b: the gate's checkpoint, annealed 300 steps
    "l2-3of3-n2-plus": {"kind": "imported", "repo": "google/gemma-4-12B"},
    # L6: the open-weight vote (12B, G22, UL2-20B, LLaMA-2-13B-FT, GECToR-2024); nitpicky_eval/l6.py writes their BEA-2019 test outputs
    **{f"l6-{c}": {"kind": "imported", "repo": "google/gemma-4-12B"} for c in ("c1", "c2", "c1-plus", "c2-plus")},
    **{f"l7-{c}": {"kind": "imported", "repo": "google/gemma-4-12B"} for c in ("alone", "l2c", "c1-plus")},  # L7 (essay context)  # L2c: the vote plus the 12B's lone edits of chosen types
    # L5: second stage on the human pairs from L4's checkpoint; pass2 = the same model correcting its own corrections once more
    **{f"llm-{arm}{p}-gemma4-12b": {"kind": "imported", "repo": "google/gemma-4-12B"} for arm in ("s2a", "s2b") for p in ("", "-pass2")},
    # The grid of votes over our own models (committed with its rule before any score). "w" lists the 12B twice.
    **{f"l2-{name}-n{need}": {"kind": "ensemble", "members": members, "min_count": need}
       for name, members, needs in [
           ("3of3", ["llm-probe-gemma4-12b", "gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8"], (2,)),
           ("4", ["llm-probe-gemma4-12b", "gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8", "gector-ft-deberta-web3hw-e2"], (2, 3)),
           ("6", ["llm-probe-gemma4-12b", "gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8", "gector-ft-deberta-web3hw-e2",
                  "gector-ft-roberta-web3h-e0", "gector-ft-xlnet-web3h-e0"], (3, 4)),
           ("w3", ["llm-probe-gemma4-12b"] * 2 + ["gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8"], (2, 3)),
           ("w6", ["llm-probe-gemma4-12b"] * 2 + ["gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8", "gector-ft-deberta-web3hw-e2",
                                                  "gector-ft-roberta-web3h-e0", "gector-ft-xlnet-web3h-e0"], (3, 4))]
       for need in needs},
    # The probe merged in bf16 and quantized to Q4_K_M (training/remote_llm.py export), run on this laptop's CPU with llama-server.
    "llm-probe-gemma4-12b-gguf": {"kind": "gguf", "path": "data/models/nitpicky-grammar-12b.Q4_K_M.gguf", "format": "rewrite"},
    "gec-t5-base-clang8": {"kind": "t5", "repo": "data/hf/gec-t5-base-clang8", "revision": None, "prefix": "", "detok": True,
                           "generate": {"max_length": 128, "num_beams": 5}},
    "gec-t5-large-clang8": {"kind": "t5", "repo": "data/hf/gec-t5-large-clang8", "revision": None, "prefix": "", "detok": True,
                            "generate": {"max_length": 128, "num_beams": 5}},
    "gector-deberta-large": {"kind": "gector", "hub": "data/hf/gector-deberta-large-5k", "verbs": "data/gector/verb-form-vocab.txt",
                             "keep_confidence": 0.0, "min_error_prob": 0.6, "n_iteration": 5},
    # The same DeBERTa-large checkpoint through nitpicky_model/tagger.py: edits land on the original text, and labels can need extra confidence.
    # The other two gotutiyan large checkpoints through the same port, with the README's settings (0.0, 0.6, 5 iterations; "All models, same tests").
    "gector-roberta-large": {"kind": "gector", "hub": "data/hf/gector-roberta-large-5k", "verbs": "data/gector/verb-form-vocab.txt",
                             "keep_confidence": 0.0, "min_error_prob": 0.6, "n_iteration": 5},
    "gector-xlnet-large": {"kind": "gector", "hub": "data/hf/gector-xlnet-large-cased-5k", "verbs": "data/gector/verb-form-vocab.txt",
                           "keep_confidence": 0.0, "min_error_prob": 0.6, "n_iteration": 5},
    "gector-deberta-large-tagger": {"kind": "tagger", "path": "data/hf/gector-deberta-large-5k", "verbs": "data/gector/verb-form-vocab.txt",
                                    "keep_confidence": 0.0, "min_error_prob": 0.6},
    "gector-roberta-large-tagger": {"kind": "tagger", "path": "data/hf/gector-roberta-large-5k", "verbs": "data/gector/verb-form-vocab.txt",
                                    "keep_confidence": 0.0, "min_error_prob": 0.6},
    "gector-xlnet-large-tagger": {"kind": "tagger", "path": "data/hf/gector-xlnet-large-cased-5k", "verbs": "data/gector/verb-form-vocab.txt",
                                  "keep_confidence": 0.0, "min_error_prob": 0.6},
    # Majority vote of the three large taggers, from their saved outputs (nitpicky_eval/ensemble.py).
    "gector-large-ensemble": {"kind": "ensemble", "members": ["gector-roberta-large-tagger", "gector-xlnet-large-tagger", "gector-deberta-large-tagger"],
                              "min_count": 2},
    # A middle setting for the extension: two taggers, an edit only when both make it.
    "gector-pair-dr": {"kind": "ensemble", "members": ["gector-deberta-large-tagger", "gector-roberta-large-tagger"], "min_count": 2},
    "gector-pair-dx": {"kind": "ensemble", "members": ["gector-deberta-large-tagger", "gector-xlnet-large-tagger"], "min_count": 2},
    "gector-pair-rx": {"kind": "ensemble", "members": ["gector-roberta-large-tagger", "gector-xlnet-large-tagger"], "min_count": 2},
    # Votes that mix the three taggers with seq2seq models (Tarnavskyi et al. found mixed model types vote better).
    **{f"gector-vote-{name}": {"kind": "ensemble", "members": ["gector-roberta-large-tagger", "gector-xlnet-large-tagger", "gector-deberta-large-tagger",
                                                               *extra], "min_count": need}
       for name, extra, need in [("t5-2of4", ["gec-t5-large-clang8"], 2), ("t5-3of4", ["gec-t5-large-clang8"], 3),
                                 ("ours-2of4", ["nitpicky-full-wi"], 2), ("ours-3of4", ["nitpicky-full-wi"], 3),
                                 ("t5-ours-3of5", ["gec-t5-large-clang8", "nitpicky-full-wi"], 3),
                                 ("t5-oursnowi-3of5", ["gec-t5-large-clang8", "nitpicky-full"], 3),
                                 ("6-4of6", ["gec-t5-large-clang8", "nitpicky-full-wi", "gector-roberta"], 4),
                                 ("7-4of7", ["gec-t5-large-clang8", "nitpicky-full-wi", "gector-roberta", "gec-t5-base-clang8"], 4)]},
    # The same votes with our restraint-trained DeBERTa (gector-ft-restraint-e2) in place of the released one.
    **{f"gector-rvote-{name}": {"kind": "ensemble", "members": ["gector-roberta-large-tagger", "gector-xlnet-large-tagger", "gector-ft-restraint-e2",
                                                                *extra], "min_count": need}
       for name, extra, need in [("2of3", [], 2), ("t5-ours-3of5", ["gec-t5-large-clang8", "nitpicky-full-wi"], 3),
                                 ("7-4of7", ["gec-t5-large-clang8", "nitpicky-full-wi", "gector-roberta", "gec-t5-base-clang8"], 4)]},
    # All three taggers restraint-trained (round 2, epoch 2 each, fixed in advance).
    **{f"gector-avote-{name}": {"kind": "ensemble", "members": ["gector-ft-roberta-restraint-e2", "gector-ft-xlnet-restraint-e2",
                                                                "gector-ft-deberta-restraint-e2", *extra], "min_count": need}
       for name, extra, need in [("2of3", [], 2), ("t5-ours-3of5", ["gec-t5-large-clang8", "nitpicky-full-wi"], 3),
                                 ("7-4of7", ["gec-t5-large-clang8", "nitpicky-full-wi", "gector-roberta", "gec-t5-base-clang8"], 4)]},
    "gector-apair-dx": {"kind": "ensemble", "members": ["gector-ft-deberta-restraint-e2", "gector-ft-xlnet-restraint-e2"], "min_count": 2},
    "gector-apair-dr": {"kind": "ensemble", "members": ["gector-ft-deberta-restraint-e2", "gector-ft-roberta-restraint-e2"], "min_count": 2},
    # Round 3 web-trained taggers (best epoch of each on cweb-tune): the three-way vote and the pairs.
    # "Catch more" setting for error-dense writing, fixed on gmeg-wiki-dev before any test scoring: keep bias -0.4, minimum 0.2.
    "gector-ft-deberta-web3-catchmore": {"kind": "tagger", "path": "data/job-gector/out/deberta-web3-best", "verbs": "data/gector/verb-form-vocab.txt",
                                         "keep_confidence": -0.4, "min_error_prob": 0.2},
    # The browser model's "catch more" setting, fixed on gmeg-wiki-dev before any test scoring: keep -0.5, minimum 0.2.
    # G8b's big easy-mistakes student at a stricter minimum error probability (0.7, chosen on cweb-tune), so the
    # easy fixes stay and the bolder edits to literary text go. Trained at 128 word pieces.
    **{f"gector-easybig-min{int(need * 100)}": {"kind": "tagger", "path": "data/job-gector/out/debertabase-g8-easybig-best",
        "verbs": "data/gector/verb-form-vocab.txt", "keep_confidence": 0.0, "min_error_prob": need} for need in (0.7, 0.8)},
    # The new browser model (G7 recipe, seed 10, epoch 2) with its catch-more setting, fixed on gmeg-wiki-dev.
    "gector-browser2-catchmore": {"kind": "tagger", "path": "data/job-gector/out/debertabase-g8-best", "verbs": "data/gector/verb-form-vocab.txt",
                                  "keep_confidence": 0.0, "min_error_prob": 0.2},
    # G8b's big easy-mistakes model as trained (128 word pieces): the easy-fix boost's second model (nitpicky_eval/easy_merge.py).
    "gector-easybig": {"kind": "tagger", "path": "data/job-gector/out/debertabase-g8-easybig-best", "verbs": "data/gector/verb-form-vocab.txt",
                       "keep_confidence": 0.0, "min_error_prob": 0.6, "max_length": 128},
    "gector-student-catchmore": {"kind": "tagger", "path": "data/job-gector/out/debertabase-distill-best", "verbs": "data/gector/verb-form-vocab.txt",
                                 "keep_confidence": -0.5, "min_error_prob": 0.2},
    # The browser model with the narrow spelling check on top (improvement #4).
    "gector-student-spell": {"kind": "spell", "base": "gector-ft-debertabase-distill-e2"},
    "gector-wvote-2of3": {"kind": "ensemble", "members": ["gector-ft-deberta-web3-e1", "gector-ft-roberta-web3-e1", "gector-ft-xlnet-web3-e2"], "min_count": 2},
    # Round 4 votes (kept epochs only, as shipped): hyphen pairs in every member, with and without WikEd in DeBERTa.
    # Liquid AI's GECToR-style tagger (LFM Open License v1.0; a baseline only). Its full system, reranker included; its remote code
    # was read before use. It wants whitespace-tokenized input, so text goes through our tokenizer and back.
    "lfm25-spellchecker": {"kind": "lfm", "path": "data/baselines/lfm25-spellchecker"},
    "gector-hvote-wiked": {"kind": "ensemble", "members": ["gector-ft-deberta-web3hw-e2", "gector-ft-roberta-web3h-e0", "gector-ft-xlnet-web3h-e0"], "min_count": 2},
    # The round-4 vote with T5-large as a fourth member: G7 found 2 of 4 the best teacher on the tuning sets.
    **{f"gector-hvote4-t5-{need}of4": {"kind": "ensemble", "members": ["gector-ft-deberta-web3hw-e2", "gector-ft-roberta-web3h-e0",
                                   "gector-ft-xlnet-web3h-e0", "gec-t5-large-clang8"], "min_count": need} for need in (2, 3)},
    "gector-hvote": {"kind": "ensemble", "members": ["gector-ft-deberta-web3h-e2", "gector-ft-roberta-web3h-e0", "gector-ft-xlnet-web3h-e0"], "min_count": 2},
    "gector-hpair-rx": {"kind": "ensemble", "members": ["gector-ft-roberta-web3h-e0", "gector-ft-xlnet-web3h-e0"], "min_count": 2},
    "gector-wpair-dx": {"kind": "ensemble", "members": ["gector-ft-deberta-web3-e1", "gector-ft-xlnet-web3-e2"], "min_count": 2},
    "gector-wpair-rx": {"kind": "ensemble", "members": ["gector-ft-roberta-web3-e1", "gector-ft-xlnet-web3-e2"], "min_count": 2},
    "gector-wpair-dr": {"kind": "ensemble", "members": ["gector-ft-deberta-web3-e1", "gector-ft-roberta-web3-e1"], "min_count": 2},
    "gector-rpair-dx": {"kind": "ensemble", "members": ["gector-ft-restraint-e2", "gector-xlnet-large-tagger"], "min_count": 2},
    # Our fine-tunes of DeBERTa-large (nitpicky_data/gector_stage.py, training/remote_gector.py), tagged on a GPU and imported.
    # base is the released model run on that machine, a check that it matches the test machine. Only each run's best epoch was copied back.
    **{f"gector-ft-{name}": {"kind": "tagger", "path": path, "verbs": "data/gector/verb-form-vocab.txt", "keep_confidence": 0.0,
                             "min_error_prob": 0.6, **({"label_min": {"$APPEND_,": int(name[-2:]) / 100}} if "comma" in name else {})}
       for name, path in [("base", "data/hf/gector-deberta-large-5k"), *[(f"base-comma{n}", "data/hf/gector-deberta-large-5k") for n in (70, 80, 90)],
                          *[(f"{v}-e{e}", f"data/job-gector/out/{v}-best") for v in ("replay", "restraint") for e in range(3)],
                          # Round 2: all three large taggers restraint-trained; only epoch 2 (fixed in advance) is kept on disk.
                          *[(f"{m}-restraint-e{e}", f"data/job-gector/out/{m}-restraint") for m in ("deberta", "roberta", "xlnet") for e in range(3)],
                          # Round 3: web text in the mix. Only the epoch best on cweb-tune is kept on disk, as <job>-best.
                          *[(f"{job}-e{e}", f"data/job-gector/out/{job}-best") for job in ("deberta-web1", "deberta-web3", "deberta-web6",
                            "deberta-web3-s11", "roberta-web3", "xlnet-web3", "debertabase-web3", "deberta-web3h",
                            "deberta-web3hw", "roberta-web3h", "xlnet-web3h", "debertabase-distill",
                            "debertabase-distill2", "debertabase-g8", "debertabase-g8-s11", "debertabase-g8-punct",
                            "debertabase-g8-twostage", "debertabase-g8-spell", "debertabase-g8-catchmore",
                            "debertabase-g8-easy", "debertabase-g8-easybig", "debertabase-g8-web3hebx40", "debertabase-g8-web3hebxall",
                            "debertabase-g8-web3hc", "debertabase-g8-web3hfx", "debertabase-distill3", "debertalarge-g22", "debertalarge-g22b", "debertabase-g24-web3hg", "debertabase-g25-web3hg25", "debertabase-b1", "debertabase-b1b",
                            "debertabase-t6-evmain", "debertabase-t6-web3hg25ev",  
                            "debertabase-wi24",  # NOT RELEASABLE FREELY (W&I 2024), private experiment
                            "debertabase-se2",  # SE2
                            "debertabase-eg1",  # EG1
                            "debertabase-mw2",  # MW2
                            "debertabase-nt1",  # NT1
                            "debertabase-mc2",  # MC2
                            "debertabase-mc2b",  # MC2b
                            "debertabase-mc9",  # MC9
                            "debertabase-lg1",  # The label only (mc2_score names it so); the model is DeBERTa-large, folder data/job-gector/out/lg1-best
                            "debertabase-se3-s", "debertabase-se3-c", "debertabase-se3-w", "debertabase-se3-sw",  # SE3 arms
                            "th1-all", "th1-errors")  # TH1 arms
                           for e in range(3)]]},
    # The restraint DeBERTa exported for the browser (nitpicky_model/onnx_export.py), and padding only to each batch's longest sentence.
    **{f"gector-onnx-{name}": {**MODELS_BASE_RESTRAINT, **extra} for name, extra in [
        ("fp32", {"onnx": "data/onnx/deberta-restraint/model.onnx"}), ("fp16", {"onnx": "data/onnx/deberta-restraint/model.fp16.onnx"}),
        ("int8", {"onnx": "data/onnx/deberta-restraint/model.int8.onnx"}), ("torch-longest", {"padding": "longest"}),
        ("int8-nopos-edges", {"onnx": "data/onnx/deberta-restraint/model.int8-nopos-edges.onnx", "padding": "longest"}),
        ("int8-longest", {"onnx": "data/onnx/deberta-restraint/model.int8.onnx", "padding": "longest"})]},
    # The distilled browser model (DeBERTa-base taught by the round-4 vote, epoch 2) exported to ONNX.
    # The new browser model (G7 recipe, seed 10, epoch 2) exported to ONNX.
    **{f"gector-onnx-browser2-{name}": {**MODELS_BASE_RESTRAINT, "path": "data/job-gector/out/debertabase-g8-best", "onnx": f"data/onnx/browser2/{file}"}
       for name, file in [("fp16", "model.fp16.onnx"), ("int8", "model.int8.onnx"), ("int8-web", "model.int8.onnx")]},  # int8-web: outputs from the browser engine (onnxruntime-web)
    **{f"gector-onnx-student-{name}": {**MODELS_BASE_RESTRAINT, "path": "data/job-gector/out/debertabase-distill-best", "onnx": f"data/onnx/debertabase-distill/{file}"}
       for name, file in [("fp16", "model.fp16.onnx"), ("int8", "model.int8.onnx"), ("int8-heads", "model.int8-heads.onnx")]},
    # The browser candidate (DeBERTa-base, web data, epoch 2) exported to ONNX.
    **{f"gector-onnx-base-{name}": {**MODELS_BASE_RESTRAINT, "path": "data/job-gector/out/debertabase-web3-best", "onnx": f"data/onnx/debertabase-web3/{file}"}
       for name, file in [("fp16", "model.fp16.onnx"), ("int8", "model.int8.onnx"), ("int8-heads", "model.int8-heads.onnx")]},
    # Light's main tagger as shipped (the int8 file in its folder), on its own: the "model only" row of MODEL_CARD.md "All models, same tests".
    "light-main-int8": {**MODELS_BASE_RESTRAINT, "path": "data/job-gector/out/debertabase-g8-best", "onnx": "data/onnx/light-lre1-ship/model.int8-heads.onnx"},
    # Reference, not a model: one human annotator's corrections.
    "annotator0": {"kind": "gold"},
}
BATCH = 16
def free_port():
    """Each scoring run gets its own, so two can run at once."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = free_port()


def detok(s):
    """Turn benchmark tokens into the plain text a writer would have typed."""
    parts = re.split(r'\s*"\s*', s)  # odd-numbered parts are inside quotes
    s = "".join(f' "{p}" ' if i % 2 else p for i, p in enumerate(parts)).strip() if len(parts) % 2 else s
    s = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    return re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s).strip()


def t5_outputs(cfg, pending):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["repo"], revision=cfg["revision"]).eval()
    pending = sorted(pending, key=lambda p: len(p[1]))
    for start in range(0, len(pending), BATCH):
        batch = pending[start:start + BATCH]
        began = time.perf_counter()
        enc = tok([cfg["prefix"] + text for _, text in batch], return_tensors="pt",
                  padding=True, truncation=True, max_length=512)
        with torch.inference_mode():
            ids = model.generate(**enc, **cfg["generate"])
        seconds = (time.perf_counter() - began) / len(batch)
        for (i, _), out in zip(batch, tok.batch_decode(ids, skip_special_tokens=True)):
            yield i, detok(out) if cfg.get("detok") else out, seconds  # cLang-8's targets are tokenized: "I 'll"


def clean_reply(out):
    """The answer without a reasoning block: Qwen's <think>...</think>, or the empty thinking header Gemma 4 writes even with
    thinking off (<|channel>thought ... <channel|>; it failed every rewrite on layout)."""
    return re.sub(r"^\s*<\|channel>.*?<channel\|>", "", re.sub(r"<think>.*?</think>", "", out, flags=re.S), flags=re.S)


def gguf_outputs(cfg, pending, extra=None):
    """Yields (index, output, seconds). With `extra` added to each request, the output is llama-server's whole reply."""
    if "path" in cfg:
        path = cfg["path"]
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(cfg["repo"], cfg["file"], revision=cfg["revision"])
    parallel = 4
    server = subprocess.Popen(
        # --device none, because the Vulkan build on an Arc GPU gives wrong, changing results by default and even with -ngl 0.
        [shutil.which("llama-server"), "-m", path, "--port", str(PORT), "-t", "12", "--device", "none", "--parallel", str(parallel),
         "-c", str(2048 * parallel), "--reasoning-format", "none"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{PORT}"

    def post(route, body):
        req = urllib.request.Request(f"{base}{route}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp)

    def call(text):
        sampling = cfg.get("sampling", {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0})
        began = time.perf_counter()
        if "format" in cfg:  # Our base-model fine-tunes take the raw prompt they were trained on
            reply = post("/completion", {**sampling, "prompt": PROMPTS[cfg["format"]].format(text), "n_predict": max(64, len(text)),
                                         "stop": [] if cfg["format"] == "edits" else ["\n"], **(extra or {})})
            if extra:
                return reply, time.perf_counter() - began
            out = reply["content"]
        else:
            # Settings the model card requires: its exact prompt and sampling, with thinking off.
            system = [{"role": "system", "content": cfg["system"]}] if "system" in cfg else []
            out = post("/v1/chat/completions", {
                **sampling, "max_tokens": max(64, len(text)), "chat_template_kwargs": {"enable_thinking": False},
                "messages": [*system, {"role": "user", "content": cfg.get("user", "{}").format(text)}],
            })["choices"][0]["message"]["content"]
        return clean_reply(out), time.perf_counter() - began

    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=5)
                break
            except OSError:
                if server.poll() is not None:
                    raise SystemExit(f"llama-server exited with code {server.returncode}")
                time.sleep(1)
        else:
            raise SystemExit("llama-server did not become ready")
        with ThreadPoolExecutor(parallel) as pool:
            jobs = {pool.submit(call, text): i for i, text in pending}
            for job in as_completed(jobs):
                out, seconds = job.result()
                yield jobs[job], out, seconds
    finally:
        server.kill()


def gector_outputs(cfg, ref, pending, tokens=None, keep_tokens=False):
    """tokens: the input tokens of each pending row, in place of the benchmark's gold tokens (L3's pool);
    keep_tokens: yield the answer's tokens, not detokenized text."""
    import importlib

    import torch
    from gector.modeling import GECToR
    from transformers import AutoTokenizer

    run = importlib.import_module("gector.predict")  # the package exports a function under the module's name
    if "hub" in cfg:  # the port's own models
        import gector.modeling
        from transformers import AutoConfig, AutoModel

        # Its constructor downloads the base encoder's weights, which transformers 5 then refuses inside from_pretrained.
        # Building the encoder from its config is enough, since every weight comes from the GECToR checkpoint.
        load = gector.modeling.AutoModel.from_pretrained
        gector.modeling.AutoModel.from_pretrained = lambda name, **kw: AutoModel.from_config(AutoConfig.from_pretrained(name), **kw)
        try:
            model = GECToR.from_pretrained(cfg["hub"]).eval()
        finally:
            gector.modeling.AutoModel.from_pretrained = load
        tok = AutoTokenizer.from_pretrained(cfg["hub"])
    else:
        import gector.modeling
        from transformers import AutoConfig, AutoModel
        # Build the encoder from its config: every weight comes from the checkpoint, so the base model's weights needn't download.
        load = gector.modeling.AutoModel.from_pretrained
        gector.modeling.AutoModel.from_pretrained = lambda name, **kw: AutoModel.from_config(AutoConfig.from_pretrained(name), **kw)
        try:
            model = GECToR.from_official_pretrained(cfg["path"], special_tokens_fix=cfg["special_tokens_fix"], transformer_model=cfg["transformer"],
                                                    vocab_path=cfg["vocab"]).eval()
        finally:
            gector.modeling.AutoModel.from_pretrained = load
        tok = AutoTokenizer.from_pretrained(cfg["transformer"], add_prefix_space=True)
        if cfg["special_tokens_fix"]:
            tok.add_special_tokens({"additional_special_tokens": ["$START"]})  # the official model was trained with it
    if getattr(model.config, "max_length", None) is None:
        model.config.max_length = 80  # the port's default; transformers 5 no longer keeps it in the config
    encode, decode = run.load_verb_dict(cfg["verbs"])
    if tokens is None:
        gold = read_m2(ref)[0]
        tokens = [gold[i] for i, _ in pending]
    began = time.perf_counter()
    with torch.inference_mode():
        outs = run.predict(model, tok, [" ".join(t.split()) for t in tokens], encode, decode, keep_confidence=cfg["keep_confidence"],
                           min_error_prob=cfg["min_error_prob"], batch_size=32, n_iteration=cfg["n_iteration"])
    seconds = (time.perf_counter() - began) / len(pending)
    for (i, _), out in zip(pending, outs):
        yield i, (out if keep_tokens else detok(out)), seconds


def tagger_outputs(cfg, pending):
    from nitpicky_model.tagger import Tagger

    tagger = Tagger(cfg["path"], cfg["verbs"], max_length=cfg.get("max_length", 80), onnx=cfg.get("onnx"), padding=cfg.get("padding", "longest"))
    label_min = cfg.get("label_min", {})
    texts = [text for _, text in pending]
    began = time.perf_counter()
    edits = tagger.correct(texts, cfg["keep_confidence"], cfg["min_error_prob"], lambda label: label_min.get(label, 0.0))
    seconds = (time.perf_counter() - began) / len(pending)
    for (i, text), e in zip(pending, edits):
        yield i, apply_edits(text, sorted(e, key=lambda x: x["start"])), seconds


def lfm_outputs(cfg, pending):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .grammar import tokenize
    tok = AutoTokenizer.from_pretrained(cfg["path"])
    model = AutoModel.from_pretrained(cfg["path"], trust_remote_code=True, dtype=torch.float32).eval()
    for start in range(0, len(pending), 32):
        batch = pending[start:start + 32]
        began = time.perf_counter()
        outs = model.correct([tokenize(text) for _, text in batch], tokenizer=tok)
        seconds = (time.perf_counter() - began) / len(batch)
        for (i, _), out in zip(batch, outs):
            yield i, detok(out), seconds


def ensemble_outputs(cfg, benchmark, pending):
    from .ensemble import vote

    members = []
    for name in cfg["members"]:
        path = Path("runs") / f"{name}.{benchmark}.progress.jsonl"
        done = {r["i"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
        if len(done) < len(pending) or any(i not in done for i, _ in pending):
            raise SystemExit(f"Score {name} on {benchmark} first; the ensemble votes on its saved outputs.")
        members.append(done)
    for i, text in pending:
        outs = [m[i]["out"] for m in members]
        yield i, vote(text, outs, cfg["min_count"]), sum(m[i]["s"] for m in members)


def spell_outputs(cfg, benchmark, pending):
    """A model's saved outputs with nitpicky_model/spell.py's narrow spelling fixes added on top (improvement #4)."""
    from nitpicky_model.spell import edits

    path = Path("runs") / f"{cfg['base']}.{benchmark}.progress.jsonl"
    done = {r["i"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
    if any(i not in done for i, _ in pending):
        raise SystemExit(f"Score {cfg['base']} on {benchmark} first; the spelling check runs on its saved outputs.")
    for i, _ in pending:
        out = done[i]["out"]
        yield i, apply_edits(out, edits(out)), done[i]["s"]


def gold_outputs(ref, pending):
    """Apply annotator 0's corrections, skipping edits that give no correction."""
    blocks = Path(ref).read_text(encoding="utf-8").strip().split("\n\n")
    for i, _ in pending:
        s_line, *lines = blocks[i].split("\n")
        toks = s_line[2:].split()
        edits = []
        for line in lines:
            fields = line[2:].split("|||")
            start, end = map(int, fields[0].split())
            if int(fields[-1]) == 0 and start >= 0 and fields[1] != "noop" and fields[2] != "-NONE-":
                edits.append((start, end, fields[2].split()))
        for start, end, cor in sorted(edits, key=lambda e: e[:2], reverse=True):
            toks[start:end] = cor
        yield i, detok(" ".join(toks)), 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="baselines", description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    ap.add_argument("--limit", type=int, help="print the first N results and stop, without scoring")
    ap.add_argument("--detector", help="also score with this AI detector")
    ap.add_argument("--ai-label")
    ap.add_argument("--filter", action="store_true", help="score the output after the voice filters; needs no new model run")
    args = ap.parse_args(argv)
    if sys.platform == "win32":
        # Ask Windows not to idle-sleep while this process runs. It ends with the process.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    cfg, ref = MODELS[args.model], BENCHMARKS[args.benchmark]
    # Use the original text if the benchmark ships it; otherwise rebuild it from the gold tokens.
    raw = Path(ref).with_suffix(".raw.txt")
    inputs = read_lines(raw) if raw.exists() else [detok(s) for s in read_m2(ref)[0]]
    name = f"{args.model}.{args.benchmark}"
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    progress = runs / f"{name}.progress.jsonl"

    done = {}
    if progress.exists() and not args.limit:
        with open(progress, encoding="utf-8") as f:
            done = {r["i"]: r for r in map(json.loads, f)}
    wanted = range(args.limit) if args.limit else range(len(inputs))
    pending = [(i, inputs[i]) for i in wanted if i not in done]

    if pending:
        stream = {"t5": lambda: t5_outputs(cfg, pending), "gguf": lambda: gguf_outputs(cfg, pending),
                  "gold": lambda: gold_outputs(ref, pending),
                  "gector": lambda: gector_outputs(cfg, ref, pending), "tagger": lambda: tagger_outputs(cfg, pending),
                  "ensemble": lambda: ensemble_outputs(cfg, args.benchmark, pending),
                  "spell": lambda: spell_outputs(cfg, args.benchmark, pending), "lfm": lambda: lfm_outputs(cfg, pending)}[cfg["kind"]]()
        if args.limit:
            for i, out, seconds in stream:
                print(f"[{seconds:.2f}s]\n  IN : {inputs[i]}\n  OUT: {out}")
            return
        with open(progress, "a", encoding="utf-8", newline="\n") as f:
            for n, (i, out, seconds) in enumerate(stream, 1):
                done[i] = {"i": i, "out": out, "s": seconds}
                f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
                f.flush()
                if n % 100 == 0:
                    print(f"{name}: {len(done)}/{len(inputs)}", flush=True)

    fmt = cfg.get("format", "rewrite")

    def final(i):
        # Model output can span lines, but each sentence must stay on exactly one.
        out = decode(inputs[i], done[i]["out"], fmt)
        return " ".join((apply_edits(inputs[i], suggestions(inputs[i], out)) if args.filter else out).split())

    outputs = [final(i) for i in range(len(inputs))]
    name += ".filtered" if args.filter else ""
    input_file, hyp_file = runs / f"{name}.input.txt", runs / f"{name}.txt"
    input_file.write_text("\n".join(inputs) + "\n", encoding="utf-8", newline="\n")
    hyp_file.write_text("\n".join(outputs) + "\n", encoding="utf-8", newline="\n")
    flags = ["--detector", args.detector, "--ai-label", args.ai_label] if args.detector else []
    report = evaluate(["--ref", ref, "--hyp", str(hyp_file), "--input", str(input_file), *flags])
    meta = {k: cfg[k] for k in ("repo", "revision", "prefix", "generate", "file", "path", "format") if k in cfg}
    report["baseline"] = {**meta, "seconds_per_sentence": sum(r["s"] for r in done.values()) / len(inputs)}
    if fmt == "edits":
        report["unusable_outputs"] = sum(parse_edit_lines(inputs[i], done[i]["out"]) is None for i in range(len(inputs))) / len(inputs)
    meta_file = Path(ref).with_suffix(".meta.tsv")
    if meta_file.exists():
        labels = [line.split("\t")[0] for line in read_lines(meta_file)[1:]]
        touched = Counter(c for c, i in zip(labels, range(len(inputs))) if outputs[i] != " ".join(inputs[i].split()))
        report["touched_by_category"] = {c: touched[c] / labels.count(c) for c in sorted(set(labels))}
    Path(runs / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
