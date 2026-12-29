"""The retrained arms scored by the pass rule, in the full Python tier with the adopted
layers.

Arms (models; "B" means the easy model's kinds are widened, nitpicky_data.everyday_data.widened_kind):
  ref  G8 main + G25 easy           (the adopted tier, recomputed on this harness)
  A    t6-evmain main + G25 easy
  B    G8 main + t6-web3hg25ev easy, widened
  A+B  t6-evmain + t6-web3hg25ev, widened
Everyday dev runs as everyday_flags does (its own tag cache per arm; the heads' caches are shared, since heads read G8's encoder);
benchmarks and style run through b1.scores. Context ranking (flag 4) uses the arm's main model, with its own label cache.
Every result goes to runs/everyday-t6.jsonl.

uv run --extra models python -m nitpicky_eval.everyday_t6 dev A
uv run --extra models python -m nitpicky_eval.everyday_t6 bench A bea19-dev
uv run --extra models python -m nitpicky_eval.everyday_t6 test A      (once, for an adopted arm, after the decision)
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from . import easy_merge as em
from . import everyday_flags as ef
from . import g15b

OUT = Path("data/job-gector/out")
G8 = ("gector-ft-debertabase-g8-e1", OUT / "debertabase-g8-best")
G25 = ("gector-ft-debertabase-g25-web3hg25-e1", OUT / "debertabase-g25-web3hg25-best")
EPOCHS = json.loads(Path("runs/t6-epochs.json").read_text(encoding="utf-8")) if Path("runs/t6-epochs.json").exists() else {}
A = (f"gector-ft-debertabase-t6-evmain-e{EPOCHS.get('evmain', 0)}", OUT / "debertabase-t6-evmain-best")
B = (f"gector-ft-debertabase-t6-web3hg25ev-e{EPOCHS.get('web3hg25ev', 0)}", OUT / "debertabase-t6-web3hg25ev-best")
# G8 + one epoch on W&I 2024 train (nitpicky_eval/wi24_score.py)
W1 = ("gector-ft-debertabase-wi24-e0", OUT / "debertabase-wi24-best")
ARMS = {"ref": (G8, G25, False), "A": (A, G25, False), "B": (G8, B, True), "A+B": (A, B, True), "W1": (W1, G25, False)}
# The adopted tier (runs/everyday-flags.jsonl, "t5fix: adopted").
# The four precision parts joined the adopted tier (nitpicky_eval/pf.py scores with and without them).
CONFIG = {"flags": ["lower_guard", "context", "channel", "spell_first", "skip", "quoted", "final_stop", "affix", "risky", "foreign"],
          "knobs": {"CONTEXT_WEIGHT": 1.0, "FREQ_WEIGHT": 0.25, "CHANNEL_MARGIN": 0.0, "possessive_t": 0.8, "CHANNEL_COMMON_MIN_LEN": 4,
                    "SPELL_FIRST": "nonword"}}
LOG = Path("runs/everyday-t6.jsonl")
# Standard's main model is SE2 (se2_score registers the arm), with HD1's
# heads on SE2's encoder and spell.SP1; adopted() sets that tier up. setup(arm) keeps every recorded arm as it was scored (G8's
# heads, spell.SP0).
ADOPTED_ARM = "SE2"


def setup(arm):
    """The arm's models into the tier: main and easy names for b1, paths for the everyday tags, the context model, widening."""
    from nitpicky_data.everyday_data import widen
    from nitpicky_model import spell
    (main, main_path), (easy, easy_path), widened = ARMS[arm]
    ef.MAIN, ef.EASY = str(main_path), str(easy_path)
    g15b.EASY = easy
    spell.MAIN_MODEL = str(main_path)
    spell.context_model.cache_clear()
    spell.LABEL_CACHE.clear()
    ef.LABELS = Path("runs/everyday-labels.json" if main == G8[0] else f"runs/everyday-labels.{main}.json")
    if widened:
        widen(em)
    ef.configure(CONFIG["flags"], CONFIG["knobs"])
    spell.SP = set(spell.SP0)  # every arm here was scored before SP1 became the default
    spell.BF = set()  # and before BF1's fixes
    spell.CAP = set()  # and before CAP1
    return main


def adopted(browser=False):
    """The consolidated Python Standard tier: SE2 main + G25 easy, CONFIG (with PF1), HD1's heads on SE2's encoder, spell.SP1.
    The masked-LM check on top is everyday_mlm.ADOPTED (desktop only). browser: the browser tier's spelling precision
    (spell.SP_BROWSER, BF1 fix 3) instead of SP1. Returns the main model's run name."""
    from nitpicky_model import spell
    from . import hd1
    from . import se2_score
    se2_score.register()
    hd1.install()
    main = setup(ADOPTED_ARM)
    spell.SP = set(spell.SP_BROWSER if browser else spell.SP1)
    spell.BF = set(spell.BF1)  # The fix round's adopted fixes
    spell.CAP = set(spell.CAP1 | spell.CAP2)  # CAP1 + CAP2: sentence-start and proper-noun capitals, the last step on the tier's output (consolidate.final)
    return main


def shared_heads(half, tag):
    """Nothing to do for the reference (tag ""). The heads read G8's encoder in every arm: their everyday caches are copied under the arm's name, not recomputed."""
    for kind in ("soundalike-cands", "possessive-cands") if tag else ():
        src, dst = Path(f"runs/{kind}{em.CACHE_TAG if kind.startswith('sound') else ''}.everyday-{half}.json"), \
            Path(f"runs/{kind}{em.CACHE_TAG if kind.startswith('sound') else ''}.everyday-{half}.{tag}.json")
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)


def log(entry):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def tag_of(arm):
    return {"ref": "", "A": ".t6A", "B": ".t6B", "A+B": ".t6AB", "W1": ".wi1"}[arm]


def dev(arm):
    setup(arm)
    rows = [json.loads(l) for l in Path("data/everyday/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    tag = tag_of(arm)
    shared_heads("dev", tag)
    t, n = time.time(), ef.load_labels()
    prep = ef.prepare(rows, "dev" + tag)
    outs = ef.outputs(prep)
    s = ef.summary(rows, outs)
    ef.save_labels(n)
    Path(f"runs/everyday-out.t6-{arm}.dev.json").write_text(json.dumps({r["id"]: o for r, o in zip(rows, outs)}), encoding="utf-8")
    log({"half": "dev", "arm": arm, **s, "seconds": round(time.time() - t)})
    print(f"{arm}: {ef.line(s)}", flush=True)


def bench(arm, *sets):
    from . import b1
    main = setup(arm)
    n = ef.load_labels()
    s = {k: round(v, 3) for k, v in b1.scores(main, tuple(sets or ef.STYLE_SETS)).items()}
    ef.save_labels(n)
    log({"half": "bench", "arm": arm, **s})
    print(f"{arm}: " + "  ".join(f"{k} {v:.2f}" for k, v in s.items()), flush=True)


def test(arm):
    """Once, for the adopted arm only, after the decision: the reference tier and the arm on the test half."""
    path = Path("data/everyday/test.jsonl")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ef.TEST_SHA, "the test half changed"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    out = {}
    for name in ("ref", arm):
        setup(name)
        shared_heads("test", tag_of(name))
        n = ef.load_labels()
        s = ef.summary(rows, ef.outputs(ef.prepare(rows, "test" + tag_of(name))))
        ef.save_labels(n)
        s.pop("owner")
        out[name] = s
        print(f"test, {name}: {ef.line(s)}", flush=True)
    log({"half": "test", "arm": arm, **out})


if __name__ == "__main__":
    {"dev": dev, "bench": bench, "test": test}[sys.argv[1]](*sys.argv[2:])
