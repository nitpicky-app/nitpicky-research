"""Training script for G5, step 2: train DeBERTa-base on the vote's labels plus our human-labelled web data, on a T4.

Inputs: your-name/nitpicky-distill-data and the output of the labelling notebook (training/job_label.py: labels.jsonl). The vote's
130,000 labelled sentences become GECToR tags through Grammarly's preprocess_data.py, are joined with web3h (our human-labelled
restraint + web + hyphen data, 74,809 rows) and train gotutiyan's DeBERTa-base with the same recipe as the large taggers. Then
training/remote_gector.py does the rest, as on the GPU machine: every epoch tags the scoring sentences, is scored on cweb-tune and
gmeg-wiki-dev, and only the best epoch (by their mean) is kept, in 200 MB parts. Everything lands in /output/run.
Pushed by training/launch_push.py.
"""
import glob
import json
import os
import random
import shutil
import subprocess
import sys

# On the GPU machine the inputs are mounted under /input; on the GPU machine (training/remote_distill.py) everything sits in the working folder.
INPUT_ROOT = os.environ.get("INPUT_ROOT", "/input")
WORK = os.environ.get("WORK", "/output/run")


def find(pattern):
    found = glob.glob(f"{INPUT_ROOT}/**/{pattern}", recursive=True)
    if not found:
        raise SystemExit(f"Not found under {INPUT_ROOT}: {pattern}")
    return os.path.abspath(found[0])


if not os.environ.get("NO_INSTALL"):  # on the GPU machine the setup step installs these
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.22.1", "accelerate==1.15.0", "sentencepiece", "protobuf",
                    "spacy==3.8.18", "errant==3.0.2", "git+https://github.com/gotutiyan/gector"], check=True)
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm-3.8.0", "--direct"], check=True)
import spacy  # noqa: E402

os.makedirs(WORK, exist_ok=True)
labels_path = find("labels.jsonl")
# G8: VARIANTS picks what to train from the same labels, each one change against "mixed" (the G5/G7 recipe):
# "punct" adds the capital and comma pairs (web3hp in place of web3h); "twostage" trains on the vote's labels first, then on the
# human-labelled data alone (Tarnavskyi et al. 2022); "spell" adds the $SPELL and $SPLIT labels (typo and run-together pairs, and the
# vote's labels relabelled by nitpicky_model/spell.py); "catchmore" gives the mixed student one more epoch on human-labelled
# sentences with errors only, a catch-more mode made in training (Staruch et al. 2025). "catchmore" needs "mixed".
VARIANTS = os.environ.get("VARIANTS", "mixed").split(",")
needed = ["tagger.py", "verb-form-vocab.txt", "gector_train.py", "remote_gector.py", "wi.dev.tagged", "cweb-tune.m2", "gmeg-wiki-dev.m2",
          "inputs.jsonl", "web3h.train.tagged"] + (["web3hp.train.tagged"] if "punct" in VARIANTS else []) + (
          ["web3hs.train.tagged", "spell.py", "en_US-large.txt", "en_GB-large.txt", "spell_counts.json"] if "spell" in VARIANTS else []) + (
          ["web3he.train.tagged"] if "easy" in VARIANTS else []) + (["web3heb.train.tagged"] if "easybig" in VARIANTS else []) + [
          f"{v}.train.tagged" for v in VARIANTS if v.startswith("web3h")] + [  # G8c: any prepared mix by name, e.g. web3hex40
          f"{v[len('mixedx-'):]}.train.tagged" for v in VARIANTS if v.startswith("mixedx-")]
for name in needed:
    if os.path.dirname(find(name)) != os.path.abspath(WORK):  # on the GPU machine they're already there
        shutil.copy(find(name), WORK)
grammarly = os.path.dirname(os.path.dirname(find("grammarly/utils/preprocess_data.py")))
if grammarly != os.path.abspath(f"{WORK}/grammarly"):
    shutil.copytree(grammarly, f"{WORK}/grammarly", dirs_exist_ok=True)
os.chdir(WORK)

nlp = spacy.load("en_core_web_sm")
tokens = lambda text: " ".join(t.text for t in nlp.tokenizer(text) if not t.is_space)
labels = [json.loads(line) for line in open(labels_path, encoding="utf-8")]
with open("pseudo.src", "w", encoding="utf-8") as src, open("pseudo.tgt", "w", encoding="utf-8") as tgt:
    for r in labels:
        src.write(tokens(r["input"]) + "\n")
        tgt.write(tokens(r["target"]) + "\n")
subprocess.run([sys.executable, "grammarly/utils/preprocess_data.py", "-s", "pseudo.src", "-t", "pseudo.tgt", "-o", "pseudo.tagged"], check=True)
pseudo = open("pseudo.tagged", encoding="utf-8").read().splitlines()


def mix(out, human, vote=None):
    rows = (vote or pseudo) + open(human, encoding="utf-8").read().splitlines()
    random.Random(13).shuffle(rows)
    open(out, "w", encoding="utf-8").write("\n".join(rows) + "\n")
    print(f"{out}: {len(rows)} training rows ({len(labels)} labelled by the vote, the rest human-labelled)", flush=True)
    return out


name, base, jobs = os.environ.get("STUDENT_NAME", "debertabase-distill"), os.environ.get("STUDENT_BASE", "gotutiyan/gector-deberta-base-5k"), []
# "mixed" is seed 10; "mixed-s11" etc. rerun it with another seed (G11, how much is luck). STUDENT_EPOCHS shortens the full-length jobs.
epochs = int(os.environ.get("STUDENT_EPOCHS", 3))
for v in VARIANTS:
    if v == "mixed" or v.startswith("mixed-s"):
        seed = int(v[len("mixed-s"):]) if v != "mixed" else 10
        jobs.append({"name": name if seed == 10 else f"{name}-s{seed}", "base": base, "train": mix("distill.train.tagged", "web3h.train.tagged"),
                     "seed": seed, "epochs": epochs})
    if v.startswith("mixedx-"):  # the mixed recipe (80 pieces, seed 10) with another human file
        human = v[len("mixedx-"):]
        jobs.append({"name": f"{name}-{human}", "base": base, "train": mix(f"distill-{human}.train.tagged", f"{human}.train.tagged"),
                     "seed": 10, "epochs": epochs})
if "punct" in VARIANTS:
    jobs.append({"name": f"{name}-punct", "base": base, "train": mix("distill-punct.train.tagged", "web3hp.train.tagged"), "seed": 10, "epochs": epochs})
if "twostage" in VARIANTS:
    vote_only = pseudo[:]
    random.Random(13).shuffle(vote_only)
    open("vote-only.train.tagged", "w", encoding="utf-8").write("\n".join(vote_only) + "\n")
    jobs.append({"name": f"{name}-twostage-s1", "base": base, "train": "vote-only.train.tagged", "seed": 10, "epochs": min(2, epochs), "intermediate": True})
    jobs.append({"name": f"{name}-twostage", "base": f"{name}-twostage-s1-best", "train": "web3h.train.tagged", "seed": 10, "epochs": min(2, epochs)})
# G8b: run-ons and sound-alikes, small (web3he) and about four times larger (web3heb); 128 word pieces, so long run-ons fit.
for v, human in (("easy", "web3he.train.tagged"), ("easybig", "web3heb.train.tagged")):
    if v in VARIANTS:
        jobs.append({"name": f"{name}-{v}", "base": base, "train": mix(f"distill-{v}.train.tagged", human), "seed": 10, "epochs": epochs,
                     "max_len": 128})
# G8c: a prepared human mix by its name (web3hex40, web3hexall, ...; nitpicky_data/gector_stage.py), 128 word pieces.
for v in VARIANTS:
    if v.startswith("web3h"):
        jobs.append({"name": f"{name}-{v}", "base": base, "train": mix(f"distill-{v}.train.tagged", f"{v}.train.tagged"), "seed": 10,
                     "epochs": epochs, "max_len": 128})
if "spell" in VARIANTS:
    from spell import relabel  # copied next to this script
    vote_spell = [relabel(line) for line in pseudo]
    print(f"vote labels relabelled: {sum(line.count('SEPR$SPELL') for line in vote_spell)} $SPELL, "
          f"{sum(line.count('SEPR$SPLIT') for line in vote_spell)} $SPLIT", flush=True)
    jobs.append({"name": f"{name}-spell", "base": base, "train": mix("distill-spell.train.tagged", "web3hs.train.tagged", vote_spell),
                 "seed": 10, "epochs": epochs, "add_labels": "$SPELL,$SPLIT"})
if "catchmore" in VARIANTS:
    # From an existing student (CATCHMORE_BASE, e.g. G7's, downloaded from the GPU machine), or from this run's mixed one.
    catch_base = os.environ.get("CATCHMORE_BASE") or f"{name}-best"
    assert os.environ.get("CATCHMORE_BASE") or "mixed" in VARIANTS, "catchmore needs CATCHMORE_BASE or the mixed job"
    errors_only = [line for line in open("web3h.train.tagged", encoding="utf-8").read().splitlines()
                   if not all(t.endswith("SEPL|||SEPR$KEEP") for t in line.split())]
    open("errors-only.train.tagged", "w", encoding="utf-8").write("\n".join(errors_only) + "\n")
    jobs.append({"name": f"{name}-catchmore", "base": catch_base, "train": "errors-only.train.tagged", "seed": 10, "epochs": 1})
if "finetune" in VARIANTS:
    # One last short stage on labels.jsonl alone (unchanged sentences kept), from an
    # existing checkpoint in the inputs (FINETUNE_BASE, default the shipped G8 main model), 1 epoch, the recipe's constant lr 1e-5.
    rows = pseudo[:]
    random.Random(13).shuffle(rows)
    open("finetune.train.tagged", "w", encoding="utf-8").write("\n".join(rows) + "\n")
    ft_base = os.path.dirname(find(os.environ.get("FINETUNE_BASE", "debertabase-g8-best") + "/config.json"))
    jobs.append({"name": name, "base": ft_base, "train": "finetune.train.tagged", "seed": 10, "epochs": 1})
json.dump(jobs, open("jobs.json", "w"))
print("jobs:", ", ".join(j["name"] for j in jobs), flush=True)
subprocess.run([sys.executable, "remote_gector.py"], check=True)
print(open("KEPT").read(), flush=True)
