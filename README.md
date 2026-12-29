# nitpicky-research

The Python behind [Nitpicky](https://github.com/nitpicky-app/nitpicky), a grammar checker that runs on your own computer: training, scoring, the scripts that build the data, and the reference copy of the checking engine. If you want to use or change the apps, go there instead.

| Folder | What's in it |
|---|---|
| [`nitpicky_model/`](nitpicky_model) | The checking engine in Python, and the tests that hold the JavaScript and Rust engines to it |
| [`nitpicky_eval/`](nitpicky_eval) | Scoring: ERRANT, our own test sets, and how much of a writer's style a model changes |
| [`nitpicky_data/`](nitpicky_data) | Building the training and test sets |
| [`training/`](training) | Training the models |
| [`scripts/`](scripts) | One-off jobs |
| [`shared/`](shared) | Word lists and expected answers, the same files as in the app's repository |

This is working code, kept as it was used. Many scripts need `data/` and `runs/`, which aren't here because most of the datasets can't be shared. The names of our private datasets, and of the tool that fetched them, are placeholders.

The tests that compare the engines (`nitpicky_model/test_*_parity.py`) also need the app: copy its `extension/` and `desktop/` folders in here and build them first.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Evaluate a model

Give the harness a gold M2 file and the model's output, one sentence per line, in the same order as the M2 file:

```
uv run python -m nitpicky_eval --ref gold.m2 --hyp output.txt
```

Add `--tokenized` if the output is already space-tokenized, or `--input FILE` with the raw text the model received if it wasn't the gold tokens. The report is written to `runs/<output name>.json`, with the output's ERRANT edits alongside it as an `.m2` file.

| Metric | Meaning |
|---|---|
| `correction` | ERRANT span correction: precision, recall and F0.5 |
| `detection` | ERRANT span detection: precision, recall and F0.5 |
| `sentences_changed` | Share of sentences the model changed |
| `words_changed` | Word-level edit distance divided by source words, across the corpus |
| `mean_sentence_words_changed` | The same measure, averaged per sentence |
| `clean_sentences_touched` | Share of sentences with no gold edits that the model changed |
| `sentences_adding_ai_tells` | Share of sentences where an edit adds a word from [the blocklist](shared/ai_tells.txt) |
| `ai_detector` | Optional. Average change in AI-detector score across the corpus; don't read it per text |

The AI-detector metric needs extra packages and a detector model:

```
uv sync --extra models
uv run python -m nitpicky_eval --ref gold.m2 --hyp output.txt --detector MODEL_ID --ai-label LABEL
```

## Run a baseline

Baselines need the same extra, and `llama-server` on your PATH for GGUF models. Progress is saved, so rerunning a stopped run resumes it.

```
uv run python -m nitpicky_eval.baselines --model coedit-large --benchmark conll14
```

Results go to `runs/<model>.<benchmark>.json`. `annotator0` is a reference that applies one human annotator's corrections, to show what careful human editing scores.

## Score a rewriter

Rewrite mode has its own test: 200 passages of human text in [eval_sets/rewrite_test.jsonl](eval_sets/rewrite_test.jsonl), made by `nitpicky_data.rewrite_set`.

```
uv run --extra models python -m nitpicky_eval.rewrite --model smaug --detector fakespot-ai/roberta-base-ai-text-detection-v1 --ai-label AI
```

Results go to `runs/<model>.rewrite.json`. `usable` is the headline: the share that really rewrote, kept the numbers, names, quotes, length, layout and alphabet, and added no AI-sounding words or sentence habits. The checks can't see every change in meaning, so read the outputs too.

## Test data

The data is not included. Check [DATA_LICENSES.md](docs/DATA_LICENSES.md) before downloading anything.

| Benchmark | Download | Gold file |
|---|---|---|
| CoNLL-2014 test | [conll14st-test-data.tar.gz](https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz) | `noalt/official-2014.combined.m2` |
| BEA-2019 dev | [wi+locness_v2.1.bea19.tar.gz](https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz) | `m2/ABCN.dev.gold.bea19.m2` |

Downloading the BEA-2019 archive enters you into its license agreements.

**Perfect scores aren't reachable.** Output that exactly matches one annotator's corrections doesn't score 1.0, because ERRANT re-derives the edits and doesn't always split them the way the gold file does:

| Benchmark | F0.5 when matching annotator 0 exactly |
|---|---|
| CoNLL-2014 test | 0.7967 |
| BEA-2019 dev | 0.8656 |

## Training data

Sources and their licenses are listed in [DATA_LICENSES.md](docs/DATA_LICENSES.md). Only the build below made with `--cleared-only` may be uploaded or used for a published model.

```
uv run python -m nitpicky_data.build --size 5000 --cleared-only
```

Files go to `data/train/`, and every example records its source. `eval_sets/voice_nochange.*` is a 500-sentence test of intentional style that should come back unchanged, built from public-domain books with `nitpicky_data.voice_set`.

## Train

Training compares two output formats: the corrected sentence (`rewrite`) and a list of edits (`edits`).

```
uv run python -m nitpicky_data.package
```

This renders the cleared training set into `data/package/`, next to a copy of the training scripts, and refuses anything local-only. Then, on a machine with an NVIDIA GPU, with a Hugging Face write token in `HF_TOKEN` and [llama.cpp](https://github.com/ggml-org/llama.cpp) cloned into the folder you run from:

```
pip install transformers==5.22.1 peft==0.21.2 accelerate==1.15.0
python data/package/train.py --format rewrite --run v1 --smoke
python data/package/train.py --format rewrite --run v1
```

The first run takes 20 steps and tests the whole path. Checkpoints go to a private Hugging Face repo, so running it again resumes a run that stopped.

To score a result, download its GGUF from that repo to `data/models/` and run:

```
uv run --extra models python -m nitpicky_eval.baselines --model nitpicky-rewrite-best --benchmark conll14
```

Add `--filter` to score the output after the voice filters in [nitpicky_model/edits.py](nitpicky_model/edits.py). Saved outputs are reused, so this doesn't rerun the model.

## Licence

The code is under [Apache 2.0](LICENSE). The models and the datasets have their own licences.
