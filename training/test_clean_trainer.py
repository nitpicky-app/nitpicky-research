"""Trainer fixes for a plain encoder start and clean model choice. CPU, a tiny random DeBERTa."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gector_train as gt  # noqa: E402

TINY = "hf-internal-testing/tiny-random-DebertaModel"


def tiny_config():
    from gector import GECToRConfig

    labels = {"$KEEP": 0, "$DELETE": 1, "<OOV>": 2, "<PAD>": 3}
    return GECToRConfig(model_id=TINY, label2id=labels, id2label={v: k for k, v in labels.items()},
                        d_label2id={"$CORRECT": 0, "$INCORRECT": 1, "<PAD>": 2}, has_add_pooling_layer=False)


def first_weight(model):
    return next(p for n, p in model.named_parameters() if "embeddings.word_embeddings" in n).detach().clone()


def test_plain_start_keeps_weights():
    from gector import GECToR
    from transformers import AutoModel

    model = GECToR(config=tiny_config())
    plain = first_weight(AutoModel.from_pretrained(TINY))
    assert torch.equal(first_weight(model.bert)[: len(plain)], plain)  # GECToR adds one row for $START


def test_restore_still_works(tmp_path):
    from gector import GECToR

    model = GECToR(config=tiny_config())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)
    model.save_pretrained(tmp_path)
    again = gt.restore(str(tmp_path))
    assert torch.equal(first_weight(again), first_weight(model))


def test_cold_epochs_passed():
    cmd = gt.train_command({"name": "a", "train": "t.txt", "base": "b", "cold_epochs": 1})
    assert cmd[cmd.index("--n_cold_epochs") + 1] == "1"
    cmd = gt.train_command({"name": "a", "train": "t.txt", "base": "b"})
    assert cmd[cmd.index("--n_cold_epochs") + 1] == "0"


def test_plain_job_command():
    cmd = gt.train_command({"name": "s1", "train": "t.txt", "start": "plain", "base": "microsoft/deberta-base", "labels": "build",
                            "valid": "realec.dev.tagged"})
    assert "--restore_dir" not in cmd
    assert cmd[cmd.index("--model_id") + 1] == "microsoft/deberta-base"
    assert cmd[cmd.index("--n_max_labels") + 1] == "5000"
    assert cmd[cmd.index("--valid_file") + 1] == "realec.dev.tagged"


def test_clean_job_selects_on_realec():
    have = ["cweb-tune", "gmeg-wiki-dev", "realec-dev"]
    assert gt.select_sets({"select": ["realec-dev"]}, have) == ["realec-dev"]
    assert gt.select_sets({}, have) == ["cweb-tune", "gmeg-wiki-dev"]


def test_rows_checkpoints():
    """A job's save_rows reach the trainer, and a checkpoint is due when the rows seen cross a mark."""
    cmd = gt.train_command({"name": "s1", "train": "t.txt", "base": "b", "save_rows": [125000, 250000]})
    assert cmd[cmd.index("--save_rows") + 1] == "125000,250000"
    assert "--save_rows" not in gt.train_command({"name": "s1", "train": "t.txt", "base": "b"})
    marks = [125000, 250000, 500000]
    assert gt.crossed(124_992, 125_120, marks) == [125000]
    assert gt.crossed(125_120, 125_248, marks) == []
    assert gt.crossed(0, 600_000, marks) == marks


class _Out:
    def __init__(self, loss, acc, acc_d):
        self.loss, self.accuracy, self.accuracy_d = loss, torch.tensor(acc), torch.tensor(acc_d)


class _Model(torch.nn.Module):
    """Loss = w * batch value, so each step's loss is known."""
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids):
        x = input_ids.float().mean()
        return _Out(self.w * x, x / 10, x / 20)


class _Acc:
    is_main_process = True

    def accumulate(self, model):
        import contextlib
        return contextlib.nullcontext()

    def backward(self, loss):
        loss.backward()


def test_train_logs_the_mean_of_every_step_and_counts_rows():
    """Train() read six numbers back from the GPU each step (GPU 42% busy on server CPUs); the logged means must not change."""
    batches = [{"input_ids": torch.full((32, 4), v)} for v in (1, 2, 3, 4, 5)] + [{"input_ids": torch.full((7, 4), 6)}]
    model, rows = _Model(), []
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    log = gt.train(model, batches, opt, None, _Acc(), 0, False, at_rows=rows.append)
    assert abs(log["loss"] - 3.5) < 1e-6 and abs(log["accuracy"] - 0.35) < 1e-6 and abs(log["accuracy_d"] - 0.175) < 1e-6
    assert rows == [32, 32, 32, 32, 32, 7]


def test_train_loader_prepares_batches_in_workers():
    """The dataset tokenizes each sentence when a batch is built; in the main thread that left the GPU waiting."""
    loader = gt.make_loader(list(range(10)), 4, shuffle=True)
    assert loader.num_workers >= 4 and loader.pin_memory and loader.persistent_workers


def test_big_training_sets_load_in_the_main_process():
    """Workers each touch the whole dataset's pages: on 4M rows that multiplied memory use."""
    loader = gt.make_loader(range(2_000_000), 32, shuffle=False)
    assert loader.num_workers == 0


def test_stop_rows_ends_the_pass_there():
    """The 100k-row checkpoint was lost with its machine; the same seeded pass, stopped at the same row count, makes it again."""
    cmd = gt.train_command({"name": "g", "train": "t.txt", "base": "b", "stop_rows": 64})
    assert cmd[cmd.index("--stop_rows") + 1] == "64"
    assert "--stop_rows" not in gt.train_command({"name": "g", "train": "t.txt", "base": "b"})
    batches, seen = [{"input_ids": torch.full((32, 4), v)} for v in (1, 2, 30, 40)], []

    def at_rows(n):
        seen.append(n)
        return sum(seen) >= 64

    model = _Model()
    log = gt.train(model, batches, torch.optim.SGD(model.parameters(), lr=0.0), None, _Acc(), 0, False, at_rows=at_rows)
    assert seen == [32, 32] and abs(log["loss"] - 1.5) < 1e-6


def test_jobs_run_as_one_chain_per_gpu():
    from job_clean_std import chains

    assert chains([{"name": "a"}, [{"name": "b"}, {"name": "c", "base": "b-best"}]]) == [[{"name": "a"}], [{"name": "b"}, {"name": "c", "base": "b-best"}]]


def test_sure_keeps_leaves_out_only_likely_misses():
    """clean-partial v1 gave no $KEEP at all in the rows with human fixes and the tagger learned to edit everything."""
    import job_clean_std as k

    words = ["$START", "In", "addition", "he", "have", "a", "car", "."]
    labels = ["<PAD>", "<PAD>", "<PAD>", "<PAD>", "$REPLACE_has", "<PAD>", "<PAD>", "<PAD>"]
    p = [0.0, 0.01, 0.02, 0.01, 0.0, 0.4, 0.01, 0.29]
    assert k.sure_keeps(words, labels, p, 0.3) == ["$KEEP", "$KEEP", "<PAD>", "$KEEP", "$REPLACE_has", "<PAD>", "$KEEP", "$KEEP"]
    fixes = [None] * 5 + ["$REPLACE_x", None, None]  # filled in only where the human left a likely mistake; an opener gets its comma
    assert k.sure_keeps(words, labels, p, 0.3, fixes) == ["$KEEP", "$KEEP", "$APPEND_,", "$KEEP", "$REPLACE_has", "$REPLACE_x", "$KEEP", "$KEEP"]
    assert k.sure_keeps(["$START", "In", "addition", "to", "it"], ["<PAD>"] * 5, [0.0] * 5, 0.3, [None] * 5)[2] == "<PAD>"
    assert k.sure_keeps(["$START", "However", ",", "no"], ["<PAD>"] * 4, [0.0] * 4, 0.3) == ["$KEEP"] * 4
    assert k.sure_keeps(["$START", "However", "no"], ["$KEEP", "$APPEND_,", "$KEEP"], [0.0] * 3, 0.3) == ["$KEEP", "$APPEND_,", "$KEEP"]


def test_every_batch_of_an_accumulated_step_counts():
    """zero_grad() stood between forward and backward, and accelerate runs it on the step that updates, so it wiped the gradients
    of the three batches before: until then every tagger learned from one row in four."""
    from accelerate import Accelerator

    acc = Accelerator(cpu=True, gradient_accumulation_steps=4)
    model = _Model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = torch.utils.data.DataLoader([{"input_ids": torch.tensor([v])} for v in (1, 2, 3, 6)], batch_size=1)
    model, opt, loader = acc.prepare(model, opt, loader)
    gt.train(model, loader, opt, None, acc, 0, False)
    assert abs(float(model.w) - (1.0 - 0.1 * (1 + 2 + 3 + 6) / 4)) < 1e-6  # only the last batch: 1 - 0.1 * 6 / 4


def test_a_job_can_set_its_accumulation():
    """The old recipe without the wasted work is "accumulation": 1 and "stop_rows": a quarter of the file."""
    assert "--accumulation 4" in " ".join(gt.train_command({"name": "g", "train": "t.txt", "base": "b"}))
    assert "--accumulation 1" in " ".join(gt.train_command({"name": "g", "train": "t.txt", "base": "b", "accumulation": 1}))


def test_a_job_can_set_its_batch():
    """TH1 on a 16 GB T4: 16 sentences x 8 is the same 128 a step as 32 x 4, in half the memory."""
    assert "--batch_size 32" in " ".join(gt.train_command({"name": "g", "train": "t.txt", "base": "b"}))
    cmd = " ".join(gt.train_command({"name": "g", "train": "t.txt", "base": "b", "batch": 16, "accumulation": 8}))
    assert "--batch_size 16" in cmd and "--accumulation 8" in cmd
