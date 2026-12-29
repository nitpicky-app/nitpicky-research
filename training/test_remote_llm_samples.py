"""uv run --no-sync python -m training.test_remote_llm_samples  (remote_llm's sampling mode on a tiny random model, CPU)

peft and bitsandbytes aren't installed on the test machine, so peft is stubbed: correct() and write_samples() never touch it.
"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).parent))  # remote_llm imports run_state as a sibling, as on the machine
sys.modules.setdefault("peft", types.SimpleNamespace(**{n: None for n in (
    "LoraConfig", "get_peft_model", "get_peft_model_state_dict", "prepare_model_for_kbit_training", "set_peft_model_state_dict")}))

import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

import remote_llm  # noqa: E402


def test_two_stage_split():
    """STAGE2_ROWS=20000 of 100,000 rows: stage 1 is rows 0..79,999 (warm-up, decay to 0 at its end), stage 2 the
    last 20,000 at LR2 = LR / 4 (its own warm-up and decay)."""
    rows = list(range(100_000))
    first, second = remote_llm.stage_split(rows, 20_000)
    assert first == rows[:80_000] and second == rows[80_000:]
    steps, s1 = 3125, 2500  # 100,000 and 80,000 rows at an effective batch of 32
    f = lambda s: remote_llm.lr_factor(s, steps, s1)
    assert 0.98 < max(f(s) for s in range(s1)) <= 1.0 and f(s1 - 1) < 0.001  # stage 1 peaks at LR, ends near 0
    assert 0.23 < max(f(s) for s in range(s1, steps)) <= 0.25 and f(steps - 1) < 0.001  # stage 2 peaks at LR / 4
    assert abs(remote_llm.lr_factor(10, steps, 0) - min(1.0, 11 / remote_llm.WARMUP) * max(0.0, (steps - 10) / steps)) < 1e-12  # no stage 2: as before


def test_push_to_private_repo():
    """The adapter folder and the GGUF go to a PRIVATE repo from the box,
    the token file is read once and deleted, and HF_STATUS says what made it."""
    calls = []

    class Api:
        def create_repo(self, repo, private, exist_ok):
            calls.append(("create", repo, private))

        def upload_folder(self, folder_path, path_in_repo, repo_id, commit_message):
            calls.append(("folder", folder_path, repo_id))

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
            calls.append(("file", path_or_fileobj, repo_id))
            raise OSError("network down")

    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            os.mkdir("m-adapter")
            open("m.Q4_K_M.gguf", "w").close()
            open(".hf_token", "w").write("secret")
            remote_llm.push(["m-adapter", "m.Q4_K_M.gguf"], "me/nitpicky-12b-clean", api=lambda token: Api(), tries=2, wait=0)
            assert not os.path.exists(".hf_token")
            status = open("HF_STATUS").read().splitlines()
        finally:
            os.chdir(cwd)
    assert calls[0] == ("create", "me/nitpicky-12b-clean", True)
    assert ("folder", "m-adapter", "me/nitpicky-12b-clean") in calls
    assert calls.count(("file", "m.Q4_K_M.gguf", "me/nitpicky-12b-clean")) == 2  # retried
    assert status == ["ok m-adapter", "failed m.Q4_K_M.gguf"]


def main():
    tok = remote_llm.tokenizer("HuggingFaceTB/SmolLM2-135M-Instruct")  # cached locally: only its tokenizer is used
    torch.manual_seed(1)
    config = AutoConfig.for_model("llama", vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=2, num_key_value_heads=2)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    texts = ["She go home.", "A much longer sentence that needs fixing , with spaces .", "Hi."]

    greedy = remote_llm.correct(tok, model, texts, budget=60)
    assert sorted(greedy) == [0, 1, 2] and all(isinstance(v, str) for v in greedy.values())
    assert remote_llm.correct(tok, model, texts, budget=60) == greedy, "greedy is deterministic"

    torch.manual_seed(0)
    sampled = remote_llm.correct(tok, model, texts, budget=60, samples=4)
    assert sorted(sampled) == [0, 1, 2] and all(isinstance(v, list) and len(v) == 4 for v in sampled.values())
    assert any(len(set(v)) > 1 for v in sampled.values()), "a random model's plain samples must differ"
    torch.manual_seed(0)
    assert remote_llm.correct(tok, model, texts, budget=60, samples=4) == sampled, "seeded sampling repeats"

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x-samples.outputs.jsonl"
        rows = [{"benchmark": b, "i": i, "text": t, "context": ""} for b, i, t in (("a", 0, texts[0]), ("b", 0, texts[1]), ("a", 1, texts[2]))]
        remote_llm.write_samples(str(path), tok, model, rows, 3)
        got = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [(g["benchmark"], g["i"]) for g in got] == [("a", 0), ("a", 1), ("b", 0)], got
        assert all(isinstance(g["greedy"], str) and len(g["samples"]) == 3 for g in got)
        same = remote_llm.correct(tok, model, [texts[0], texts[2]])  # the same batch as group "a" (a random model's near-ties move with padding)
        assert [got[0]["greedy"], got[1]["greedy"]] == [same[0], same[1]]
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
