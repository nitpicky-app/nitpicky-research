"""uv run --extra models python -m training.test_dpo"""
import math

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from training.dpo import dpo_loss, sequence_log_probs, usable_rejection
from training.gates import problems
from training.reword import usable_pair
from training.train import pad


def main():
    assert usable_rejection("She went home.", "She subsequently returned to her residence.")
    assert not usable_rejection("She went home.", "She went home.")  # no rewrite
    assert not usable_rejection("She went home.", "")
    assert not usable_rejection("She went home.", "She returned.\nHere is another option.")  # a chatty reply
    assert not usable_rejection("She went home.", " ".join(["word"] * 20))  # rambling

    human = "Sam Lee paid 300 dollars in Paris last spring, and he never regretted spending that money."
    assert usable_pair(human, "Last spring in Paris, Sam Lee spent 300 dollars, a purchase he has never once regretted.")
    assert not usable_pair(human, human)
    assert not usable_pair(human, "Last spring in Paris, Sam Lee spent 400 dollars, a purchase he has never once regretted.")
    assert not usable_pair(human, "Here is the rewrite: last spring in Paris, Sam Lee spent 300 dollars and never regretted it.")
    assert not usable_pair("Not for fourteen years had he taken a holiday away from his wife and family.",
                           "For fourteen years, he had gone on holiday away from his wife and his family.")  # meaning flipped
    assert problems(human, human) == []
    assert problems("It works.", "") == ["empty"]

    torch.manual_seed(13)
    config = AutoConfig.for_model("qwen3", vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                  num_key_value_heads=2, head_dim=16, layer_types=["full_attention"] * 2, max_window_layers=2)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    # The prompt is 5, 6. Chosen answers 7 and rejected answers 8 9, so padding gets tested too.
    rows = [{"input_ids": [5, 6, 7], "labels": [-100, -100, 7]}, {"input_ids": [5, 6, 8, 9], "labels": [-100, -100, 8, 9]}]
    batch = {k: torch.tensor(v) for k, v in pad(rows, 0).items()}

    with torch.no_grad():
        reference = sequence_log_probs(model, batch)
        full = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.log_softmax(-1)
    assert math.isclose(reference[0].item(), full[0, 1, 7].item(), rel_tol=1e-5), "padding must stay out of the score"
    assert math.isclose(reference[1].item(), full[1, 1, 8].item() + full[1, 2, 9].item(), rel_tol=1e-5)

    # With no change from the reference, the loss is log 2.
    assert math.isclose(dpo_loss(reference, reference).item(), math.log(2), rel_tol=1e-5)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(25):
        optimizer.zero_grad()
        loss = dpo_loss(sequence_log_probs(model, batch), reference)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = sequence_log_probs(model, batch)
    assert after[0] - reference[0] > after[1] - reference[1], "training must move toward chosen and away from rejected"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
