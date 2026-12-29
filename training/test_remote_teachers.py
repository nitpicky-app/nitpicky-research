"""uv run --no-sync python -m training.test_remote_teachers  (the parts of remote_teachers.py that need no model)"""
from training.remote_teachers import ARCHIVES, llama_prompt, parse_llama


def main():
    assert llama_prompt("I has a apple .", "plain") == "Rewrite the following text to make it grammatically correct.\nI has a apple .\nResult:"
    assert llama_prompt("x", "inst").startswith("[INST] ") and llama_prompt("x", "inst").endswith("[/INST] Result:")
    assert parse_llama(" I have an apple .\nRewrite the following") == "I have an apple ."
    assert parse_llama("Result: I have an apple .") == "I have an apple ."
    assert parse_llama("") == ""
    # Only shard files: llama13b's 26 GB single pytorch_model.bin must not match.
    assert not "llama13b/pytorch_model.bin".endswith(ARCHIVES["llama"][1])
    assert "llama13b/pytorch_model-00003-of-00011.bin".endswith(ARCHIVES["llama"][1])
    assert "ul2-20b/pytorch_model-00016-of-00016.bin".endswith(ARCHIVES["ul2"][1])
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
