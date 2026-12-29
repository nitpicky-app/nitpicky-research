from training.remote_teacher import corrections


def test_our_own_corrector_keeps_each_answer_with_its_sentence():
    asked = {}

    def ask(body, url):
        asked.update(body, url=url)
        piece = lambda t: {"tokens": [" " + t], "token_logprobs": [-0.25]}
        return [{"index": 1, "text": " She goes.\n", "logprobs": piece("She")}, {"index": 0, "text": " It {is} fine.", "logprobs": piece("It")}]

    rows = corrections({"prompt": "Fix: {}\nCorrected:"}, [{"id": "a", "text": "It {is} fine."}, {"id": "b", "text": "She go."}], ask)
    assert asked["prompt"] == ["Fix: It {is} fine.\nCorrected:", "Fix: She go.\nCorrected:"]
    assert asked["url"].endswith("/v1/completions") and asked["temperature"] == 0
    assert {r["id"]: r["greedy"] for r in rows} == {"a": "It {is} fine.", "b": "She goes."}
    assert rows[0] == {"id": "b", "greedy": "She goes.", "lp": [[" She", -0.25]]}


def test_no_log_probabilities_when_the_model_says_so():
    asked = {}

    def ask(body, url):
        asked.update(body)
        return [{"index": 0, "text": " He goes.", "logprobs": None}]
    rows = corrections({"prompt": "{}", "lp": False}, [{"id": 7, "text": "He go."}], ask)
    assert rows == [{"id": 7, "greedy": "He goes."}] and "logprobs" not in asked
