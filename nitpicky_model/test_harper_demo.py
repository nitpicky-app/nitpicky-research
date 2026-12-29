"""The demo text through the desk pipeline (Python reference). The fixture is shared/fixtures/demo_text.json:
the text, and the output it must give: ten fixes (the, That;s, an language, misspellled, shoul dn't, an lifesaver, ned, too worry, abuot,
faster that) and none of Harper's style changes (no Oxford comma, "not online" stays, "ms" stays). The JS and Rust ports assert the same.
Slow: it loads the models (about 2 minutes).

uv run --extra models python -m nitpicky_model.test_harper_demo
"""
import json
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "shared" / "fixtures" / "demo_text.json"


def main():
    from nitpicky_eval.rules_new_run import desk_pipeline
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    got = desk_pipeline([fx["text"]])[0]
    assert got == fx["expected"], "\n--- got ---\n" + got + "\n--- expected ---\n" + fx["expected"]
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
