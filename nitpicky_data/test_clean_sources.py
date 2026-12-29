"""The clean source list."""
import pytest

from nitpicky_data import clean_sources as cs


def test_mix_refuses_unknown_source():
    with pytest.raises(ValueError, match="clang8"):
        cs.check_rows([{"src": "realec", "text": "a", "target": "a"}, {"src": "clang8", "text": "b", "target": "b"}])


def test_se_rows_dated():
    assert cs.se_dump_ok({"src": "stackexchange", "dump": "2024-03-31"})
    assert not cs.se_dump_ok({"src": "stackexchange", "dump": "2024-06-30"})
    assert not cs.se_dump_ok({"src": "stackexchange"})
    with pytest.raises(ValueError, match="dump"):
        cs.check_rows([{"src": "stackexchange", "dump": "2024-06-30", "text": "x", "target": "x"}])


def test_no_realec_dev_text_in_training(monkeypatch):
    monkeypatch.setattr(cs, "held_out_texts", lambda: frozenset({"We see a huge huge incline in Japan."}))
    cs.check_rows([{"src": "realec", "text": "Something else.", "target": "Something else."}])
    with pytest.raises(ValueError, match="held-out"):
        cs.check_rows([{"src": "unchanged_gutenberg", "text": "We see a huge huge incline in Japan.", "target": "x"}])
    with pytest.raises(ValueError, match="held-out"):
        cs.check_rows([{"src": "realec", "text": "y", "target": "We see a huge huge incline in Japan."}])
