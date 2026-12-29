"""What a clean Light's spelling file takes from today's, and from the clean typo table."""
from nitpicky_eval.clean_light import spelling


def test_spelling_keeps_lights_settings_and_takes_the_clean_table():
    light = {"sp": {"common": False}, "channel": {"a": {"old": 1}}}
    assert spelling(light, {"a": {"new": 2}, "unused": 3}) == {"sp": {"common": False}, "channel": {"a": {"new": 2}}}
    assert light["channel"] == {"a": {"old": 1}}


def test_a_folder_with_a_large_model_is_scored_as_thorough(tmp_path, monkeypatch):
    from nitpicky_eval import clean_std
    monkeypatch.setattr(clean_std, "ROOT", tmp_path)
    (tmp_path / "std").mkdir()
    (tmp_path / "thor/large").mkdir(parents=True)
    assert clean_std.place("std") == ("standard", tmp_path / "std") and clean_std.place("thor") == ("thorough", tmp_path / "thor")
    assert clean_std.place("today") == ("standard", clean_std.TODAY) and clean_std.place("today-thorough") == ("thorough", clean_std.TODAY)
