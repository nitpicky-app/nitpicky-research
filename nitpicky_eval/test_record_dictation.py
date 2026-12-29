"""Checks for our recorder (record_dictation.py) and its scorer (dictation_owner.py). No microphone and no sound are used.
Run: uv run --no-sync python -m nitpicky_eval.test_record_dictation"""
import json
import shutil
import sys
import tempfile
import wave
from pathlib import Path

from . import dictation_e2e, dictation_owner as do, record_dictation as rd

ROOT = Path(__file__).resolve().parent.parent
SET = [json.loads(line) for line in (ROOT / "shared" / "fixtures" / "dictation-cleanup.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
E2E = ROOT / "data" / "dictation-clips" / "e2e200"
SILENCE = b"\0\0" * 16000  # one second


def test_plan_is_fixed_and_apart_from_the_check_half():
    plan = rd.make_plan(SET)
    assert len(plan) == 60 and len({p["id"] for p in plan}) == 60
    assert sum(p["kind"] == "unchanged" for p in plan) == 15, "15 of 60 must not change"
    assert plan == rd.make_plan(SET), "a fixed seed gives the same plan every time"
    position = {r["id"]: i for i, r in enumerate(SET)}
    assert all(position[p["id"]] % 2 == 1 for p in plan), "only the build half (odd 0-based positions); the check half stays apart"
    assert {k for p in plan for k in p} == {"id", "text", "expected", "kind"}
    small = rd.make_plan(SET, 20)
    assert len(small) == 20 and sum(p["kind"] == "unchanged" for p in small) == 5


def test_a_session_saves_each_clip_and_resumes():
    with tempfile.TemporaryDirectory() as d:
        plan = rd.make_plan(SET, 8)
        s = rd.Session(Path(d), plan)
        assert s.current()["id"] == plan[0]["id"] and not s.recorded()
        s.save(SILENCE)
        s.next()
        s.save(SILENCE[:16000])  # half a second
        s.save(SILENCE)          # redo of the same sentence: replaces, never doubles
        s.next()
        s.skip()
        rows = json.loads(Path(d, "manifest.json").read_text(encoding="utf8"))
        assert [r["id"] for r in rows] == [plan[0]["id"], plan[1]["id"]]
        assert rows[1]["seconds"] == 1.0 and rows[1]["voice"] == "owner" and rows[1]["wav"] == plan[1]["id"] + ".wav"
        assert rows[0]["text"] == plan[0]["text"] and rows[0]["expected"] == plan[0]["expected"] and rows[0]["kind"] == plan[0]["kind"]
        assert all(Path(d, r["wav"]).exists() for r in rows)
        again = rd.Session(Path(d), plan)  # a new run picks up at the first sentence with no clip and no skip
        assert again.current()["id"] == plan[3]["id"], again.current()
        assert again.done() == 3 and not again.finished()


def test_a_skip_does_not_delete_a_clip_and_the_run_can_finish():
    with tempfile.TemporaryDirectory() as d:
        plan = rd.make_plan(SET, 4)
        s = rd.Session(Path(d), plan)
        s.save(SILENCE)
        s.skip()  # a recorded sentence stays recorded
        assert s.recorded()
        for _ in plan[1:]:
            s.next()
            s.skip()
        assert rd.Session(Path(d), plan).finished()
        assert [r["id"] for r in json.loads(Path(d, "manifest.json").read_text(encoding="utf8"))] == [plan[0]["id"]]


def test_the_wav_is_16k_mono_16_bit():
    with tempfile.TemporaryDirectory() as d:
        rd.write_wav(Path(d, "a.wav"), SILENCE)
        with wave.open(str(Path(d, "a.wav"))) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 16000)
        assert Path(d, "a.wav").read_bytes()[36:40] == b"data", "plain 44-byte header: the Rust CLI looks for the first 'data'"


def test_level_meter_and_quiet_warning():
    loud = b"\x00\x40" * 100   # 16384 = half scale
    quiet = b"\x10\x00" * 100  # 16 of 32768
    assert rd.peak(b"") == 0 and rd.peak(SILENCE) == 0
    assert abs(rd.peak(loud) - 0.5) < 1e-3
    assert rd.too_quiet(rd.peak(quiet)) and not rd.too_quiet(rd.peak(loud))


def test_device_choice():
    names = ["Microphone Array (Intel)", "Headset (Jabra)", "Stereo Mix"]
    assert rd.find_device(names, None) is None, "no choice = the system default"
    assert rd.find_device(names, "1") == 1
    assert rd.find_device(names, "jabra") == 1
    for bad in ("9", "nothing like it"):
        try:
            rd.find_device(names, bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad!r} should be refused")


def test_winmm_structures_match_windows_and_devices_list():
    assert sys.platform == "win32"
    import ctypes
    assert ctypes.sizeof(rd.WAVEFORMATEX) == 18 and ctypes.sizeof(rd.WAVEINCAPSW) == 80
    assert ctypes.sizeof(rd.WAVEHDR) == (48 if ctypes.sizeof(ctypes.c_void_p) == 8 else 32)
    assert isinstance(rd.input_devices(), list)  # listing opens nothing


class FakeMic:
    """Hands over 50 ms of a steady tone each poll; touches no audio device."""
    def poll(self):
        return b"\x00\x10" * 800

    def close(self):
        pass


def test_the_window_saves_a_held_take_and_refuses_a_blip():
    with tempfile.TemporaryDirectory() as d:
        app = rd.App(rd.Session(Path(d), rd.make_plan(SET, 4)), FakeMic(), "fake")
        app.root.withdraw()
        try:
            app.press(None)
            for _ in range(20):
                app.tick_once()
            app.state = "tail"
            app.finish()  # 20 chunks = one second, level 12%
            assert app.s.recorded() and "Saved" in app.status.cget("text"), app.status.cget("text")
            app.advance()
            app.press(None)
            app.tick_once()
            app.finish()  # 50 ms: a blip
            assert not app.s.recorded() and "Too short" in app.status.cget("text")
            app.skip()
            assert app.s.index == 2 and json.loads(Path(d, "skipped.json").read_text(encoding="utf8")) == [app.s.plan[1]["id"]]
        finally:
            app.root.destroy()


def fake_result(rows, **kw):
    return {"model": "cohere-nano", "clips": 60, "wer": 0.05, "meetsBar": False,
            "reviewed": {"clips": 60, "wer": 0.05, "recall": [30, 38, 45], "falseChanges": [1, 15], "exactCorrected": [rows, 60]}, **kw}


def test_the_table_shows_the_four_numbers_and_the_bar():
    t = do.table(fake_result(51))
    assert "51 of 60 exact" in t and "85.0%" in t and "(d)" in t
    assert "met" in t and "NOT met" not in t, t
    assert "(a)" in t and "5.00%" in t and "(b)" in t and "30 of 38" in t and "(c)" in t and "1 of 15" in t
    assert "NOT met" in do.table(fake_result(50)) and "needs 51" in do.table(fake_result(50))


def test_the_scorer_runs_the_rust_path_on_an_owner_shaped_folder():
    manifest = {m["id"]: m for m in json.loads((E2E / "manifest.json").read_text(encoding="utf8"))}
    ids = ["dc-001", "dc-002", "dc-nc-01", "dc-nc-02"]
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d, "owner")
        folder.mkdir()
        rows = []
        for i in ids:
            shutil.copy(E2E / manifest[i]["wav"], folder / manifest[i]["wav"])
            rows.append({**manifest[i], "voice": "owner"})
        (folder / "manifest.json").write_text(json.dumps(rows), encoding="utf8")
        before = dictation_e2e.CLIPS
        result = do.score_folder(folder, ["cohere-nano"], Path(d, "out.json"))
        assert dictation_e2e.CLIPS == before, "the e2e script's clip folder is put back"
        r = result[0]
        assert r["clips"] == 4 and r["reviewed"]["exactCorrected"][1] == 4 and r["reviewed"]["falseChanges"][1] == 2
        assert [x["id"] for x in r["rows"]] == ids and all(x["heard"] for x in r["rows"]), "every clip went through the speech model"
        assert json.loads(Path(d, "out.json").read_text(encoding="utf8"))["results"][0]["clips"] == 4
        assert "of 4 exact" in do.table(r)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL CHECKS PASSED")
