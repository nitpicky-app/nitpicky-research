"""Record your own voice for the dictation real-voice test (about 10 minutes for the default 60 sentences).

    uv run --no-sync python -m nitpicky_eval.record_dictation [--count 60] [--device NAME-OR-NUMBER] [--list-devices] [--folder DIR]
    uv run --no-sync python -m nitpicky_eval.dictation_owner        # then score what you recorded

One sentence at a time, in the words a person would say it, fillers and self-corrections included: say it naturally, the um and the correction are part of it. HOLD SPACE
while you speak, let go when you finish (the recorder keeps a third of a second before and after). Then P plays it back, hold Space again to redo it, N or Enter goes to the
next sentence, S skips it, Q or Esc quits. Every clip is saved the moment you let go, and the next run picks up where you stopped.

Saved in data/dictation-clips/owner/ (git-ignored through data/): one 16 kHz mono 16-bit wav per sentence and manifest.json (the same shape as e2e200's, so dictation_e2e
scores it as it is: id, wav, text = what you were asked to say, expected = the clean text, kind, voice "owner", seconds). skipped.json lists the skipped ids.
The sentences: 60 (45 of the clean-up kinds, 15 that must not change) drawn with a fixed seed from the build half of shared/fixtures/dictation-cleanup.jsonl (odd 0-based
positions); the check half, kept apart for the synthetic voice, is never used. Nothing is sent anywhere.
Microphone: Windows' own waveIn (ctypes, nothing to install; sounddevice is not in .venv). Playback: winsound.
"""
import argparse
import ctypes
import json
import random
import sys
import time
import wave
from array import array
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SET = ROOT / "shared" / "fixtures" / "dictation-cleanup.jsonl"
FOLDER = ROOT / "data" / "dictation-clips" / "owner"
RATE = 16000
SEED = 20261212
QUIET = 0.05   # a peak under 5% of full scale: too quiet to trust
LOUD = 0.98    # a peak this high has clipped
MIN_SECONDS = 0.5


def make_plan(rows, count=60, seed=SEED):
    """`count` sentences (a quarter must not change) drawn with a fixed seed from the build half of `rows` (odd 0-based positions), in a fixed mixed order."""
    build = [r for i, r in enumerate(rows) if i % 2 == 1]
    same = [r for r in build if r["kind"] == "unchanged"]
    changed = [r for r in build if r["kind"] != "unchanged"]
    rng = random.Random(seed)
    n_same = min(round(count * 0.25), len(same))
    plan = rng.sample(same, n_same) + rng.sample(changed, min(count - n_same, len(changed)))
    rng.shuffle(plan)
    return [{k: r[k] for k in ("id", "text", "expected", "kind")} for r in plan]


def write_wav(path, pcm):
    """`pcm`: 16 kHz mono 16-bit little-endian bytes. Python's wave writes the plain 44-byte header the Rust CLI reads."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def peak(pcm):
    """The loudest sample as a share of full scale (0 to 1)."""
    return max(map(abs, array("h", pcm[: len(pcm) // 2 * 2])), default=0) / 32768


def too_quiet(p):
    return p < QUIET


def find_device(names, spec):
    """None (the system default) or the input device's number from `--device`: a number from --list-devices, or part of a name."""
    if spec is None:
        return None
    if spec.isdigit() and int(spec) < len(names):
        return int(spec)
    for i, n in enumerate(names):
        if not spec.isdigit() and spec.lower() in n.lower():
            return i
    sys.exit(f"No input device {spec!r}. Choose one of:\n" + "\n".join(f"  {i}: {n}" for i, n in enumerate(names)))


class Session:
    """Where the recording stands. The manifest on disk is the memory: a sentence is done when it has a clip in it or its id is in skipped.json."""

    def __init__(self, folder, plan):
        self.folder, self.plan = Path(folder), plan
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index = next((i for i, p in enumerate(plan) if not self._done(p["id"])), len(plan) - 1)

    def _read(self, name):
        path = self.folder / name
        return json.loads(path.read_text(encoding="utf8")) if path.exists() else []

    def _write(self, name, data):
        tmp = self.folder / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf8")
        tmp.replace(self.folder / name)  # a crash never leaves half a manifest

    def _done(self, id):
        return id in self._skipped() or any(r["id"] == id for r in self._read("manifest.json"))

    def _skipped(self):
        return self._read("skipped.json")

    def current(self):
        return self.plan[self.index]

    def recorded(self):
        return any(r["id"] == self.current()["id"] for r in self._read("manifest.json"))

    def done(self):
        return sum(self._done(p["id"]) for p in self.plan)

    def finished(self):
        return self.done() == len(self.plan)

    def count_recorded(self):
        return len(self._read("manifest.json"))

    def save(self, pcm):
        """Write the clip for the current sentence (replacing an earlier take) and its manifest row."""
        p = self.current()
        write_wav(self.folder / (p["id"] + ".wav"), pcm)
        row = {**p, "wav": p["id"] + ".wav", "voice": "owner", "seconds": round(len(pcm) / 2 / RATE, 2)}
        self._write("manifest.json", [r for r in self._read("manifest.json") if r["id"] != p["id"]] + [row])
        self._write("skipped.json", [i for i in self._skipped() if i != p["id"]])

    def skip(self):
        """Mark the current sentence skipped, unless it has a clip."""
        id = self.current()["id"]
        if not self.recorded() and id not in self._skipped():
            self._write("skipped.json", self._skipped() + [id])

    def next(self):
        self.index = min(self.index + 1, len(self.plan) - 1)


# ---- the microphone: Windows waveIn through ctypes (polling, no callbacks, no threads) ----

class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("wFormatTag", ctypes.c_ushort), ("nChannels", ctypes.c_ushort), ("nSamplesPerSec", ctypes.c_uint), ("nAvgBytesPerSec", ctypes.c_uint),
                ("nBlockAlign", ctypes.c_ushort), ("wBitsPerSample", ctypes.c_ushort), ("cbSize", ctypes.c_ushort)]


class WAVEHDR(ctypes.Structure):
    _fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", ctypes.c_uint), ("dwBytesRecorded", ctypes.c_uint), ("dwUser", ctypes.c_size_t), ("dwFlags", ctypes.c_uint),
                ("dwLoops", ctypes.c_uint), ("lpNext", ctypes.c_void_p), ("reserved", ctypes.c_size_t)]


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [("wMid", ctypes.c_ushort), ("wPid", ctypes.c_ushort), ("vDriverVersion", ctypes.c_uint), ("szPname", ctypes.c_wchar * 32), ("dwFormats", ctypes.c_uint),
                ("wChannels", ctypes.c_ushort), ("wReserved1", ctypes.c_ushort)]


WAVE_MAPPER, WHDR_DONE = 0xFFFFFFFF, 1
_winmm = ctypes.WinDLL("winmm") if sys.platform == "win32" else None


def input_devices():
    """The names of the input devices; opens none of them. A device's number here is the --device number."""
    out = []
    for i in range(_winmm.waveInGetNumDevs()):
        caps = WAVEINCAPSW()
        _winmm.waveInGetDevCapsW(ctypes.c_size_t(i), ctypes.byref(caps), ctypes.sizeof(caps))
        out.append(caps.szPname)
    return out


class Mic:
    """An open input device that hands over what it hears (16 kHz mono 16-bit) each time `poll` is called, every 50 ms in eight buffers."""
    CHUNK = RATE // 20 * 2  # bytes in 50 ms

    def __init__(self, device=None):
        fmt = WAVEFORMATEX(1, 1, RATE, RATE * 2, 2, 16, 0)
        self.handle = ctypes.c_void_p()
        self._check(_winmm.waveInOpen(ctypes.byref(self.handle), WAVE_MAPPER if device is None else device, ctypes.byref(fmt), 0, 0, 0))
        self.bufs = []
        for _ in range(8):
            raw = ctypes.create_string_buffer(self.CHUNK)
            hdr = WAVEHDR(ctypes.cast(raw, ctypes.c_void_p), self.CHUNK, 0, 0, 0, 0, None, 0)
            self._check(_winmm.waveInPrepareHeader(self.handle, ctypes.byref(hdr), ctypes.sizeof(hdr)))
            self._check(_winmm.waveInAddBuffer(self.handle, ctypes.byref(hdr), ctypes.sizeof(hdr)))
            self.bufs.append((raw, hdr))
        self.at = 0
        self._check(_winmm.waveInStart(self.handle))

    @staticmethod
    def _check(rc):
        if rc:
            text = ctypes.create_unicode_buffer(256)
            _winmm.waveInGetErrorTextW(rc, text, 256)
            raise RuntimeError(f"microphone: {text.value or rc}")

    def poll(self):
        out = b""
        while True:
            raw, hdr = self.bufs[self.at]
            if not hdr.dwFlags & WHDR_DONE:
                return out
            out += raw.raw[: hdr.dwBytesRecorded]
            self._check(_winmm.waveInAddBuffer(self.handle, ctypes.byref(hdr), ctypes.sizeof(hdr)))
            self.at = (self.at + 1) % len(self.bufs)

    def close(self):
        _winmm.waveInReset(self.handle)
        for _, hdr in self.bufs:
            _winmm.waveInUnprepareHeader(self.handle, ctypes.byref(hdr), ctypes.sizeof(hdr))
        _winmm.waveInClose(self.handle)


# ---- the window ----

class App:
    NOTE = "Say it naturally; the um and the correction are part of it. Hold Space while you speak."
    NOTE_SAME = "Say it naturally, just as it is written. Hold Space while you speak."

    def __init__(self, session, mic, device_name):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.s, self.mic = tk, session, mic
        self.root = r = tk.Tk()
        r.title("Record your voice for the dictation test")
        r.geometry("820x470")
        self.head = tk.Label(r, text="", font=("Segoe UI", 11), fg="#555")
        self.head.pack(pady=(14, 0))
        tk.Label(r, text=f"Microphone: {device_name}", font=("Segoe UI", 10), fg="#555").pack()
        self.sentence = tk.Label(r, text="", font=("Segoe UI", 22), wraplength=760, justify="center")
        self.sentence.pack(pady=24, expand=True)
        self.note = tk.Label(r, text="", font=("Segoe UI", 11), fg="#555")
        self.note.pack()
        self.meter = ttk.Progressbar(r, length=360, maximum=100)
        self.meter.pack(pady=(14, 4))
        self.status = tk.Label(r, text="", font=("Segoe UI", 12), wraplength=760)
        self.status.pack(pady=4)
        row = tk.Frame(r)
        row.pack(pady=14)
        for label, cmd in (("Play back (P)", self.play), ("Redo", self.redo), ("Next (N)", self.advance), ("Skip (S)", self.skip), ("Quit (Q)", self.quit)):
            tk.Button(row, text=label, command=cmd, width=13, takefocus=0).pack(side="left", padx=5)
        r.bind("<KeyPress-space>", self.press)
        r.bind("<KeyRelease-space>", self.release)
        for keys, cmd in ((("p", "P"), self.play), (("n", "N", "Return"), self.advance), (("s", "S"), self.skip), (("q", "Q", "Escape"), self.quit)):
            for k in keys:
                r.bind(f"<{k}>", lambda e, c=cmd: c())
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self.state, self.ring, self.take, self.level, self.release_id, self.quiet_until = "idle", deque(maxlen=7), [], 0.0, None, 0.0
        self.show()
        self.tick()

    def show(self):
        s = self.s
        if s.finished():
            self.head.config(text=f"All {len(s.plan)} sentences done ({s.count_recorded()} recorded)")
            self.sentence.config(text="That's all. Thank you.")
            self.note.config(text="Close this window, then score it:  python -m nitpicky_eval.dictation_owner")
            return
        p = s.current()
        self.head.config(text=f"Sentence {s.index + 1} of {len(s.plan)}   ({s.count_recorded()} recorded)" + ("   - recorded, hold Space to redo" if s.recorded() else ""))
        self.sentence.config(text=p["text"])
        self.note.config(text=self.NOTE_SAME if p["kind"] == "unchanged" else self.NOTE)

    def say(self, text, color="#000"):
        self.status.config(text=text, fg=color)

    def tick(self):
        self.tick_once()
        self.root.after(25, self.tick)

    def tick_once(self):
        data = self.mic.poll()
        if data:
            self.level = max(peak(data), self.level * 0.85)
            (self.take if self.state != "idle" else self.ring).append(data)
        self.meter["value"] = min(self.level, 1) * 100

    def press(self, _):
        if self.release_id:  # key auto-repeat sends release+press while held: it is still held
            self.root.after_cancel(self.release_id)
            self.release_id = None
        if self.state != "idle" or self.s.finished():
            return
        import winsound
        winsound.PlaySound(None, winsound.SND_PURGE)
        self.take = [] if time.monotonic() < self.quiet_until else list(self.ring)  # a third of a second before the press, unless playback was just heard
        self.state = "recording"
        self.say("Recording... let go when you finish.", "#b00020")

    def release(self, _):
        if self.state == "recording":
            self.release_id = self.root.after(60, self._tail)

    def _tail(self):
        self.release_id = None
        self.state = "tail"
        self.root.after(350, self.finish)

    def finish(self):
        pcm, self.state = b"".join(self.take), "idle"
        self.take, self.ring = [], deque(maxlen=7)
        p, secs = peak(pcm), len(pcm) / 2 / RATE
        if secs < MIN_SECONDS:
            return self.say("Too short; nothing saved. Hold Space the whole time you speak.", "#b00020")
        self.s.save(pcm)
        self.show()
        if too_quiet(p):
            self.say(f"Saved, but too quiet (peak {p:.0%}). Move closer or raise the microphone volume, then Redo.", "#b00020")
        elif p > LOUD:
            self.say("Saved, but it clipped. Move back or lower the microphone volume, then Redo.", "#b00020")
        else:
            self.say(f"Saved ({secs:.1f} s, level {p:.0%}). P plays it back, N is next.", "#0a6b2b")

    def play(self):
        if not self.s.finished() and self.s.recorded():
            import winsound
            path = self.s.folder / (self.s.current()["id"] + ".wav")
            self.quiet_until = time.monotonic() + (path.stat().st_size - 44) / (RATE * 2) + 0.6
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.say("Nothing recorded for this sentence yet.")

    def redo(self):
        self.say("Hold Space and say it again; the new take replaces the old one.")

    def advance(self):
        if self.s.finished() or not self.s.recorded():
            return self.say("Record it first, or press Skip.")
        self.s.next()
        self.show()
        self.say("")

    def skip(self):
        if self.s.finished():
            return
        if self.s.recorded():
            return self.say("This one is recorded; press Next.")
        self.s.skip()
        self.s.next()
        self.show()
        self.say("Skipped.")

    def quit(self):
        self.mic.close()
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--count", type=int, default=60, help="how many sentences (default 60; 100 at most)")
    ap.add_argument("--device", help="input device: a number or part of a name (see --list-devices); default is the Windows default")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--folder", type=Path, default=FOLDER)
    a = ap.parse_args(argv)
    names = input_devices()
    if a.list_devices:
        print("\n".join(f"{i}: {n}" for i, n in enumerate(names)) or "no input devices")
        return
    if not names:
        sys.exit("No microphone found.")
    device = find_device(names, a.device)
    rows = [json.loads(line) for line in SET.read_text(encoding="utf8").splitlines() if line.strip()]
    session = Session(a.folder, make_plan(rows, a.count))
    print(f"{len(session.plan)} sentences, {session.done()} already done; clips go to {a.folder}")
    mic = Mic(device)
    App(session, mic, "Windows default input" if device is None else names[device]).root.mainloop()
    print(f"{session.count_recorded()} recorded of {len(session.plan)}. Score them: python -m nitpicky_eval.dictation_owner")


if __name__ == "__main__":
    main()
