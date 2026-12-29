"""The shipped Light folder : data/onnx/light-lre1-ship holds exactly the files of fixtures/light_lre1_ship.json (name, bytes,
sha256), its config.json turns the wide easy gate on, and its spelling.json is Standard's layer with one SP set (sp == sp_browser, so the desktop's tier and the
browser's give the same Light). Skipped (and says so) when the folder isn't there; it is git-ignored. They must be uploaded at release (nitpicky-app on Hugging Face).
uv run --no-sync python -m nitpicky_model.test_light_ship [--write]   (--write rewrites the manifest from the folder)"""
import hashlib
import json
import sys
from pathlib import Path

FOLDER = Path("data/onnx/light-lre1-ship")
MANIFEST = Path(__file__).parent / "fixtures" / "light_lre1_ship.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    if "--write" in sys.argv:
        files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(FOLDER.iterdir())}
        MANIFEST.write_text(json.dumps({"folder": str(FOLDER), "files": files}, indent=1) + "\n", encoding="utf-8")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    if not FOLDER.is_dir():
        print(f"SKIP {FOLDER}: folder missing")
        return
    assert sorted(p.name for p in FOLDER.iterdir()) == sorted(manifest), "the folder's files are not the manifest's"
    for name, want in manifest.items():
        assert (FOLDER / name).stat().st_size == want["bytes"], f"{name}: size"
        assert sha256(FOLDER / name) == want["sha256"], f"{name}: sha256"
    config = json.loads((FOLDER / "config.json").read_text(encoding="utf-8"))
    assert config["easy_wide"] is True, "config.json: easy_wide"
    spelling = json.loads((FOLDER / "spelling.json").read_text(encoding="utf-8"))
    assert spelling["sp"] == spelling["sp_browser"], "spelling.json: one SP set"
    assert spelling["bf"]["keep_rerank"] and spelling["bf"]["agree_case"], "spelling.json: BF1 on"
    assert not any(FOLDER.glob("mlm*")) and not any(FOLDER.glob("detector*")), "Light has no masked-LM or detector graph"
    total = sum(w["bytes"] for w in manifest.values())
    print(f"light_ship: {len(manifest)} files, {total / 1e6:.1f} MB ({total / 2**20:.1f} MiB), ok")


if __name__ == "__main__":
    main()
