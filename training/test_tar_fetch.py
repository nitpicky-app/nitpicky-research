"""uv run --no-sync python -m training.test_tar_fetch  (parallel ranged fetches give back the exact files)"""
import functools
import http.server
import os
import tarfile
import tempfile
import threading

from training import tar_fetch


class Ranged(http.server.SimpleHTTPRequestHandler):
    """A static server that honours single byte ranges, as S3 does."""

    def do_GET(self):
        path = self.translate_path(self.path)
        data = open(path, "rb").read()
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.split("=")[1].split("-")
            data = data[int(a):int(b) + 1]
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    with tempfile.TemporaryDirectory() as root:
        files = {f"m/part-{k}-of-00005.bin": os.urandom(300_000 + 7919 * k) for k in range(5)}
        files["m/config.json"] = b'{"a": 1}'
        for name, data in files.items():
            os.makedirs(os.path.join(root, "src", os.path.dirname(name)), exist_ok=True)
            open(os.path.join(root, "src", name), "wb").write(data)
        with tarfile.open(os.path.join(root, "m.tar"), "w") as t:
            for name in files:
                t.add(os.path.join(root, "src", name), arcname=name)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Ranged, directory=root))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/m.tar"
        out = os.path.join(root, "out")
        tar_fetch.fetch_all(url, out, ["-of-00005.bin", "config.json"], workers=4, chunk=100_000)
        for name, data in files.items():
            assert open(os.path.join(out, name), "rb").read() == data, name
        server.shutdown()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
