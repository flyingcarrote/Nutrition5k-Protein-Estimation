"""Dependency-light local demo for P5; no external services or uploaded-file storage.

Run ``python web_demo.py`` and open http://127.0.0.1:7860. Uses the same actual
P2/P3 inference backend with the P4-selected M3 champion, without Gradio.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
import warnings
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError

from inference import DEFAULT_ROOT, PhotoEstimator, sample_dishes
from web_ui import PAGE

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_JSON_BYTES = ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 1024
MAX_IMAGE_PIXELS = 25_000_000
Image.init()
# Pillow recognizes MPO through its JPEG decoder. AVIF availability depends on
# the installed Pillow version and codecs.
PHOTO_DECODERS = tuple(name for name in ("JPEG", "PNG", "WEBP", "AVIF") if name in Image.OPEN)
PHOTO_FORMAT_MESSAGE = "This photo could not be opened. Export it as JPEG or PNG in Preview, then select the exported file."


def decode_upload(encoded: str) -> Image.Image:
    """Decode only bounded, non-animated raster images, with bomb warnings fatal."""
    if not isinstance(encoded, str):
        raise ValueError(PHOTO_FORMAT_MESSAGE)
    if encoded.startswith("data:"):
        header, separator, encoded = encoded.partition(",")
        # Browsers can label the very same JPEG in different ways. The header
        # describes the transport; Pillow checks the actual image format below.
        if not separator or not header.lower().endswith(";base64"):
            raise ValueError(PHOTO_FORMAT_MESSAGE)
    if not encoded or len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("The image must be no larger than 10 MB.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("The uploaded image could not be read.") from exc
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("The image must be no larger than 10 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw), formats=PHOTO_DECODERS) as probe:
                # MPO is a JPEG containing additional pictures (for example an
                # auxiliary gain map). Only its primary JPEG enters M1 and A1.
                if probe.format != "MPO" and getattr(probe, "n_frames", 1) != 1:
                    raise ValueError("Choose a still photograph instead of an animation.")
                if probe.width * probe.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Use an image with at most 25 million pixels.")
                probe.verify()
            # Keep EXIF orientation for the shared inference preprocessing.
            with Image.open(BytesIO(raw), formats=PHOTO_DECODERS) as source:
                source.load()
                return source.copy()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError(PHOTO_FORMAT_MESSAGE) from exc


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], estimator, examples: list[dict]):
        if address[0] != "127.0.0.1":
            raise ValueError("The research demo may only bind to 127.0.0.1.")
        self.estimator = estimator
        self.examples = {sample["dish_id"]: sample for sample in examples}
        self.inference_lock = threading.Lock()
        self.page = PAGE.encode("utf-8")
        super().__init__(address, DemoHandler)


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "P5LocalDemo"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, format, *args):
        # Do not write photo bytes or request contents to logs.
        pass

    def _local_request(self) -> bool:
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "") not in hosts:
            self._json({"error": "Use the localhost demo address."}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {"http://" + host for host in hosts}:
            self._json({"error": "Requests must come from this local demo."}, 403)
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._json({"error": "Cross-site requests are not accepted."}, 403)
            return False
        return True

    def _reply(self, body: bytes, mime: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, data: dict, status: int = 200):
        self._reply(json.dumps(data, allow_nan=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        if path == "/":
            self._reply(self.server.page, "text/html; charset=utf-8")
        elif path == "/api/examples":
            self._json({"examples": [{"id": sample_id, "image_url": "/api/example/" + sample_id,
                                      "mode": "champion_rgbd", "label": "M3 + paired depth"}
                                     for sample_id in self.server.examples]})
        elif path.startswith("/api/example/"):
            sample_id = path.removeprefix("/api/example/")
            sample = self.server.examples.get(sample_id)
            if sample is None:
                self._json({"error": "Example not found."}, 404)
                return
            # Only this fixed manifest-derived allowlist is served; no arbitrary paths.
            with Image.open(sample["image_path"]) as source:
                buffer = BytesIO()
                source.convert("RGB").save(buffer, format="PNG")
            self._reply(buffer.getvalue(), "image/png")
        else:
            self._json({"error": "Not found."}, 404)

    def do_POST(self):
        if not self._local_request():
            return
        if urlsplit(self.path).path != "/api/predict":
            self._json({"error": "Not found."}, 404)
            return
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            self._json({"error": "Send a JSON image request."}, 415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0 or size > MAX_JSON_BYTES:
            self._json({"error": "Choose an image up to 10 MB."}, 413)
            return
        photo = None
        example_id = None
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("The image upload was incomplete.")
            request = json.loads(raw)
            if not isinstance(request, dict) or set(request) not in ({"image_base64"}, {"example_id"}):
                raise ValueError("Send exactly one image_base64 or example_id field.")
            if "example_id" in request:
                example_id = request["example_id"]
                if not isinstance(example_id, str) or example_id not in self.server.examples:
                    raise ValueError("Choose one of the listed RGB-D examples.")
            else:
                photo = decode_upload(request["image_base64"])
        except (ValueError, UnicodeError, TimeoutError) as exc:
            self._json({"error": str(exc) if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError)
                        else "The image request could not be read."}, 400)
            return
        if not self.server.inference_lock.acquire(blocking=False):
            if photo is not None:
                photo.close()
            self._json({"error": "An estimate is running. Please try again in a moment."}, 429)
            return
        try:
            # Example IDs select their own fixed RGB + depth pair. Uploaded bytes
            # can only enter the RGB fallback; they never inherit example depth.
            result = (self.server.estimator.predict_example(example_id) if example_id is not None
                      else self.server.estimator.predict(photo))
            self._json(result)
        except Exception:
            self._json({"error": "The estimate failed. Check the local model setup and try another photo."}, 500)
        finally:
            self.server.inference_lock.release()
            if photo is not None:
                photo.close()


def self_test() -> dict:
    """Exercise validation and HTTP routing in memory, without binding a socket."""
    import unittest
    from types import SimpleNamespace

    class UploadChecks(unittest.TestCase):
        def test_valid_photo(self):
            buffer = BytesIO()
            Image.new("RGB", (40, 30), "white").save(buffer, format="PNG")
            image = decode_upload(base64.b64encode(buffer.getvalue()).decode())
            self.assertEqual(image.size, (40, 30))

        def test_jpeg_with_browser_mime_variants(self):
            payload = BytesIO()
            Image.new("RGB", (32, 24), "red").save(payload, "JPEG")
            encoded = base64.b64encode(payload.getvalue()).decode()
            for mime in ("image/jpeg", "image/jpg", "", "application/octet-stream"):
                with self.subTest(mime=mime), decode_upload(f"data:{mime};base64,{encoded}") as photo:
                    self.assertEqual(photo.size, (32, 24))
                    self.assertGreater(photo.getpixel((0, 0))[0], 245)

        def test_phone_jpeg_with_auxiliary_image_uses_primary(self):
            payload = BytesIO()
            primary = Image.new("RGB", (24, 32), "red")
            auxiliary = Image.new("RGB", (12, 16), "blue")
            primary.save(payload, "MPO", save_all=True, append_images=[auxiliary])
            with Image.open(BytesIO(payload.getvalue())) as fixture:
                self.assertEqual((fixture.format, fixture.n_frames), ("MPO", 2))
            with decode_upload(base64.b64encode(payload.getvalue()).decode()) as photo:
                self.assertEqual(photo.size, primary.size)
                self.assertGreater(photo.getpixel((0, 0))[0], 245)

        def test_unsupported_or_animated_data_labeled_as_jpeg(self):
            first = Image.new("RGB", (8, 8), "red")
            second = Image.new("RGB", (8, 8), "blue")
            for fmt, options in (("TIFF", {}), ("PNG", {"save_all": True, "append_images": [second]})):
                with self.subTest(fmt=fmt):
                    payload = BytesIO()
                    first.save(payload, fmt, **options)
                    encoded = base64.b64encode(payload.getvalue()).decode()
                    with self.assertRaises(ValueError):
                        decode_upload(f"data:image/jpeg;base64,{encoded}")

        def test_reject_invalid_data(self):
            for value in (None, "", "%%%", base64.b64encode(b"not a photo").decode(), "data:image/svg+xml;base64,AAAA"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    decode_upload(value)

        def test_oversize_encoded_input(self):
            with self.assertRaises(ValueError):
                decode_upload("A" * (((MAX_IMAGE_BYTES + 2) // 3) * 4 + 4))

    class MemorySocket:
        def __init__(self, request):
            self.incoming = BytesIO(request)
            self.outgoing = BytesIO()

        def makefile(self, mode, buffering=-1):
            return self.incoming

        def sendall(self, data):
            self.outgoing.write(data)

        def settimeout(self, value):
            pass

    class FakeEstimator:
        def predict(self, photo):
            return {"test_only": True, "decoded_size": list(photo.size), "mode": "rgb_fallback"}

        def predict_example(self, dish_id):
            return {"test_only": True, "example_id": dish_id, "mode": "champion_rgbd"}

    class RoutingChecks(unittest.TestCase):
        def call(self, path="/", body=None, extra_headers=None):
            method = "POST" if body is not None else "GET"
            headers = {"Host": "127.0.0.1:7860", "Connection": "close"}
            if body is not None:
                headers.update({"Content-Type": "application/json", "Content-Length": str(len(body))})
            headers.update(extra_headers or {})
            request = (f"{method} {path} HTTP/1.1\r\n" + "".join(f"{key}: {value}\r\n" for key, value in headers.items()) + "\r\n").encode() + (body or b"")
            sock = MemorySocket(request)
            server = SimpleNamespace(server_address=("127.0.0.1", 7860), page=b"<title>Test page</title>",
                                     examples={"dish_test": {"dish_id": "dish_test"}},
                                     estimator=FakeEstimator(), inference_lock=threading.Lock())
            DemoHandler(sock, ("127.0.0.1", 12345), server)
            head, _, content = sock.outgoing.getvalue().partition(b"\r\n\r\n")
            return int(head.split()[1]), content

        def test_fixed_routes_only(self):
            self.assertEqual(self.call("/")[0], 200)
            self.assertEqual(self.call("/api/examples")[0], 200)
            self.assertEqual(self.call("/api/example/../../inference.py")[0], 404)
            self.assertEqual(self.call("/inference.py")[0], 404)

        def test_valid_predict_route(self):
            buffer = BytesIO()
            Image.new("RGB", (30, 40)).save(buffer, format="PNG")
            body = json.dumps({"image_base64": base64.b64encode(buffer.getvalue()).decode()}).encode()
            status, content = self.call("/api/predict", body)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(content)["decoded_size"], [30, 40])
            self.assertEqual(json.loads(content)["mode"], "rgb_fallback")

        def test_champion_example_route(self):
            status, content = self.call("/api/predict", b'{"example_id":"dish_test"}')
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(content)["mode"], "champion_rgbd")
            self.assertEqual(json.loads(content)["example_id"], "dish_test")

        def test_example_ids_are_allowlisted_and_cannot_mix_with_upload(self):
            for request in [{"example_id": "../../model.onnx"}, {"example_id": "unknown"},
                            {"example_id": ["dish_test"]},
                            {"example_id": "dish_test", "image_base64": "unused"},
                            {"image_base64": "unused", "depth_path": "/tmp/fake.npy"}]:
                with self.subTest(request=request):
                    self.assertEqual(self.call("/api/predict", json.dumps(request).encode())[0], 400)

        def test_invalid_origin_host_and_body(self):
            self.assertEqual(self.call("/api/predict", b"{}", {"Origin": "https://example.com"})[0], 403)
            self.assertEqual(self.call("/", extra_headers={"Host": "example.com"})[0], 403)
            self.assertEqual(self.call("/api/predict", b"{}", {"Sec-Fetch-Site": "cross-site"})[0], 403)
            self.assertEqual(self.call("/api/predict", b"{}")[0], 400)
            self.assertEqual(self.call("/api/predict", b"{}", {"Content-Type": "text/plain"})[0], 415)
            self.assertEqual(self.call("/api/predict", b"{}", {"Content-Length": str(MAX_JSON_BYTES + 1)})[0], 413)

    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(UploadChecks),
                               unittest.defaultTestLoader.loadTestsFromTestCase(RoutingChecks)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    return {"status": "passed", "tests": result.testsRun,
            "scope": "bounded raster validation and in-memory HTTP routing; fake predictor for route checks"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port from 1024 to 65535.")
    print("Loading the frozen ingredient and nutrition models...", flush=True)
    estimator = PhotoEstimator(args.root)
    try:
        server = DemoServer(("127.0.0.1", args.port), estimator, sample_dishes(args.root, count=4))
    except OSError as exc:
        if isinstance(exc, PermissionError):
            raise SystemExit("This environment does not permit a localhost server. Run `python3 web_demo.py` "
                             "from the P5 folder in your normal Terminal, then open http://127.0.0.1:7860.") from None
        raise SystemExit(f"Could not start the local demo on port {args.port}. Close another server or try "
                         "`python3 web_demo.py --port 7861`.") from None
    print(f"P5 photo demo: http://127.0.0.1:{server.server_address[1]}", flush=True)
    print("Local access only. Stop with Ctrl+C.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
