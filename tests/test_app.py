"""Error handling and wiring. Uses a tiny stand-in model, so no weights are needed."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
from app import create_app  # noqa: E402


class StandIn:
    config = {"relative_error_80": 0.3, "validation": {"images": 45}}

    def predict(self, image):
        return {"count": 100.0, "low": 70.0, "high": 130.0, "peak": 0.1, "seconds": 0.0,
                "warning": None, "density": np.full((64, 64), 100 / 4096, np.float32)}


@pytest.fixture
def client():
    return create_app(StandIn()).test_client()


def picture(fmt="JPEG", size=(200, 120)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "grey").save(buffer, fmt)
    return buffer.getvalue()


def send(client, data, name="photo.jpg", path="/predict"):
    return client.post(path, data={"image": (io.BytesIO(data), name)})


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_valid_photo(client, fmt):
    page = send(client, picture(fmt))
    assert page.status_code == 200 and b"About 100 people" in page.data
    assert b"70 to 130" in page.data


@pytest.mark.parametrize("data,name,status,text", [
    (b"just some text", "notes.txt", 400, "not a readable image"),
    (b"just some text", "renamed.jpg", 400, "not a readable image"),
    (b"", "empty.jpg", 400, "file is empty"),
    (picture()[:400], "cut_off.jpg", 400, "not a readable image"),
    (picture("GIF"), "animation.gif", 400, "GIF images are not supported"),
    (picture(size=(20, 20)), "tiny.jpg", 400, "too small"),
    (b"0" * (11 * 1024 * 1024), "huge.jpg", 413, "larger than 10 MB"),
])
def test_invalid_upload(client, data, name, status, text):
    for path in ("/predict", "/api/predict"):
        reply = send(client, data, name, path)
        assert reply.status_code == status and text in reply.get_data(as_text=True)


def test_no_file(client):
    reply = client.post("/predict", data={})
    assert reply.status_code == 400 and "No file was chosen" in reply.get_data(as_text=True)


@pytest.mark.parametrize("name,kind", [("", "text/html"), ("worker.js", "text/javascript"),
                                       ("vendor/ort-wasm-simd-threaded.mjs", "text/javascript"),
                                       ("vendor/ort-wasm-simd-threaded.wasm", "application/wasm")])
def test_live_site(client, name, kind):
    reply = client.get("/live/" + name)
    assert reply.status_code == 200 and reply.content_type.startswith(kind)
    assert reply.headers["Cross-Origin-Opener-Policy"] == "same-origin"


def test_live_site_stays_in_its_folder(client):
    assert client.get("/live/../app.py").status_code == 404
