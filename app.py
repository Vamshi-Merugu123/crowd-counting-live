"""Flask routes only. The photo model is behind inference.py; live video runs in the browser (docs/)."""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from inference import CrowdCounter, InvalidImage, open_image, overlay, to_data_uri

MAX_MB = 10
LIVE_SITE = Path(__file__).parent / "docs"
# Windows can report the wrong type for scripts, and browsers then refuse to run them.
FILE_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}


def create_app(counter=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
    counter = counter or CrowdCounter()  # loaded once, not on every request

    def read_upload():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            raise InvalidImage("No file was chosen. Please choose a JPEG or PNG photo.")
        return open_image(upload.read())

    @app.get("/")
    def index():
        return render_template("index.html", max_mb=MAX_MB)

    @app.post("/predict")
    def predict():
        image = read_upload()
        result = counter.predict(image)
        return render_template(
            "result.html", result=result, config=counter.config,
            photo=to_data_uri(image),
            heatmap=to_data_uri(overlay(image, result["density"])))

    @app.post("/api/predict")
    def api_predict():
        """Same path as /predict, but unrounded JSON. The parity check uses this."""
        result = counter.predict(read_upload())
        result.pop("density")
        return jsonify(result)

    @app.get("/live/")
    @app.get("/live/<path:name>")
    def live(name="index.html"):
        """The same files that GitHub Pages publishes as the website."""
        reply = send_from_directory(LIVE_SITE, name, mimetype=FILE_TYPES.get(Path(name).suffix))
        # These two headers let the browser use several processor cores.
        reply.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        reply.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        return reply

    def fail(message, status):
        if request.path.startswith("/api/"):
            return jsonify(error=message), status
        return render_template("index.html", max_mb=MAX_MB, error=message), status

    @app.errorhandler(InvalidImage)
    def invalid_image(error):
        return fail(str(error), 400)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(error):
        return fail(f"The file is larger than {MAX_MB} MB. Please choose a smaller photo.", 413)

    return app


if __name__ == "__main__":
    try:
        application = create_app()
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Cannot start: {error}")
    application.run(host="127.0.0.1", port=5000)
