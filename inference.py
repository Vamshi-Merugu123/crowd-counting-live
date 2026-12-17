"""Everything that touches the model. No Flask code lives here.

The preprocessing repeats notebook cells 9 and 12 (Resize -> ToTensor -> Normalize).
If either side changes, tests/parity will stop matching.
"""
import base64
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from torchvision.models.vgg import cfgs, make_layers

MODEL_DIR = Path(__file__).parent / "model"
WEIGHTS_FILE = MODEL_DIR / "final_crowd_counting_model.pth"
CONFIG_FILE = MODEL_DIR / "config.json"

ALLOWED_FORMATS = {"JPEG", "PNG"}
MIN_SIDE = 64
MAX_PIXELS = 40_000_000


class InvalidImage(ValueError):
    """The upload cannot be used. The message is safe to show to the user."""


class CSRNet(nn.Module):
    """Same layers, in the same order, as the notebook, so the weights load by name.

    The VGG-16 layers are built empty: the trained values come from our own file,
    so the 528 MB ImageNet download is not needed here.
    """

    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(*list(make_layers(cfgs["D"]).children())[:23])
        layers, channels = [], 512
        for out in (512, 512, 256, 128, 64):
            layers += [nn.Conv2d(channels, out, 3, padding=2, dilation=2),
                       nn.ReLU(inplace=True)]
            channels = out
        layers += [nn.Conv2d(64, 1, 1), nn.ReLU()]
        self.backend = nn.Sequential(*layers)

    def forward(self, x):
        return self.backend(self.frontend(x))


def open_image(data: bytes) -> Image.Image:
    """Turn uploaded bytes into an RGB image, or raise InvalidImage.

    The content is checked, not the file name, so a renamed text file is caught.
    """
    if not data:
        raise InvalidImage("The file is empty. Please choose a JPEG or PNG photo.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_FORMATS:
            raise InvalidImage(
                f"{image.format} images are not supported. Please upload a JPEG or PNG photo.")
        if image.width * image.height > MAX_PIXELS:
            raise InvalidImage("The image is too large. The limit is 40 megapixels.")
        if min(image.size) < MIN_SIDE:
            raise InvalidImage(
                f"The image is too small. Each side must be at least {MIN_SIDE} pixels.")
        image.load()
        # Phones store rotation as a tag; apply it so people are the right way up.
        return ImageOps.exif_transpose(image).convert("RGB")
    except InvalidImage:
        raise
    except Image.DecompressionBombError:
        raise InvalidImage("The image is too large. The limit is 40 megapixels.") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise InvalidImage(
            "This file is not a readable image. Please upload a JPEG or PNG photo.") from None


class CrowdCounter:
    """Loads the model once and answers predictions on the CPU."""

    def __init__(self, weights=WEIGHTS_FILE, config=CONFIG_FILE):
        for path in (weights, config):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Missing {path}. Run the export cells in the notebook and unzip "
                    "milestone3_export.zip into this folder (see README).")
        self.config = json.loads(Path(config).read_text())
        digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        if digest != self.config["weights_sha256"]:
            raise RuntimeError("The weights file and config.json are from different exports.")
        self.model = CSRNet()
        self.model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize(tuple(self.config["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(self.config["mean"], self.config["std"]),
        ])

    def density(self, image: Image.Image) -> np.ndarray:
        with torch.inference_mode():
            return self.model(self.transform(image).unsqueeze(0))[0, 0].numpy()

    def predict(self, image: Image.Image) -> dict:
        start = time.perf_counter()
        density = self.density(image)
        seconds = time.perf_counter() - start
        count = float(density.sum())
        error = self.config["relative_error_80"]
        low_train, high_train = self.config["train_count_range"]
        warning = None
        if count < low_train:
            warning = (f"This is below the smallest crowd the model was trained on "
                       f"({low_train} people), so do not rely on the number.")
        elif count > high_train:
            warning = (f"This is above the largest crowd the model was trained on "
                       f"({high_train} people), so do not rely on the number.")
        return {
            "count": count,
            "low": max(0.0, count * (1 - error)),
            "high": count * (1 + error),
            "peak": float(density.max()),
            "seconds": seconds,
            "warning": warning,
            "density": density,
        }


# Dark purple -> magenta -> orange -> pale yellow.
_STOPS = np.array([[40, 11, 84], [159, 42, 99], [229, 92, 48], [251, 180, 26],
                   [252, 255, 164]], dtype=np.float32)


def overlay(image: Image.Image, density: np.ndarray, max_side=1000) -> Image.Image:
    """Draw the density map over the photo. Colours are relative to this photo's peak."""
    photo = image.copy()
    photo.thumbnail((max_side, max_side))
    peak = float(density.max())
    if peak <= 0:
        return photo
    heat = Image.fromarray((density / peak * 255).astype(np.uint8))
    level = np.asarray(heat.resize(photo.size, Image.BILINEAR), dtype=np.float32) / 255
    position = level * (len(_STOPS) - 1)
    index = np.minimum(position.astype(int), len(_STOPS) - 2)
    fraction = (position - index)[..., None]
    colour = _STOPS[index] * (1 - fraction) + _STOPS[index + 1] * fraction
    alpha = np.clip(level * 2.5, 0, 0.75)[..., None]
    mixed = np.asarray(photo, dtype=np.float32) * (1 - alpha) + colour * alpha
    return Image.fromarray(mixed.astype(np.uint8))


def to_data_uri(image: Image.Image, max_side=1000) -> str:
    """Embed an image in the page, so uploads never have to be saved to disk."""
    small = image.copy()
    small.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
