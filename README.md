# Crowd Counting for Venue Safety

Counts people in photos and live video, using CSRNet fine-tuned on ShanghaiTech Part A. CMP020L016 Deep Learning Applications, 2026/27.

It is a student prototype. It can be wrong by hundreds of people, so it must not be the only
basis for a safety decision.

## Run it

On Windows, double-click `run_app.bat`. In VS Code, open this folder and press F5 (after running
`run_app.bat` once). Or use Command Prompt:

Needs Python 3.10 or later, plus `model/final_crowd_counting_model.pth` and `model/config.json`.

```
git clone <your repository URL>
cd crowd-counting-app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Use Command Prompt on Windows; PowerShell may block the activate script. On macOS or Linux, activate with `source .venv/bin/activate`. Then open http://127.0.0.1:5000

The photo page is at http://127.0.0.1:5000 and live video is at http://127.0.0.1:5000/live/

## Live video and the website

`docs/` is a complete website. It runs the models inside the browser, so it needs no server and the video
never leaves the device. To publish it, push this repository to GitHub, then open
**Settings > Pages**, choose **Deploy from a branch**, select `main` and `/docs`, and save.

Two models work together:

- **Crowd model:** this project's CSRNet, compressed to 8-bit (14 MB instead of 56 MB). On the 182 Part A test
  photos its mean absolute error is 93.6, against 94.3 for the full model.
- **Person detector:** YOLOX-tiny, a ready-made model that was not trained in this project. CSRNet learned only
  from crowds of 33 or more, so when it finds fewer than 20 people the detector counts them one by one.
  The value 20 was chosen on the 400 Part B training photos. On the 316 Part B test photos the switch makes no
  real difference (error 27.1 with or without it); its benefit is for small groups near the camera.

Not tested: accuracy on labelled video of dense crowds. Each frame is counted separately, people are not tracked,
and the number shown is the middle value of the last five readings.

## Test it

```
pip install -r requirements-dev.txt
python -m pytest
python collect_evidence.py
```

`pytest` checks error handling and needs no weights. `collect_evidence.py` uses the real model. It
needs the three ShanghaiTech photos in `tests/parity/`, which the notebook exports and which are
not republished here.

## Where the unseen photos come from

`campus_1.jpg` and `campus_2.jpg` are frames of `vtest.avi`, and `indoor.png` is `basketball1.png`, all from
the OpenCV sample data (Apache 2.0 repository).

## Third-party parts

YOLOX-tiny (Megvii, Apache 2.0), ONNX Runtime Web (Microsoft, MIT), and `docs/sample/campus.mp4`, made from
OpenCV's `vtest.avi`.

## What is where

| Path | Purpose |
|---|---|
| `app.py` | Flask routes and error messages |
| `inference.py` | Model definition, preprocessing, prediction, heatmap |
| `docs/` | Live video website, published by GitHub Pages |
| `model/` | Weights and `config.json`, written by the notebook |
| `templates/`, `static/` | The web pages |
| `tests/` | Automated tests, parity references, unseen photos |
| `collect_evidence.py`, `build_report.py` | Milestone 3 test results and document |
