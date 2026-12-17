"""Run the Milestone 3 tests against the real model and save the results.

    python collect_evidence.py

Every check goes through the Flask application, not straight to the model.
Writes evidence/results.json, which build_report.py reads.
"""
import csv
import io
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

from app import create_app
from inference import CrowdCounter

HERE = Path(__file__).parent
PARITY = HERE / "tests" / "parity"
UNSEEN = HERE / "tests" / "unseen"
TOLERANCE = 0.01  # people: equal to two decimal places


def post(client, data, name):
    reply = client.post("/api/predict", data={"image": (io.BytesIO(data), name)})
    return reply.status_code, reply.get_json()


def parity(client):
    rows = []
    for ref in json.loads((PARITY / "notebook_outputs.json").read_text()):
        status, got = post(client, (PARITY / ref["file"]).read_bytes(), ref["file"])
        if status != 200:
            sys.exit(f"{ref['file']}: {got['error']}")
        rows.append({
            "file": ref["file"], "true_count": ref["true_count"],
            "notebook": ref["count"], "app": got["count"],
            "notebook_peak": ref["peak"], "app_peak": got["peak"],
            "match": abs(ref["count"] - got["count"]) < TOLERANCE
            and abs(ref["peak"] - got["peak"]) < 0.001,
        })
    return rows


def unseen(client):
    with open(UNSEEN / "unseen.csv", newline="", encoding="utf-8-sig") as handle:
        listed = [row for row in csv.DictReader(handle) if row["file"].strip()]
    rows = []
    for row in listed:
        path = UNSEEN / row["file"].strip()
        if not path.exists():
            sys.exit(f"unseen.csv lists {path.name}, but it is not in tests/unseen/")
        status, got = post(client, path.read_bytes(), path.name)
        if status != 200:
            sys.exit(f"{path.name}: {got['error']}")
        people = row["people"].strip()
        rows.append({"file": path.name, "description": row["description"].strip(),
                     "people": int(people) if people else None,
                     "count": got["count"], "low": got["low"], "high": got["high"],
                     "warning": got["warning"]})
    return rows


def invalid(client, good):
    cases = [("Text file", "notes.txt", b"this is not a photo"),
             ("Text file renamed to .jpg", "renamed.jpg", b"this is not a photo"),
             ("Photo cut off part-way", "cut_off.jpg", good[:len(good) // 3]),
             ("Empty file", "empty.jpg", b""),
             ("File over 10 MB", "huge.jpg", b"0" * (11 * 1024 * 1024))]
    rows = []
    for label, name, data in cases:
        status, got = post(client, data, name)
        rows.append({"case": label, "status": status, "message": got.get("error", "ACCEPTED")})
    rows.append({"case": "No file chosen", "status": (r := client.post("/api/predict")).status_code,
                 "message": r.get_json().get("error", "ACCEPTED")})
    status, _ = post(client, good, "photo.jpg")
    return rows, status == 200  # the app still works after all of that


def timing(client, good, runs=10):
    post(client, good, "warmup.jpg")  # the first run is slower and is not counted
    model, total = [], []
    for _ in range(runs):
        start = time.perf_counter()
        _, got = post(client, good, "photo.jpg")
        total.append(time.perf_counter() - start)
        model.append(got["seconds"])
    return {"runs": runs, "model_median": statistics.median(model),
            "total_median": statistics.median(total), "total_max": max(total)}


def main():
    try:
        start = time.perf_counter()
        counter = CrowdCounter()
        load_seconds = time.perf_counter() - start
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Cannot start: {error}")
    client = create_app(counter).test_client()

    parity_rows = parity(client)
    good = (PARITY / parity_rows[0]["file"]).read_bytes()
    invalid_rows, still_works = invalid(client, good)
    results = {
        "parity": parity_rows, "unseen": unseen(client),
        "invalid": invalid_rows, "works_after_invalid": still_works,
        "timing": timing(client, good) | {"load": load_seconds},
        "machine": {"system": f"{platform.system()} {platform.release()}",
                    "cpu": platform.processor() or platform.machine(),
                    "threads": torch.get_num_threads(),
                    "python": platform.python_version(), "torch": torch.__version__},
    }
    (HERE / "evidence").mkdir(exist_ok=True)
    (HERE / "evidence" / "results.json").write_text(json.dumps(results, indent=2))

    print("\nPARITY (notebook / application)")
    for r in parity_rows:
        print(f"  {r['file']:16} {r['notebook']:10.3f} {r['app']:10.3f}  "
              f"{'match' if r['match'] else 'DIFFERENT'}")
    print("\nUNSEEN")
    for r in results["unseen"]:
        print(f"  {r['file']:24} estimate {r['count']:7.0f}   actual {r['people']}")
    if len(results["unseen"]) < 3:
        print("  ! The brief needs at least three. Add photos and list them in unseen.csv.")
    print("\nINVALID")
    for r in invalid_rows:
        print(f"  {r['case']:27} {r['status']}  {r['message']}")
    t = results["timing"]
    print(f"\nTIME  model {t['model_median']:.2f} s, whole request {t['total_median']:.2f} s "
          f"(median of {t['runs']})\n\nSaved evidence/results.json")


if __name__ == "__main__":
    main()
