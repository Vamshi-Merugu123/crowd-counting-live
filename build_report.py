"""Write the Milestone 3 document from the measured results.

    python build_report.py --name "Your Name" --github https://github.com/you/repo --laptop "Dell XPS, Core i7-1165G7"

Reads evidence/results.json, model/config.json and the screenshots in evidence/.
Anything that is missing appears in yellow, so it cannot be submitted by accident.
"""
import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
EVIDENCE = HERE / "evidence"
M2_MAE = 99.03  # validation error reported in Milestone 2


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.2)
        section.top_margin = section.bottom_margin = Cm(2)
        for name, size, before, after in (("Normal", 11, 0, 6), ("Title", 20, 0, 4),
                                          ("Heading 1", 14, 12, 4), ("Heading 2", 11.5, 8, 3)):
            style = self.doc.styles[name]
            style.font.name, style.font.size = "Arial", Pt(size)
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            for key in list(fonts.attrib):
                if "Theme" in key:
                    del fonts.attrib[key]
            for key in ("ascii", "hAnsi", "eastAsia", "cs"):
                fonts.set(qn(f"w:{key}"), "Arial")
            style.paragraph_format.space_before = Pt(before)
            style.paragraph_format.space_after = Pt(after)
            if name != "Normal":
                style.font.color.rgb = RGBColor(0x28, 0x0B, 0x54)
                style.font.bold = True
        border = self.doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
        if border is not None:
            self.doc.styles["Title"].element.pPr.remove(border)

    def write(self, paragraph, text, size=None):
        """**bold**, `code`, and [[missing]] for yellow gaps."""
        import re
        for part in re.split(r"(\*\*.+?\*\*|`.+?`|\[\[.+?\]\])", text):
            if not part:
                continue
            if part.startswith("[["):
                run = paragraph.add_run("[" + part[2:-2] + "]")
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif part.startswith("**"):
                run = paragraph.add_run(part[2:-2])
                run.bold = True
            elif part.startswith("`"):
                run = paragraph.add_run(part[1:-1])
                run.font.name = "Courier New"
            else:
                run = paragraph.add_run(part)
            if size:
                run.font.size = Pt(size)
        return paragraph

    def p(self, text, keep=False):
        """keep=True holds the paragraph on the same page as what follows."""
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.keep_with_next = keep
        return self.write(paragraph, text)

    def h(self, text, level=1):
        self.doc.add_heading(text, level)

    def code(self, text):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.3)
        paragraph.paragraph_format.keep_together = True
        for i, line in enumerate(text.strip("\n").split("\n")):
            run = paragraph.add_run(line)
            run.font.name, run.font.size = "Courier New", Pt(9)
            if i < text.strip("\n").count("\n"):
                run.add_break()
        shade = OxmlElement("w:shd")
        shade.set(qn("w:val"), "clear")
        shade.set(qn("w:fill"), "F2F2F5")
        properties = paragraph._p.get_or_add_pPr()
        spacing = properties.find(qn("w:spacing"))
        index = properties.find(qn("w:ind"))
        (spacing if spacing is not None else index).addprevious(shade)

    def table(self, header, rows, widths):
        table = self.doc.add_table(rows=0, cols=len(header))
        table.style = "Table Grid"
        table.autofit = False
        for r, values in enumerate([header] + rows):
            row = table.add_row()
            no_split = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(no_split)
            if r == 0:
                row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for cell, value, width in zip(row.cells, values, widths):
                cell.width = Cm(width)
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.keep_with_next = r < len(rows)
                self.write(paragraph, f"**{value}**" if r == 0 else str(value), 9.5)
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def picture(self, path, caption, width=None, height=None, missing=""):
        if not path.exists():
            self.p(f"[[{missing}]]")
            return
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.space_after = Pt(2)
        picture = paragraph.add_run().add_picture(str(path), width=Cm(width))
        if height and picture.height > Cm(height):
            picture.width = int(picture.width * Cm(height) / picture.height)
            picture.height = Cm(height)
        picture._inline.docPr.set("descr", caption)
        self.write(self.doc.add_paragraph(), caption, 9.5)


def build(args):
    results, config = read_json(EVIDENCE / "results.json"), read_json(HERE / "model" / "config.json")
    gap = "[[from tests]]"
    r = Report()

    r.doc.add_paragraph("Milestone 3: The application and its testing", style="Title")
    r.p("**Project:** Crowd Counting for Venue Safety\n"
        f"**Student:** {args.name or '[[your name]]'} ({args.id})    **Module:** CMP020L016 Deep Learning Applications\n"
        f"**Repository:** {args.github or '[[GitHub link]]'}")
    validation = (config or {}).get("validation")
    retrained = bool(validation) and abs(validation["mae"] - M2_MAE) > 0.5
    mae = f"{M2_MAE:.1f}"
    base = f"{validation['baseline_mae']:.1f}" if validation else "312.5"
    r.p("The Milestone 2 model is a CSRNet density-map network fine-tuned on ShanghaiTech Part A. On the 45 "
        f"validation images its mean absolute error is {mae} people, against {base} for always predicting the "
        f"mean count. This document shows {'a retrained copy of ' if retrained else ''}that model running in a Flask "
        "application, outside the notebook.")
    if retrained:
        r.p(f"**Weights used here.** The application uses weights from a new run of the same Experiment 2 settings on "
            f"the same 255/45 split, made outside Colab. Its best epoch reached a mean absolute error of "
            f"{validation['mae']:.1f} people, worse than the {M2_MAE:.1f} of the Milestone 2 run. It used a different "
            "random seed and a different release of the ImageNet VGG-16 starting weights. Every result below belongs to the new weights. The test set is "
            "still unused.")

    # 1 ---------------------------------------------------------------
    r.h("1. The export")
    r.p("Three things leave the notebook, in one zip written by its last four cells.")
    r.table(["File", "Contents", "Why the application needs it"], [
        ["`final_crowd_counting_model.pth`", "Trained CSRNet weights (state dict, about 56 MB)",
         "The model itself. It includes the VGG-16 layers, so nothing is downloaded later."],
        ["`config.json`", "Input size, normalisation values, training count range, error range, validation "
         "scores and a checksum of the weights",
         "Keeps preprocessing identical to training. The checksum stops weights and settings from different "
         "runs being mixed."],
        ["`notebook_outputs.json` and three photos", "The notebook's own outputs for three validation photos",
         "The reference for the parity check in section 4."]], [4.9, 5.7, 6.0])
    r.p("There is no label file because this is regression: the output is a density map, and its sum is the "
        "number of people. The code that writes the files, shortened from the notebook:", keep=True)
    r.code('''
torch.save(export_model.state_dict(), EXPORT / "model" / WEIGHTS)

relative_error = np.sort(np.abs(val_true - val_pred) / np.maximum(val_pred, 1))
rank = int(np.ceil(0.80 * (len(relative_error) + 1)))
config = {
    "image_size": list(IMAGE_SIZE),
    "mean": list(NORMALIZE.mean), "std": list(NORMALIZE.std),
    "train_count_range": [int(train_counts.min()), int(train_counts.max())],
    "relative_error_80": float(relative_error[rank - 1]),
    "weights_sha256": hashlib.sha256(weights_bytes).hexdigest(), ...
}
(EXPORT / "model" / "config.json").write_text(json.dumps(config, indent=2))
''')

    # 2 ---------------------------------------------------------------
    r.h("2. The design")
    r.picture(HERE / "docs" / "design.png", "Figure 1. One prediction, from browser to model and back.", 16.4)
    r.p("**Browser.** Plain HTML and CSS. It sends the photo and shows the result; no model code runs there.")
    r.p("**Flask routes** (`app.py`)**.** `GET /` shows the form and `POST /predict` returns the result page. "
        "`POST /api/predict` runs the same steps but returns unrounded JSON, which the tests use. The routes "
        "also turn every bad upload into a message.")
    r.p("**Inference module** (`inference.py`)**.** The only file that knows about PyTorch. It checks the photo, "
        "resizes it to 512 × 512, normalises it, runs the model, sums the density map and draws the heatmap.")
    r.p("**Model** (`model/`)**.** The exported files. They are loaded once when the server starts, not on every "
        "request. Photos stay in memory and are never saved, because they show real people.")

    # 3 ---------------------------------------------------------------
    r.h("3. The interface")
    r.picture(EVIDENCE / "input.png", "Figure 2. The input page.", 11.5, 7.5,
              "add evidence/input.png: the form with a photo chosen")
    r.picture(EVIDENCE / "result.png", "Figure 3. The result page for a validation photo with 378 people: "
              "estimate, likely range, heatmap and purpose statement.", 13.5, 11, "add evidence/result.png: the result page for one of your unseen photos")
    error = f"{config['relative_error_80'] * 100:.0f}%" if config else gap
    r.p("**How confidence is shown.** A classifier can report a probability, but a counting model cannot. The "
        "page gives a likely range instead. For about 80% of the validation photos, the true count was within "
        f"{error} of the estimate, so the range is the estimate plus or minus {error}. The same 45 photos were "
        "used to choose the best epoch, so this range is probably a little too narrow. Estimates outside the "
        "range of crowd sizes used in training also carry a warning.")
    r.p("**What the page says about its purpose.** It calls itself a student prototype that supports a trained "
        "person's judgement, says it can be wrong by hundreds of people, and says it must not be used alone to "
        "decide whether a venue is safe.")

    # 4 ---------------------------------------------------------------
    r.h("4. The testing evidence")
    r.p("All results come from `collect_evidence.py`, which sends files through the Flask application rather "
        "than calling the model directly.")
    r.h("Parity check", 2)
    if results:
        rows = [[x["file"], x["true_count"], f"{x['notebook']:.3f}", f"{x['app']:.3f}",
                 f"{x['notebook_peak']:.4f}", f"{x['app_peak']:.4f}", "Yes" if x["match"] else "**No**"]
                for x in results["parity"]]
        worst = max(abs(x["notebook"] - x["app"]) for x in results["parity"])
        matched = sum(x["match"] for x in results["parity"])
        verdict = (f"{matched} of {len(rows)} photos match. The largest difference in count is {worst:.4f} people.")
        if matched < len(rows):
            verdict += " [[explain or fix the mismatch before submitting]]"
    else:
        rows, verdict = [[gap] * 7 for _ in range(3)], gap
    r.p("The three reference photos are the sparsest, the middle and the densest in the validation set. The count "
        "must agree to within 0.01 people, and the highest density value to within 0.001.", keep=True)
    r.table(["Photo", "True count", "Notebook count", "App count", "Notebook peak", "App peak", "Match"],
            rows, [3.1, 1.9, 2.7, 2.5, 2.5, 2.2, 1.7])
    r.p(verdict)

    r.h("Unseen photos", 2)
    r.p("These photos are not from ShanghaiTech. The actual numbers were counted by eye.", keep=True)
    blanks = [[gap] * 4 for _ in range(3)]
    rows = [[x["description"] or x["file"], x["people"] if x["people"] is not None else "[[count by hand]]",
             f"{x['count']:.0f}" + (" (warning shown)" if x["warning"] else ""),
             f"{x['low']:.0f} to {x['high']:.0f}"] for x in results["unseen"]] if results else []
    r.table(["Photo", "Actual", "Estimate", "Likely range"], rows + blanks[len(rows):], [7.6, 2.4, 3.6, 3.0])
    known = [x for x in results["unseen"] if x["people"] is not None] if results else []
    if known:
        inside = sum(x["low"] <= x["people"] <= x["high"] for x in known)
        r.p(f"The actual number fell inside the likely range for {inside} of {len(known)} photos.")
    comment = EVIDENCE / "unseen_comment.txt"
    r.p(comment.read_text(encoding="utf-8").strip() if comment.exists() else
        "[[Write two or three sentences of your own: where was it most wrong, and why?]]")

    r.h("Invalid input", 2)
    if results:
        rows = [[x["case"], x["status"], x["message"]] for x in results["invalid"]]
    else:
        rows = [[x, gap, gap] for x in ("Text file", "Text file renamed to .jpg", "Photo cut off part-way",
                                        "Empty file", "File over 10 MB", "No file chosen")]
    r.table(["Input", "HTTP status", "Message shown"], rows, [4.8, 2.4, 9.4])
    after = ("A valid photo sent straight afterwards was still processed." if results["works_after_invalid"]
             else "[[the app failed on a valid photo afterwards: fix this]]") if results else gap
    r.p("The application reads the file's content, not its name, so renaming a text file does not get past the "
        "check. " + after)
    r.picture(EVIDENCE / "error.png", "Figure 4. A text file renamed to .jpg gives a message, not a crash.",
              11.5, 7.5, "add evidence/error.png")

    r.h("Time for one prediction", 2)
    if results and "timing" in results:
        t, m = results["timing"], results["machine"]
        r.p(f"On my laptop's CPU ({args.laptop or m['cpu']}, {m['system']}, PyTorch {m['torch']}), the model takes "
            f"**{t['model_median']:.2f} s** and the whole request {t['total_median']:.2f} s. These are medians of "
            f"{t['runs']} runs after one warm-up run; the slowest request took {t['total_max']:.2f} s. Loading the "
            f"model at start-up takes {t['load']:.1f} s, once.")
    else:
        r.p("[[Double-click run_tests.bat on your laptop to measure this and fill it in]]")

    # 5 ---------------------------------------------------------------
    r.h("5. How to run it")
    r.p("Python 3.10 or later is needed. On Windows, double-click `run_app.bat`, or type in Command Prompt:", keep=True)
    r.code(f'''
git clone {args.github or "<your repository URL>"}
cd {args.github.rstrip("/").split("/")[-1].removesuffix(".git") if args.github else "crowd-counting-app"}
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
''')
    r.p("On macOS or Linux, activate with `source .venv/bin/activate`. Then open http://127.0.0.1:5000. To repeat "
        "the tests, run `pip install -r requirements-dev.txt`, `python -m pytest` and `python collect_evidence.py`. "
        "The last one also needs the three ShanghaiTech photos, which the notebook exports and which are not "
        "republished in the repository.")
    out = Path(args.out)
    number = 2
    while out.exists():  # never overwrite a copy that may have been edited
        out = Path(args.out).with_stem(f"{Path(args.out).stem}_{number}")
        number += 1
    r.doc.save(out)
    print(f"Saved {out}. Fill in anything still yellow, then save it as a PDF.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="")
    parser.add_argument("--id", default="STUDENT-ID")
    parser.add_argument("--github", default="")
    parser.add_argument("--laptop", default="", help="for example: Dell XPS 13, Core i7-1165G7")
    parser.add_argument("--out", default="Milestone3_STUDENT-ID.docx")
    build(parser.parse_args())
