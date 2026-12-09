#!/usr/bin/env python
"""Render the demo figure (one correct field diagnosis, one confident failure) and, optionally,
put it on the demo slide of the presentation.

    .venv/bin/python scripts/make_demo_figure.py --update-slide reports/presentation.pptx

Inputs (both git-ignored, so they have to be copied in):
  * the demo checkpoint, the binary field model (or pass --checkpoint):
        results/runs/ablation_no_seg_binary_plantdoc_10pct_seed42/best.pt
  * the PlantDoc test photos listed in demo/demo_picks.csv, either in demo/examples/
    (the live Gradio app also shows these as clickable examples) or at their dataset path
        data/processed/plantdoc/images/<image_id>

The figure uses the demo app's own Diagnoser, so it shows exactly what the live app returns:
the top classes (up to 3) and the Grad-CAM overlay for the top class. Each prediction is
checked against the saved test predictions of the checkpoint's run; a mismatch usually means
a different best.pt.
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import re
import shutil
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The demo model: binary healthy/diseased, own B0 + heavy augmentation + 10% PlantDoc fine-tuning.
RUN_DIR = ROOT / "results/runs/ablation_no_seg_binary_plantdoc_10pct_seed42"
RUN_SUMMARY = "own B0 + A + F, PlantDoc F1 .897"

# Deck colours (reports/presentation.pptx).
INK, GREEN, ORANGE, GREY, MUTED = "#1B3A2B", "#3F7D3A", "#D4821F", "#C9D3CD", "#5B6660"

# Slide geometry in inches (16:9 deck, 13.33 x 7.5).
DEMO_TITLE = "Demo: diagnose an uploaded leaf photo"
CARD_NAMES = ("Rounded Rectangle 5", "Rounded Rectangle 6", "Rounded Rectangle 7")
CARD_X, CARD_W, CARD_H, CARD_YS = 0.60, 3.70, 1.45, (1.75, 3.40, 5.05)
FIG_BOX = (4.60, 1.75, 8.10, 4.65)  # x, y, w, h
CAPTIONS = {"binary": "Healthy or diseased only: it flags disease but does not name it.",
            "multiclass": "Closed set: only the 15 lab classes; other crops are not rejected."}
EMU = 914400


def load_diagnoser_class():
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "demo" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Diagnoser, module.pretty


def read_saved_predictions(path: Path) -> dict[str, dict]:
    with path.open(newline="") as f:
        return {row["image_id"]: row for row in csv.DictReader(f)}


def find_image(image_id: str, examples_dir: Path) -> Path | None:
    for candidate in (ROOT / "data/processed/plantdoc/images" / image_id, examples_dir / Path(image_id).name):
        if candidate.is_file():
            return candidate
    return None


def choose_picks(picks_csv: Path, examples_dir: Path) -> list[tuple[str, str, Path]]:
    with picks_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    chosen, missing = [], []
    for role in ("correct", "failure"):
        candidates = [r["image_id"] for r in rows if r["role"] == role]
        found = next(((i, p) for i in candidates if (p := find_image(i, examples_dir))), None)
        if found:
            chosen.append((role, *found))
        else:
            missing.extend(candidates)
    if missing:
        sys.exit("Missing photos. Copy at least one per role (correct, failure) into "
                 f"{examples_dir.relative_to(ROOT) if examples_dir.is_relative_to(ROOT) else examples_dir}/ "
                 "(file name only) or to data/processed/plantdoc/images/<path>:\n  "
                 + "\n  ".join(missing))
    return chosen


def diagnose(diag, pretty, img_path: Path) -> dict:
    import numpy as np
    import torch
    from PIL import Image

    from lab2field.data.dataset import FILL_COLORS
    from lab2field.explain import denormalize
    from lab2field.segmentation import apply_mask, color_threshold_mask

    img = Image.open(img_path).convert("RGB")
    scores, heat = diag(img)  # exactly what the live app shows
    model_img = img  # the same input the app feeds the model (masked only if the run used segmentation)
    if diag.seg:
        model_img = apply_mask(img, color_threshold_mask(img), FILL_COLORS[diag.seg.get("fill", "mean")])
    x = diag.tf(model_img)
    crop = denormalize(x, diag.mean, diag.std)
    with torch.no_grad():  # top-1 raw class name and confidence, for the saved-prediction check
        probs = diag.model(x.unsqueeze(0).to(diag.device)).softmax(1)[0].cpu().numpy()
    top = int(np.argmax(probs))
    return {"scores": scores, "heat": heat, "crop": crop, "pred": diag.classes[top], "conf": float(probs[top])}


def check_against_saved(image_id: str, res: dict, saved: dict[str, dict]) -> tuple[str | None, bool]:
    row = saved.get(image_id)
    if row is None:
        print(f"  {image_id}: no saved prediction to compare with")
        return None, True
    same = row["pred"] == res["pred"] and abs(float(row["confidence"]) - res["conf"]) <= 0.05
    status = "matches saved run" if same else (
        f"WARN: saved run predicted {row['pred']} ({float(row['confidence']):.3f}); is this the right best.pt?")
    print(f"  {image_id}\n    true {row['label']} | predicted {res['pred']} ({res['conf']:.3f}) | {status}")
    return row["label"], same


def display_name(name: str) -> str:
    """'Tomato Tomato YellowLeaf Curl Virus' -> 'Tomato Yellow Leaf Curl Virus' (figure text only)."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).split()
    text = " ".join(w for i, w in enumerate(words) if i == 0 or w != words[i - 1])
    return text[:1].upper() + text[1:]


def percent(p: float) -> str:
    """Softmax scores near 0 or 1 would round to a misleading 0.0% / 100.0%."""
    return "<0.1%" if p < 0.001 else ">99.9%" if p > 0.999 else f"{p:.1%}"


def render_figure(rows: list[dict], out: Path, pretty) -> None:
    """One row per example: model input | Grad-CAM | top-3 scores. Laid out in inches so it
    drops onto the slide at 1:1 and the text stays readable in the video."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W, H = FIG_BOX[2], FIG_BOX[3]
    margin, header_h, caption_h, row_gap, col_gap = 0.06, 0.34, 0.26, 0.16, 0.12
    side = (H - 2 * margin - len(rows) * (header_h + caption_h) - (len(rows) - 1) * row_gap) / len(rows)
    bars_x = margin + 2 * side + 2 * col_gap + 0.12
    bars_w = W - margin - bars_x
    fig = plt.figure(figsize=(W, H), dpi=200, facecolor="white")

    def axes(x, top, w, h):  # inches from the top-left corner -> figure fractions
        return fig.add_axes((x / W, 1 - (top + h) / H, w / W, h / H))

    for r, row in enumerate(rows):
        res, true_label = row["res"], row["true"]
        correct = true_label is None or res["pred"] == true_label
        colour = GREEN if correct else ORANGE
        pred_name = display_name(pretty(res["pred"]))
        true_name = display_name(pretty(true_label)) if true_label else None
        source = f" ({row['source']})" if row.get("source") else ""
        if true_label is None:
            header = f"Prediction: {pred_name}{source}"
        elif correct:
            header = f"\u2713 Correct: {true_name}{source}"
        else:
            header = f"\u2717 Wrong: true {true_name}, predicted {pred_name}{source}"
        top = margin + r * (header_h + side + caption_h + row_gap)
        fig.text(margin / W, 1 - top / H, header, fontsize=12.5, fontweight="bold", color=colour, va="top")

        img_top = top + header_h
        for i, (image, label) in enumerate(((res["crop"], "Field photo (model input)"),
                                            (res["heat"], "Grad-CAM for the top class"))):
            ax = axes(margin + i * (side + col_gap), img_top, side, side)
            ax.imshow(image)
            ax.axis("off")
            fig.text((margin + i * (side + col_gap) + side / 2) / W, 1 - (img_top + side + 0.05) / H, label,
                     fontsize=9, color=MUTED, ha="center", va="top")

        ax = axes(bars_x, img_top, bars_w, side)
        ax.axis("off")
        ax.set_xlim(0, 1.25)
        n = len(res["scores"])
        ax.set_ylim(-0.6, n - 0.1)
        true_pretty = pretty(true_label) if true_label else None
        for i, (name, value) in enumerate(res["scores"].items()):  # already sorted, highest first
            y = n - 1 - i
            ax.barh(y, 1.0, height=0.3, color="#EEF2EF")
            ax.barh(y, value, height=0.3, color=colour if i == 0 else GREY)
            label = display_name(name) + ("  (true class)" if name == true_pretty else "")
            ax.text(0, y + 0.22, label, fontsize=10.5, color=INK, va="bottom",
                    fontweight="bold" if i == 0 else "normal")
            ax.text(1.03, y, percent(value), fontsize=10.5, color=INK, va="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- slide update (stdlib only)

def _png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("figure must be a PNG")
    return struct.unpack(">II", data[16:24])


def _set_xfrm(shape: str, x: float, y: float, w: float, h: float) -> str:
    """Rewrite the first a:off / a:ext numbers only, keeping each tag's own closing form."""
    x, y, w, h = (round(v * EMU) for v in (x, y, w, h))
    shape = re.sub(r'(<a:off x=")\d+(" y=")\d+(")', rf"\g<1>{x}\g<2>{y}\g<3>", shape, count=1)
    return re.sub(r'(<a:ext cx=")\d+(" cy=")\d+(")', rf"\g<1>{w}\g<2>{h}\g<3>", shape, count=1)


def _shape(xml: str, tag: str, name: str) -> str | None:
    for el in re.findall(rf"<{tag}>.*?</{tag}>", xml, flags=re.S):
        if re.search(rf'<p:cNvPr [^>]*name="{re.escape(name)}"', el):
            return el
    return None


def update_slide(pptx: Path, png: Path, alt_text: str, caption_text: str) -> None:
    """Lay out the demo slide around the figure. Safe to run again: it replaces the figure."""
    with zipfile.ZipFile(pptx) as z:
        parts = {i.filename: z.read(i.filename) for i in z.infolist()}
        order = [i.filename for i in z.infolist()]
    slide_name = next((n for n in order if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)
                       and f"<a:t>{DEMO_TITLE}</a:t>" in parts[n].decode("utf-8")), None)
    if slide_name is None:
        sys.exit(f"No slide titled '{DEMO_TITLE}' in {pptx}")
    rels_name = slide_name.replace("slides/", "slides/_rels/") + ".rels"
    xml, rels = parts[slide_name].decode("utf-8"), parts[rels_name].decode("utf-8")
    png_bytes = png.read_bytes()

    # 1. Step cards become a left column, with text sized for the narrower cards.
    for name, y in zip(CARD_NAMES, CARD_YS, strict=True):
        card = _shape(xml, "p:sp", name)
        if card is None:
            sys.exit(f"Demo slide has no shape named '{name}'")
        new = _set_xfrm(card, CARD_X, y, CARD_W, CARD_H).replace('<a:defRPr sz="1600"', '<a:defRPr sz="1500"')
        new = new.replace("<a:rPr></a:rPr>", '<a:rPr lang="en-US" sz="1500" b="0"><a:solidFill><a:srgbClr '
                          'val="172C29"></a:srgbClr></a:solidFill><a:latin typeface="Aptos"></a:latin></a:rPr>')
        xml = xml.replace(card, new, 1)

    # 2. The figure, aspect-fitted into its box.
    bx, by, bw, bh = FIG_BOX
    pw, ph = _png_size(png_bytes)
    scale = min(bw / pw, bh / ph)
    fw, fh = pw * scale, ph * scale
    fx, fy = bx + (bw - fw) / 2, by
    media = "ppt/media/demo_figure.png"
    pic = _shape(xml, "p:pic", "Demo figure")
    if pic is None:
        rid = "rIdDemoFigure"
        if f'Id="{rid}"' not in rels:
            rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.'
                                f'org/officeDocument/2006/relationships/image" Target="../media/demo_figure.png"/>'
                                "</Relationships>")
        next_id = max(int(i) for i in re.findall(r'<p:cNvPr id="(\d+)"', xml)) + 1
        pic = (f'<p:pic><p:nvPicPr><p:cNvPr id="{next_id}" name="Demo figure" descr=""/><p:cNvPicPr>'
               '<a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill>'
               f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm>'
               '<a:off x="0" y="0"/><a:ext cx="0" cy="0"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/>'
               "</a:prstGeom></p:spPr></p:pic>")
        xml = xml.replace("</p:spTree>", pic + "</p:spTree>", 1)
    new_pic = _set_xfrm(pic, fx, fy, fw, fh)
    new_pic = re.sub(r'(name="Demo figure" descr=)"[^"]*"', lambda m: f'{m.group(1)}"{html.escape(alt_text)}"', new_pic)
    xml = xml.replace(pic, new_pic, 1)

    # 3. "In the recording" heading goes; its bullet box becomes one caption line under the figure.
    heading = _shape(xml, "p:sp", "TextBox 8")
    if heading and "In the recording" in heading:
        xml = xml.replace(heading, "", 1)
    caption_y = fy + fh + 0.08
    caption = _shape(xml, "p:sp", "Demo caption") or _shape(xml, "p:sp", "TextBox 9")
    if caption is None:
        sys.exit("Demo slide has no caption box ('TextBox 9' or 'Demo caption')")
    shape_id = re.search(r'<p:cNvPr id="(\d+)"', caption).group(1)
    new_caption = (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Demo caption"></p:cNvPr><p:cNvSpPr txBox="1"></p:cNvSpPr>'
        '<p:nvPr></p:nvPr></p:nvSpPr><p:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"></a:off>'
        '<a:ext cx="0" cy="0"></a:ext></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        '<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0"></a:bodyPr><a:lstStyle></a:lstStyle>'
        '<a:p><a:pPr algn="l"></a:pPr><a:r><a:rPr lang="en-US" sz="1400" b="0" i="1"><a:solidFill><a:srgbClr '
        'val="5B6660"></a:srgbClr></a:solidFill><a:latin typeface="Calibri"></a:latin></a:rPr>'
        f"<a:t>{html.escape(caption_text, quote=False)}</a:t></a:r></a:p></p:txBody></p:sp>")
    xml = xml.replace(caption, _set_xfrm(new_caption, fx, caption_y, fw, 0.30), 1)

    parts[slide_name], parts[rels_name], parts[media] = xml.encode("utf-8"), rels.encode("utf-8"), png_bytes
    if media not in order:
        order.append(media)
    types = parts["[Content_Types].xml"].decode("utf-8")
    if not re.search(r'<Default\s+Extension="png"', types):
        types = re.sub(r"(<Types\b[^>]*>)", r'\1<Default Extension="png" ContentType="image/png"/>', types, count=1)
        parts["[Content_Types].xml"] = types.encode("utf-8")

    with tempfile.NamedTemporaryFile(dir=pptx.parent, suffix=".pptx", delete=False) as tmp:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name in order:
                z.writestr(name, parts[name])
    shutil.move(tmp.name, pptx)
    print(f"Updated {slide_name} in {pptx}")


def run_name_of(cfg: dict) -> str:
    from lab2field.engine import run_name

    return run_name(cfg)


def describe_run(cfg: dict) -> None:
    """Say which run the checkpoint came from, and flag it if the slide's subtitle names another run."""
    import json

    name = run_name_of(cfg)
    seg = (cfg.get("segmentation") or {}).get("enabled", False)
    f1 = None
    metrics = ROOT / "results/runs" / name / "metrics.json"
    if metrics.is_file():
        f1 = (json.loads(metrics.read_text()).get("eval", {}).get("plantdoc/test", {}) or {}).get("macro_f1")
    print(f"Checkpoint run: {name} (segmentation {'on' if seg else 'off'}"
          + (f", PlantDoc macro-F1 {f1:.3f})" if f1 is not None else ")"))
    if name != RUN_DIR.name:
        print(f"NOTE: the demo slide's subtitle describes {RUN_DIR.name} ({RUN_SUMMARY}); "
              "edit it if this checkpoint is the one shown.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=RUN_DIR / "best.pt")
    ap.add_argument("--predictions", type=Path,
                    help="saved test predictions used to check the checkpoint "
                         "(default: those of the run named in the checkpoint's config)")
    ap.add_argument("--picks", type=Path, default=ROOT / "demo/demo_picks.csv")
    ap.add_argument("--examples-dir", type=Path, default=ROOT / "demo/examples")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/figures/demo_examples.png")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--update-slide", type=Path, metavar="PPTX", help="put the figure on the demo slide of this deck")
    args = ap.parse_args()

    if not args.checkpoint.is_file():
        sys.exit(f"Checkpoint not found: {args.checkpoint}\nPass --checkpoint <path to best.pt> or copy it there.")
    picks = choose_picks(args.picks, args.examples_dir)
    Diagnoser, pretty = load_diagnoser_class()
    diag = Diagnoser(str(args.checkpoint), args.device)
    describe_run(diag.cfg)
    predictions = args.predictions or ROOT / "results/runs" / run_name_of(diag.cfg) / "predictions/plantdoc_test.csv"
    saved = read_saved_predictions(predictions) if predictions.is_file() else {}
    if not saved:
        print(f"WARN: no saved predictions at {predictions}; predictions will not be checked.")

    print("Predictions:")
    rows, all_match = [], True
    for role, image_id, path in picks:
        res = diagnose(diag, pretty, path)
        true_label, same = check_against_saved(image_id, res, saved)
        all_match &= same
        outcome = "correct" if true_label is None or res["pred"] == true_label else "failure"
        if outcome != role:
            print(f"    WARN: picked as a {role} example but this checkpoint's answer is a {outcome}")
        binary = len(diag.classes) == 2
        source = Path(image_id).parent.name.replace("_", " ") if binary else None
        rows.append({"res": res, "true": true_label, "source": source})

    render_figure(rows, args.out, pretty)
    print(f"Wrote {args.out}")
    if not all_match:
        print("WARN: predictions differ from the saved run; check that best.pt is the selected run's checkpoint.")

    if args.update_slide:
        def describe(row):
            res, true = row["res"], row["true"]
            pred = display_name(pretty(res["pred"]))
            where = f" on a {row['source'].lower()} photo" if row["source"] else ""
            if true is None or res["pred"] == true:
                return f"a correct prediction of {pred}{where} ({percent(res['conf'])})"
            return f"a failure{where}: true {display_name(pretty(true))}, predicted {pred} ({percent(res['conf'])})"
        alt = ("Demo output on two PlantDoc field photos: " + "; ".join(describe(r) for r in rows)
               + ". Each row shows the photo, the Grad-CAM heatmap for the top class and the class scores.")
        update_slide(args.update_slide, args.out, alt, CAPTIONS["binary" if len(diag.classes) == 2 else "multiclass"])


if __name__ == "__main__":
    main()
