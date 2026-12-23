"""Lossless raster plots of measured arrays; display scaling never enters inference."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


YELLOW = (255, 231, 125)
RED = (222, 72, 89)
CYAN = (47, 186, 206)
PALETTE = np.array([[39, 53, 113], [36, 139, 177], [46, 178, 133], [187, 204, 78], [255, 227, 91]], dtype=float)


def font(size=18):
    for candidate in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def grey(array):
    x = np.asarray(array, dtype=float)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip((x - lo) / (hi - lo if hi > lo else 1), 0, 1)
    return np.repeat((x[:, :, None] * 255).astype(np.uint8), 3, axis=2)


def heat(array, low=0, high=1):
    x = np.clip((np.asarray(array) - low) / (high - low), 0, 1)
    return np.stack([np.interp(x, np.linspace(0, 1, len(PALETTE)), PALETTE[:, i]) for i in range(3)], axis=-1).astype(np.uint8)


def overlay(base, mask, color=YELLOW):
    alpha = .7 * np.clip(np.asarray(mask, dtype=float), 0, 1)[:, :, None]
    return ((1 - alpha) * base + alpha * np.asarray(color)).astype(np.uint8)


def add_panel(canvas, box, title, data, subtitle="", scale=None):
    x, y, width, height = box
    draw = ImageDraw.Draw(canvas)
    title_font = font(17)
    for size in range(17, 11, -1):
        title_font = font(size)
        if draw.textlength(title, font=title_font) <= width - 8:
            break
    draw.text((x + 4, y + 3), title, font=title_font, fill="#17252c")
    im = Image.fromarray(data).resize((width - 12, width - 12), Image.Resampling.NEAREST)
    canvas.paste(im, (x + 6, y + 32))
    bottom = y + 36 + width
    if scale is not None:
        bar = heat(np.linspace(scale[0], scale[1], width - 14)[None, :], *scale)
        canvas.paste(Image.fromarray(bar).resize((width - 14, 10)), (x + 7, bottom))
        draw.text((x + 7, bottom + 14), f"{scale[0]:g}", font=font(14), fill="black")
        label = f"{scale[1]:g}"
        draw.text((x + width - 24, bottom + 14), label, font=font(14), fill="black")
        bottom += 37
    if subtitle:
        draw.text((x + 7, bottom + 5), subtitle, font=font(14), fill="#424d55")


def case_figures(output, image, label, targets, masks, title):
    output = Path(output)
    output.mkdir()
    index = int(np.argmax(np.sum(label, axis=(0, 1)))) if label.any() else label.shape[2] // 2
    section = lambda a: np.rot90(np.asarray(a)[:, :, index])
    base = grey(section(image))
    names = list(targets["outputs"])
    friendly = {"confident": "Confident", "eroded": "Eroded", "dilated": "Dilated",
                "uncertainty_suppressed": "Uncertainty-suppressed", "boundary_shifted": "Boundary-shifted", "counterfactual": "Counterfactual"}
    width, height, margin = 264, 358, 22
    canvas = Image.new("RGB", (7 * width + 2 * margin, 2 * height + 110), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 15), title, font=font(22), fill="#17252c")
    draw.text((margin, 46), f"Same centre patch; display slice {index}. Top: prompts. Bottom: SAM responses.", font=font(16), fill="#505960")
    add_panel(canvas, (margin, 80, width, height), "MRI", base)
    add_panel(canvas, (margin, 80 + height, width, height), "Expert reference", overlay(base, section(label)))
    for i, name in enumerate(names, 1):
        score = __import__("measurements").binary_scores(masks["SAM_" + name], label)["dice"]
        add_panel(canvas, (margin + i * width, 80, width, height), friendly[name],
                  overlay(base, section(targets["prompts"][name])), "Soft mask prompt strength")
        add_panel(canvas, (margin + i * width, 80 + height, width, height), "SAM: " + friendly[name],
                  overlay(base, section(masks["SAM_" + name])),
                  f"Tumour overlap: {100 * score:.2f}%" if name == "counterfactual" else f"3D patch Dice: {100 * score:.2f}%")
    draw.text((margin, canvas.height - 20), "Counterfactual response is a background challenge, not a foreground pseudo-label.", font=font(14), fill="#505960")
    canvas.save(output / "prompt_responses.png")

    width, height = 300, 410
    canvas = Image.new("RGB", (5 * width + 2 * margin, 2 * height + 120), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 15), title, font=font(22), fill="#17252c")
    draw.text((margin, 46), "Yellow: mask   Cyan: false positive   Red: false negative. All scores are patch-level.", font=font(16), fill="#505960")
    maps = targets["maps"]
    error = overlay(base, section(masks["rectified"] & ~label.astype(bool)), CYAN)
    error = overlay(error, section(~masks["rectified"] & label.astype(bool)), RED)
    vote = maps["vote_prob"]
    panels = [("MRI", base, "", None), ("Expert reference", overlay(base, section(label)), "", None),
              ("Specialist prediction", overlay(base, section(masks["student"])), "", None),
              ("Rectified pseudo-label", overlay(base, section(masks["rectified"])), "", None),
              ("Pseudo-label error", error, "Errors against expert reference", None),
              ("Vote probability", heat(section(vote)), "0: background votes; 1: foreground", (0, 1)),
              ("Prompt agreement", heat(section(np.maximum(vote, 1 - vote)), .5, 1), "Agreement does not imply accuracy", (.5, 1)),
              ("Prompt stability", heat(section(maps["stability"])), "0: split vote; 1: unanimous", (0, 1)),
              ("Final reliability weight", heat(section(maps["reliability_weight"])), "Actual implemented weight map", (0, 1)),
              ("Counterfactual failure", overlay(base, section(masks["counterfactual_failure"]), RED), "Flagged region, not confirmed error", None)]
    for i, (name, pixels, subtitle, scale) in enumerate(panels):
        add_panel(canvas, (margin + (i % 5) * width, 80 + (i // 5) * height, width, height), name, pixels, subtitle, scale)
    canvas.save(output / "stability_and_pseudo_label.png")
    return index


def summary_figures(output, summary):
    output = Path(output)
    targets = {name: value for name, value in summary["targets"].items() if name != "SAM_counterfactual"}
    canvas = Image.new("RGB", (1300, 175 + 58 * len(targets)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 20), "Validation centre-patch target quality", font=font(25), fill="black")
    draw.text((30, 58), "Mean Dice on foreground-present patches. Whiskers: between-patient SD; not repeated training runs.", font=font(17), fill="#505960")
    start, span = 340, 790
    for tick in (0, 25, 50, 75, 100):
        x = start + tick / 100 * span
        draw.line((x, 120, x, canvas.height - 35), fill="#e5e7e9")
        draw.text((x - 12, 98), str(tick), font=font(15), fill="black")
    for i, (name, group) in enumerate(targets.items()):
        y = 135 + 58 * i
        row = group["foreground_present"]["dice"]
        draw.text((30, y + 4), name.replace("SAM_", "SAM: ").replace("_", " "), font=font(17), fill="black")
        if row["mean"] is None:
            draw.text((start, y + 4), "N/A: no foreground-present patches", font=font(17), fill="black")
            continue
        end = start + span * row["mean"]
        draw.rectangle((start, y, end, y + 30), fill="#237f78" if name == "rectified" else "#83b3c5")
        sd = row["patient_sd"]
        if sd is not None:
            lo, hi = start + span * max(0, row["mean"] - sd), start + span * min(1, row["mean"] + sd)
            draw.line((lo, y + 15, hi, y + 15), fill="#152f3a", width=2)
            draw.line((lo, y + 9, lo, y + 21), fill="#152f3a", width=2)
            draw.line((hi, y + 9, hi, y + 21), fill="#152f3a", width=2)
        draw.text((1155, y + 2), f"{100 * row['mean']:.2f}%", font=font(17), fill="black")
    canvas.save(output / "target_quality_summary.png")

    names = list(dict.fromkeys([r["left"] for r in summary["prompt_pairs"]] + [r["right"] for r in summary["prompt_pairs"]]))
    aliases = {"confident": "Confident", "eroded": "Eroded", "dilated": "Dilated", "uncertainty_suppressed": "Uncertainty", "boundary_shifted": "Boundary"}
    canvas = Image.new("RGB", (1000, 900), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 22), "Normal-prompt response agreement", font=font(26), fill="black")
    draw.text((25, 65), "Mean pairwise Dice excluding pairs with two empty masks. See CSV for counts.", font=font(18), fill="#505960")
    lookup = {(r["left"], r["right"]): r["dice_nonempty_union"]["mean"] for r in summary["prompt_pairs"]}
    for i, left in enumerate(names):
        draw.text((35, 194 + 115 * i), aliases[left], font=font(18), fill="black")
        draw.text((225 + 140 * i, 150), aliases[left], font=font(16), fill="black")
        for j, right in enumerate(names):
            value = 1.0 if i == j else lookup.get((left, right), lookup.get((right, left)))
            color = tuple(heat(np.array([[value]]))[0, 0]) if value is not None else (225, 225, 225)
            box = (220 + 140 * j, 190 + 115 * i, 353 + 140 * j, 297 + 115 * i)
            draw.rectangle(box, fill=color)
            draw.text((box[0] + 35, box[1] + 39), f"{value:.3f}" if value is not None else "N/A", font=font(21), fill="white" if value is not None and value < .45 else "black")
    draw.text((25, 810), "High agreement can occur for incorrect masks. Read alongside target accuracy and foreground extent.", font=font(17), fill="#505960")
    canvas.save(output / "prompt_pairwise_summary.png")
