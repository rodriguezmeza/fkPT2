#!/usr/bin/env python3
"""Digitize Figs. 3 and 6 of the supplied Symmetron v3 PDF.

Requires pypdf, Pillow and NumPy. These are raster-figure estimates, not
author-supplied numerical tables. Calibration and pixel errors are saved.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader


def color_mask(rgb, color):
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    if color == "blue":
        return (b > 85) & (r < 145) & (g < 145) & (b > 1.45*r) & (b > 1.45*g)
    if color == "orange":
        return (r > 160) & (g > 85) & (g < 230) & (b < 130) & (g > b+45) & (r > 1.1*g)
    return (r < 90) & (g < 90) & (b < 90)


def groups(rows):
    return np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1) if len(rows) else []


def trace(mask, xs, ylo, yhi, which="first"):
    points = []
    for x in xs:
        runs = groups(np.flatnonzero(mask[ylo:yhi, x]) + ylo)
        if runs:
            run = runs[0 if which == "first" else -1]
            points.append((x, float(np.median(run))))
    return np.asarray(points)


def save(path, rows, fields):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("references/Gerardo_symmetron_2506.09304v3.pdf"))
    parser.add_argument("--output", type=Path, default=Path("Output_Symmetron_paper_z05/published"))
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    pdf = PdfReader(args.pdf)
    images = {}
    for page in (11, 20):
        for number, image in enumerate(pdf.pages[page-1].images):
            key = (page, number)
            images[key] = image.image.convert("RGB")
            images[key].save(output / f"page{page}_image{number}.png")

    # Native image tick centres, measured before resampling the PDF.
    growth_x = np.array([77, 160, 242, 325, 407])
    growth_logk = np.array([-4, -3, -2, -1, 0])
    x_to_logk = np.polyfit(growth_x, growth_logk, 1)
    y_to_f = np.polyfit([15, 65, 114, 164, 214, 264, 313, 363],
                        [.90, .88, .86, .84, .82, .80, .78, .76], 1)
    rgb = np.asarray(images[11, 1])
    growth_rows = []
    for model, color in (("Symmetron", "blue"), ("F6", "orange")):
        mask = color_mask(rgb, color)
        # k <= 0.3: the legend lies well above these data curves.
        for x, y in trace(mask, range(250, 365), 270, 399):
            growth_rows.append(dict(model=model, k=10**np.polyval(x_to_logk, x),
                                    f=np.polyval(y_to_f, y), f_pixel_error=abs(y_to_f[0])*1.5))
    black = color_mask(rgb, "black")
    baseline = trace(black, range(90, 240), 382, 397)
    f0_pixel = float(np.median(baseline[:, 1]))
    f0_paper = float(np.polyval(y_to_f, f0_pixel))
    for k in np.geomspace(.02, .25, 40):
        growth_rows.append(dict(model="LCDM", k=k, f=f0_paper,
                                f_pixel_error=abs(y_to_f[0])*1.5))
    save(output / "figure3_growth_z05.csv", growth_rows, ["model", "k", "f", "f_pixel_error"])

    # Fig. 6 upper panels use k P_l(k), not P_l(k). Both x axes are linear.
    xticks = [305.5, 484.5, 663.5, 841.5, 1020.5]
    xk = np.polyfit(xticks, [.05, .10, .15, .20, .25], 1)
    calibrations = {
        "halos1": dict(image=0, yticks=[635.5, 553.5, 470.5, 388.5, 306.5, 224.5, 142.5, 60.5],
                        values=[0, 200, 400, 600, 800, 1000, 1200, 1400], ratio_image=2,
                        ratio_y=[635.5, 538.5, 442.5, 346.5, 250.5, 153.5, 57.5],
                        ratio_values=[-.10, -.05, 0, .05, .10, .15, .20]),
        "halos2": dict(image=1, yticks=[635.5, 551.5, 468.5, 385.5, 302.5, 218.5, 135.5, 52.5],
                        values=[0, 250, 500, 750, 1000, 1250, 1500, 1750], ratio_image=3,
                        ratio_y=[646.5, 569.5, 492.5, 415.5, 338.5, 261.5, 184.5, 107.5, 30.5],
                        ratio_values=[-.10, -.05, 0, .05, .10, .15, .20, .25, .30]),
    }
    absolute, ratios = [], []
    for halo, calibration in calibrations.items():
        rgb = np.asarray(images[20, calibration["image"]])
        yvalue = np.polyfit(calibration["yticks"], calibration["values"], 1)
        guide_mask = color_mask(rgb, "black")
        guide_mask[:175, 600:] = False
        guide_mask[530:568, 655:930] = False
        guide = trace(guide_mask, range(220, 1090), 30, 633)
        # Obtain each coloured solid monopole and dashed quadrupole. The
        # branches are widely separated for the retained k >= 0.025 range.
        for model, color in (("Symmetron", "blue"), ("F6", "orange"), ("LCDM", "black")):
            mask = color_mask(rgb, color)
            mask[:175, 600:] = False  # Legends, not data at these x positions.
            if model == "LCDM":
                mask[530:568, 655:930] = False  # Lower-right z/halo annotation.
            for x in range(220, 1090):
                runs = groups(np.flatnonzero(mask[30:633, x]) + 30)
                if not runs:
                    continue
                guide_y = float(np.interp(x, guide[:, 0], guide[:, 1]))
                solid = [run for run in runs if abs(float(np.median(run))-guide_y) < 60]
                k = float(np.polyval(xk, x))
                if not .025 <= k <= .265:
                    continue
                if solid:
                    first = float(np.median(solid[0]))
                    absolute.append(dict(halo=halo, model=model, ell=0, k=k,
                                          kP=float(np.polyval(yvalue, first)),
                                          kP_pixel_error=abs(yvalue[0])*1.5))
                # Separate branches against the black solid curve, even when
                # one coloured solid stroke is hidden by another model.
                dashed = [run for run in runs if float(np.median(run)) > guide_y+80]
                if dashed:
                    last = float(np.median(dashed[-1]))
                    absolute.append(dict(halo=halo, model=model, ell=2, k=k,
                                          kP=float(np.polyval(yvalue, last)),
                                          kP_pixel_error=abs(yvalue[0])*1.5))

        rgb = np.asarray(images[20, calibration["ratio_image"]])
        # Ratio-panel x tick centres differ by the 6 px left margin.
        xr = np.polyfit([299.5, 477.5, 656.5, 835.5, 1014.5], [.05, .1, .15, .2, .25], 1)
        yr = np.polyfit(calibration["ratio_y"], calibration["ratio_values"], 1)
        for model, color in (("Symmetron", "blue"), ("F6", "orange")):
            mask = color_mask(rgb, color)
            mask[:115, :650] = False  # Figure legend, above the data curves.
            for x in range(215, 1080):
                k = float(np.polyval(xr, x))
                if not .025 <= k <= .265:
                    continue
                runs = groups(np.flatnonzero(mask[35:645, x]) + 35)
                if not runs:
                    continue
                # Solid monopole has negative ratio, dashed quadrupole positive.
                for run in runs:
                    y = float(np.median(run)); value = float(np.polyval(yr, y))
                    ell = 0 if value < -.005 else 2
                    ratios.append(dict(halo=halo, model=model, ell=ell, k=k,
                                       relative_difference=value,
                                       pixel_error=abs(yr[0])*1.5))
    # An additional cross-check from the relative-difference panels. The
    # primary comparison uses the directly digitized black dashed curve.
    # Retain these estimates separately, without assuming the two panels
    # contain numerically identical curves.
    derived = []
    for halo in calibrations:
        for model in ("Symmetron", "F6"):
            a = sorted([row for row in absolute if row["halo"] == halo and row["model"] == model and row["ell"] == 2], key=lambda row: row["k"])
            r = sorted([row for row in ratios if row["halo"] == halo and row["model"] == model and row["ell"] == 2], key=lambda row: row["k"])
            rk = [row["k"] for row in r]; rv = [row["relative_difference"] for row in r]
            for row in a:
                if rk[0] <= row["k"] <= rk[-1]:
                    ratio = float(np.interp(row["k"], rk, rv))
                    derived.append(dict(halo=halo, from_model=model, k=row["k"],
                                        kP_LCDM=row["kP"]/(1+ratio)))
    save(output / "figure6_absolute.csv", absolute, ["halo", "model", "ell", "k", "kP", "kP_pixel_error"])
    save(output / "figure6_ratios.csv", ratios, ["halo", "model", "ell", "k", "relative_difference", "pixel_error"])
    save(output / "figure6_LCDM_quadrupole_derived.csv", derived, ["halo", "from_model", "k", "kP_LCDM"])
    record = dict(pdf=str(args.pdf.resolve()), pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                  method="Colour segmentation of native embedded JPEG figures; median stroke centre per pixel column",
                  uncertainty="1.5 pixels in y; 1 pixel in x; interpolation across dashed-line gaps adds uncertainty",
                  growth_x_log10_fit=x_to_logk.tolist(), growth_y_fit=y_to_f.tolist(),
                  growth_baseline_pixel=f0_pixel, growth_baseline_f=f0_paper,
                  multipoles_x_fit=xk.tolist(), panels=calibrations,
                  provenance="Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3, Figs. 3 and 6. CC BY 4.0.")
    (output / "digitization.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps({"growth_baseline_f": f0_paper, "growth_points":len(growth_rows),
                       "multipole_points":len(absolute), "ratio_points":len(ratios)}, indent=2))


if __name__ == "__main__":
    main()
