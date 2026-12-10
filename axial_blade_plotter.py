"""Axial view of the sized stator and rotor from a meanline design CSV (metric units, mm).

Run:  python axial_view.py [design.csv] [--gap 0.25] [--save out.png]
No CSV given -> a file dialog opens in "single stage design points" (or you are asked for the path).
Blades are drawn from D HUB / D TIP at stations 1-2-3, each as long as its AX CHORD; dashed red line = meanline radius.
The CSV stores lengths in inches; they are converted to mm here.
"""
import argparse, csv, os
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog

FILL, EDGE = "#cfe3f7", "#0b3a82"       # light blue fill, darker blue outline
MM = 25.4                               # CSV inches -> mm

path = filedialog.askopenfilename(title="Choose a design CSV", filetypes=[("CSV", "*.csv")])

def read_rows(path):
    """{row label: [values]} for every numeric row of the CSV (stations, blade rows, stage)."""
    rows = {}
    for r in csv.reader(open(path, newline="")):
        if len(r) > 2 and r[0].strip():
            try:
                rows[r[0].strip()] = [float(v) if v.strip() else np.nan for v in r[2:]]
            except ValueError:
                pass
    return rows


def plot_axial_view(path, gap_frac=0.25, save=None, show=True):
    d = read_rows(path)
    rh, rt = np.array(d["D HUB"][:3]) / 2 * MM, np.array(d["D TIP"][:3]) / 2 * MM   # radii at stations 1, 2, 3 [mm]
    rm_s = d["D MEAN"][0] / 2 * MM                                                    # meanline radius for stator [mm]
    rm_r = d["D MEAN"][2] / 2 * MM                                                    # meanline radius for rotor [mm]
    axs, axr = d["AX CHORD"][0] * MM, d["AX CHORD"][1] * MM                         # stator, rotor axial length [mm]
    h, H = rt - rh, rt.max() - rh.min()
    x0, x1 = 0.0, axs                                                               # stator LE, TE
    x2, x3 = x1 + gap_frac * axs, x1 + gap_frac * axs + axr                         # rotor LE, TE
    span = x3 - x0

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for xa, xb, ra, rb in ((x0, x1, 0, 1), (x2, x3, 1, 2)):                         # stator: stn 1->2, rotor: stn 2->3
        ax.add_patch(plt.Polygon([(xa, rh[ra]), (xa, rt[ra]), (xb, rt[rb]), (xb, rh[rb])], facecolor=FILL,
                                 edgecolor=EDGE, lw=2.2, joinstyle="round", zorder=3))
    ax.plot([x0, x1], [rm_s] * 2, "--", color="red", lw=1.6, zorder=4,
            label=f"Stator meanline radius = {rm_s:.1f} mm")
    ax.plot([x2, x3], [rm_r] * 2, "--", color="green", lw=1.6, zorder=4,
            label=f"Rotor meanline radius = {rm_r:.1f} mm")

    for x, i, name, dx in ((x0, 0, "h1", -.05), (x1, 1, "h2", .5 * (x2 - x1) / span), (x3, 2, "h3", .05)):                          # blade height dimension lines
        xx = x + dx * span
        ax.annotate("", (xx, rt[i]), (xx, rh[i]), arrowprops=dict(arrowstyle="<->", lw=1, color="0.2"), zorder=5)
        ax.text(xx, rt[i] + .015 * H, f"{name} = {h[i]:.1f} mm", ha="right" if i == 0 else "center", va="bottom", fontsize=9, zorder=5)
    y = rh.min() - .08 * H
    for xa, xb, name, v in ((x0, x1, "stator", axs), (x2, x3, "rotor", axr)):       # axial chord dimension lines
        ax.annotate("", (xb, y), (xa, y), arrowprops=dict(arrowstyle="<->", lw=1, color="0.2"))
        ax.text((xa + xb) / 2, y - .02 * H, f"{name} axial chord = {v:.1f} mm", ha="center", va="top", fontsize=9)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x0 - .24 * span, x3 + 0.24 * span)
    ax.set_ylim(rh.min() - .30 * H, rt.max() + .12 * H)
    ax.set(xlabel="Axial distance (mm)", ylabel="Radius (mm)",
           title="Axial view of stator and rotor blades")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
    if show:
        plt.show()
    return fig, ax


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--gap", type=float, default=0.25, help="stator-rotor gap / stator axial chord")
    ap.add_argument("--save")
    a = ap.parse_args()
    plot_axial_view(path)