# Axial Blade Plotting Script, AI Assisted Script

# Author: Rugved Dikay
# Date: 12/14/2026

# Description: Generate a nice plot of the turbine's flow through path.

"""Axial view of the sized stator and rotor from a meanline design CSV (metric units, mm).

Run:  python axial_view.py [design.csv] [--gap 0.25] [--save out.png]
No CSV given -> a file dialog opens in "single stage design points" (or you are asked for the path).
Blades are drawn from D HUB / D TIP at stations 1-2-3, each as long as its AX CHORD; dashed red line = meanline radius.
The CSV stores lengths in inches; they are converted to mm here.
A thin grey rectangle on top of the rotor tip shows the tip clearance (read from the TIP CLR row of the CSV)
and is dimensioned with a call-out.
"""
import argparse, csv, os
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog

# ---- Plot settings -----------------------------------------------------------------------------------------------
FILL, EDGE = "#cfe3f7", "#0b3a82"       # light blue fill, darker blue outline (blade passages)
CLR_FILL, CLR_EDGE = "#b5b5b5", "#6e6e6e"   # grey fill / outline for the tip-clearance sliver
MM = 25.4                               # CSV inches -> mm

# Ask for the CSV with a file dialog (as in the original script). NOTE: this runs as soon as the file is loaded, and
# the path chosen here is what gets plotted at the bottom of the file (the command-line arguments are parsed but not used).
path = filedialog.askopenfilename(title="Choose a design CSV", filetypes=[("CSV", "*.csv")])


# ---- CSV reading -------------------------------------------------------------------------------------------------
def read_rows(path):
    """{row label: [values]} for every numeric row of the CSV (stations, blade rows, stage)."""
    rows = {}
    for r in csv.reader(open(path, newline="")):
        if len(r) > 2 and r[0].strip():                 # need a label, a units column and at least one value
            try:
                # r[0] = label, r[1] = units, r[2:] = the numbers; blank cells (e.g. no stator value) become NaN
                rows[r[0].strip()] = [float(v) if v.strip() else np.nan for v in r[2:]]
            except ValueError:
                pass                                    # header lines such as "STATION RESULTS,UNITS,1,2,3" are skipped
    return rows


# ---- Plotting ----------------------------------------------------------------------------------------------------
def plot_axial_view(path, gap_frac=0.25, save=None, show=True):
    """Draw the stator and rotor in the axial-radial plane.

    gap_frac : axial gap between stator exit and rotor inlet, as a fraction of the stator axial chord
    save     : file name to write the figure to (None = do not save)
    show     : open the plot window
    """
    d = read_rows(path)

    # Geometry from the CSV. The station rows hold 3 values (stations 1, 2, 3); the blade-row rows hold 2 (stator, rotor).
    rh, rt = np.array(d["D HUB"][:3]) / 2 * MM, np.array(d["D TIP"][:3]) / 2 * MM   # radii at stations 1, 2, 3 [mm]
    rm_s = d["D MEAN"][0] / 2 * MM                                                    # meanline radius for stator [mm]
    rm_r = d["D MEAN"][2] / 2 * MM                                                    # meanline radius for rotor [mm]
    axs, axr = d["AX CHORD"][0] * MM, d["AX CHORD"][1] * MM                         # stator, rotor axial length [mm]
    h, H = rt - rh, rt.max() - rh.min()      # blade height at each station; H = overall radial extent (sets text offsets)

    # Rotor tip clearance [mm], straight from the CSV: the TIP CLR row holds (stator, rotor) and only the rotor has a value
    tc = d["TIP CLR"][1] * MM

    # Axial positions [mm]: the stator starts at 0, the rotor starts after a gap proportional to the stator chord
    x0, x1 = 0.0, axs                                                               # stator LE, TE
    x2, x3 = x1 + gap_frac * axs, x1 + gap_frac * axs + axr                         # rotor LE, TE
    span = x3 - x0                                                                  # total axial length drawn

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Blade passages as filled quadrilaterals. ra/rb index the station radii at each end of the blade row,
    # so the hub and tip lines slope with the flow path (hub/tip radius change between stations).
    for xa, xb, ra, rb in ((x0, x1, 0, 1), (x2, x3, 1, 2)):                         # stator: stn 1->2, rotor: stn 2->3
        ax.add_patch(plt.Polygon([(xa, rh[ra]), (xa, rt[ra]), (xb, rt[rb]), (xb, rh[rb])], facecolor=FILL,
                                 edgecolor=EDGE, lw=2.2, joinstyle="round", zorder=3))

    # Rotor tip clearance: a thin grey band sitting directly on top of the rotor tip line, the full rotor axial chord
    # long and tc tall. (If the tip line slopes, the band keeps a constant vertical thickness; for a flat tip it is
    # an exact rectangle.) It represents the gap between the blade tip and the casing.
    ax.add_patch(plt.Polygon([(x2, rt[1]), (x2, rt[1] + tc), (x3, rt[2] + tc), (x3, rt[2])],
                             facecolor=CLR_FILL, edgecolor=CLR_EDGE, lw=0.8, zorder=4))
    # Call-out: text above the rotor with a leader arrow pointing down at the middle of the grey band
    xm, ym = (x2 + x3) / 2, (rt[1] + rt[2]) / 2 + tc                                # top-middle of the sliver
    ax.annotate(f"rotor tip clearance = {tc:.2f} mm", xy=(xm, ym), xytext=(xm, ym + .085 * H),
                ha="center", va="bottom", fontsize=9, weight="semibold", color="0.25", zorder=6,
                arrowprops=dict(arrowstyle="-|>", lw=1, color="0.25", shrinkA=2, shrinkB=0))

    # Dashed meanline radius through each blade row (only as long as that row's axial chord)
    ax.plot([x0, x1], [rm_s] * 2, "--", color="red", lw=1.6, zorder=4,
            label=f"Stator meanline radius = {rm_s:.1f} mm")
    ax.plot([x2, x3], [(rh[1] + rt[1]) / 2, (rh[2] + rt[2]) / 2], "--", color="green", lw=1.6, zorder=4,
            label=f"Rotor meanline radius = {rm_r:.1f} mm")

    # Blade height dimension lines (double-headed arrows) at stations 1, 2, 3.
    # dx is the horizontal offset from the station as a fraction of the total span: h1 sits left of the stator,
    # h2 in the middle of the stator-rotor gap, h3 right of the rotor.
    for x, i, name, dx in ((x0, 0, "h1", -.05), (x1, 1, "h2", .5 * (x2 - x1) / span), (x3, 2, "h3", .05)):                          # blade height dimension lines
        xx = x + dx * span
        ax.annotate("", (xx, rt[i]), (xx, rh[i]), arrowprops=dict(arrowstyle="<->", lw=1, color="0.2"), zorder=5)
        ax.text(xx, rt[i] + .015 * H, f"{name} = {h[i]:.1f} mm", ha="right" if i == 0 else "center", va="bottom", fontsize=9, weight="semibold", zorder=5)

    # Axial chord dimension lines, drawn below the hub with the value written underneath
    y = rh.min() - .08 * H
    for xa, xb, name, v in ((x0, x1, "stator", axs), (x2, x3, "rotor", axr)):       # axial chord dimension lines
        ax.annotate("", (xb, y), (xa, y), arrowprops=dict(arrowstyle="<->", lw=1, color="0.2"))
        ax.text((xa + xb) / 2, y - .02 * H, f"{name} axial chord = {v:.1f} mm", ha="center", va="top", fontsize=9, weight="semibold")

    # Axes: equal scaling so the blades keep their true proportions; margins leave room for labels
    # (extra headroom on top for the tip-clearance call-out)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x0 - .24 * span, x3 + 0.24 * span)
    ax.set_ylim(rh.min() - .30 * H, rt.max() + .22 * H)
    ax.set_xlabel("Axial distance, x [mm]", weight="semibold")
    ax.set_ylabel("Radius, z [mm]", weight="bold")
    ax.set_title("Meridional view turbine flowpath", weight="semibold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=9,
              prop={"weight": "bold", "size": 9})   # legend below the plot
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
    if show:
        plt.show()
    return fig, ax


# ---- Command line ------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--gap", type=float, default=0.25, help="stator-rotor gap / stator axial chord")
    ap.add_argument("--save")
    a = ap.parse_args()
    plot_axial_view(path)       # uses the file chosen in the dialog above (a.csv, a.gap and a.save are not passed in)