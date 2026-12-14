# Velocity Triangle Plotting Script

# Author: Rugved Dikay
# Date: 12/14/2026

# AI Assisted plotting script for velocity triangles. THIS SCRIPT IS NOT USED AT ALL FOR THERMODYNAMIC OR VEL TRIANGLE CALCULATIONS
# ALL NUMBERS AND MATH ARE FROM THE ANALYSIS GENERATED CSV. 

#!/usr/bin/env python3
"""Velocity triangles for a single-stage turbine, all on ONE figure, from the meanline report CSV.

CSV format expected (the file written by the meanline script):
  STATION RESULTS: station columns 1, 2, 3
  STAGE RESULTS:   VALUE column(s); U has two values: blade speed at station 2 and at station 3

Conventions:
  C = absolute velocity, U = blade speed, W = relative velocity = C - U
  alpha and beta are measured from the axial (flow) direction.
  Plot: x = tangential velocity, y = axial velocity, grid on, origin = common vertex where C and W meet; each
  triangle is drawn upward from it (only y >= 0). The rotor exit has negative swirl, so its triangle lies at x < 0.
  Each triangle uses the blade speed of ITS OWN station: U2 at the rotor inlet and U3 at the rotor exit, where
  U3 = N*2*pi*r_mean3/60 differs from U2 because the mean radius changes through the rotor.
  The axial velocity is NOT assumed constant: Cx1 (stator inlet), Cx2 (stator exit) and Cx3 (rotor exit) are
  read separately from the CSV.

Outputs (prefix defaults to the CSV name):
  <prefix>.png / .pdf / .svg    ONE diagram with every triangle (C1, C2 and the rotor inlet and exit triangles)
                                sharing a common vertex
  <prefix>_metrics.csv          stage coefficients and Mach numbers

Usage:
  python velocity_triangles.py design.csv [--out-prefix name]

How the script is organised (top to bottom):
  1. CONFIGURATION   colours, figure size, output formats, tolerances
  2. CSV READING     read_report() splits the CSV into sections; val() pulls one number out safely
  3. DATA EXTRACTION build the stator / rotor triangle dictionaries and the metrics table from those numbers
  4. COMBINED DIAGRAM draw every triangle on one set of axes (add_angle, vec_label, plot_combined, plot_all)
  5. MAIN            command-line entry point that ties it all together
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch


# =============================================================================
# CONFIGURATION
# =============================================================================

# Colours (hex codes). Each vector type keeps the same colour everywhere so the plot reads consistently.
C_COLOR = "#20252b"      # absolute velocity C
U_COLOR = "#2872cf"      # blade speed U
W_COLOR = "#22965b"      # relative velocity W
C2_COLOR = "#b34b4b"     # stator exit velocity C2 (defined for reference; the current plot draws C2 in C_COLOR)
GRID_COLOR = "#d9e0e8"   # light grey for the grid lines and box outlines
MUTED_COLOR = "#596579"  # grey for axes, the axial inlet velocity C1 and axis labels
TEXT_COLOR = "#202b3a"   # dark colour for the title and the vertex marker
FONT_FAMILY = "DejaVu Sans"   # ships with matplotlib, so the plot looks the same on every machine
BASE_FONT_SIZE = 9

FIGSIZE = (12.0, 7.0)            # width, height [in] of the combined figure
ARROW_WIDTH = 2.8                # line width of the velocity arrows
ARROW_HEAD_SIZE = 15             # size of the arrow heads
ANGLE_RADIUS_FRACTION = 0.07     # angle-arc radius as a fraction of the plot span (so arcs scale with the figure)

PNG_DPI = 350                    # resolution of the saved PNG
SAVE_PDF = True                  # also write a vector PDF
SAVE_SVG = True                  # also write a vector SVG

# Indices into the parsed CSV rows. Each stored row is [units, station 1 value, station 2 value, station 3 value]
# (index 0 is the units column), so the three stations sit at data indices 1, 2 and 3.
STATION_1, STATION_2, STATION_3 = 1, 2, 3

Y_AXIS_MAX = 600.0               # upper limit of the vertical (axial velocity) axis [m/s]

W_CHECK_TOL = 0.005              # warn if W computed from C and U differs from the CSV's W row by more than 0.5%


# -----------------------------------------------------------------------------
# CSV READING
# -----------------------------------------------------------------------------
def read_report(path):
    """Read the named sections of the report into nested dictionaries.

    Returns {"STATION RESULTS": {"CX": [...], "CTHETA": [...], ...}, "BLADE ROW RESULTS": {...}, "STAGE RESULTS": {...}}
    where each row is stored as a list of strings with the units column first.
    """
    sections, current = {}, None            # `current` = the section header we are inside right now
    with open(path, newline="", encoding="utf-8-sig") as f:    # utf-8-sig strips the BOM Excel sometimes adds
        for row in csv.reader(f):
            if not row or not any(c.strip() for c in row):     # skip blank separator lines between sections
                continue
            key = row[0].strip()
            if key.endswith("RESULTS"):                        # e.g. "STATION RESULTS": start a new section
                current = key
                sections[current] = {}
            elif current:                                      # any other line belongs to the current section
                sections[current][key] = [c.strip() for c in row[1:]]   # index 0 = units
    # The triangles need these two sections; fail early with a clear message if either is missing
    for needed in ("STATION RESULTS", "STAGE RESULTS"):
        if needed not in sections:
            raise ValueError(f"CSV is missing section: {needed}")
    return sections


def val(section, key, index, required=True):
    """Numeric value of a report row at a zero-based data index (None if optional and missing).

    `section` is one of the dictionaries from read_report, `key` a row label such as "CX" and `index` the position
    in that row (0 = units column, so station 1 is index 1). Missing, blank or non-numeric entries raise a clear
    error when `required` is True, or quietly return None when it is False.
    """
    try:
        raw = section[key][index]
        if not raw:                         # blank cell (e.g. a value the meanline script left empty)
            raise ValueError
        return float(raw)
    except (KeyError, IndexError, ValueError):
        if required:
            raise ValueError(f"Missing/invalid {key}, data column {index + 1}")
        return None


# -----------------------------------------------------------------------------
# DATA EXTRACTION
# -----------------------------------------------------------------------------
def blade_speeds(stage):
    """(U2, U3): blade speed at the rotor inlet and exit. Falls back to U2 if the exit value is not in the CSV.

    The U row of the stage section holds two values: the blade speed at the meanline (station 2, index 1) and the
    blade speed at the rotor exit mean radius (station 3, index 2).
    """
    u2 = val(stage, "U", 1)
    u3 = val(stage, "U", 2, required=False)
    return u2, (u3 if u3 is not None else u2)


def make_stator_data(sections):
    """Stator inlet / exit absolute velocities (U = 0, so W = C).

    Returns a list of two dictionaries (station 1, station 2) holding the axial velocity cx, tangential velocity ct,
    total velocity C and the absolute flow angle alpha measured from the axial direction.
    """
    station = sections["STATION RESULTS"]
    out = []
    for label, idx in (("Station 1: stator inlet", STATION_1), ("Station 2: stator exit", STATION_2)):
        cx, ct = val(station, "CX", idx), val(station, "CTHETA", idx)
        # C from the two components; alpha = atan2(tangential, axial), i.e. angle from the axial direction
        out.append(dict(label=label, cx=cx, ct=ct, C=math.hypot(cx, ct), alpha=math.degrees(math.atan2(ct, cx))))
    return out


def make_rotor_data(sections):
    """Rotor inlet (station 2, U2) and exit (station 3, U3) triangles, W = C - U with each station's own U.

    The relative velocity has the same axial component as C and a tangential component reduced by the blade speed:
        Wx = Cx        Wtheta = Ctheta - U
    """
    station, stage = sections["STATION RESULTS"], sections["STAGE RESULTS"]
    u2, u3 = blade_speeds(stage)
    out = []
    for label, idx, u in (("Station 2: rotor inlet", STATION_2, u2), ("Station 3: rotor exit", STATION_3, u3)):
        cx, ct = val(station, "CX", idx), val(station, "CTHETA", idx)
        wx, wt = cx, ct - u                 # relative velocity components
        tri = dict(label=label, cx=cx, ct=ct, wx=wx, wt=wt, U=u,
                   C=math.hypot(cx, ct), W=math.hypot(wx, wt),
                   alpha=math.degrees(math.atan2(ct, cx)), beta=math.degrees(math.atan2(wt, wx)))
        # Consistency check against the report: catches a wrong blade speed or a wrong tangential velocity
        w_csv = val(station, "W", idx, required=False)      # the W the meanline code itself reported
        if w_csv and abs(tri["W"] - w_csv) / w_csv > W_CHECK_TOL:
            print(f"WARNING: {label}: W from C and U = {tri['W']:.1f} m/s but the CSV reports {w_csv:.1f} m/s "
                  f"({100 * (tri['W'] / w_csv - 1):+.1f}%). Check U / CTHETA in the report.")
        out.append(tri)
    return out


def get_stage_metrics(sections):
    """Rows for the metrics CSV: loading, flow coefficients, axial velocity ratios, reaction and Mach numbers.

    Each row is (parameter name, absolute Mach, relative Mach, value); the unused columns are left blank.
    """
    station, stage = sections["STATION RESULTS"], sections["STAGE RESULTS"]
    u2, u3 = blade_speeds(stage)
    cx1, cx2, cx3 = (val(station, "CX", i) for i in (STATION_1, STATION_2, STATION_3))   # axial velocities
    psi, reaction = val(stage, "PSI", 1), val(stage, "REACTION", 1)                       # stage loading, reaction
    mach = [val(station, "MACH", i) for i in (1, 2, 3)]        # absolute Mach at stations 1, 2, 3
    mrel = [val(station, "MREL", i) for i in (1, 2, 3)]        # relative Mach at stations 1, 2, 3
    return [
        ("Loading coefficient, psi", "", "", f"{psi:.4f}"),
        ("Stator exit flow coefficient, Cx2/U2", "", "", f"{cx2 / u2:.4f}"),
        ("Rotor exit flow coefficient, Cx3/U3", "", "", f"{cx3 / u3:.4f}"),
        ("Axial velocity ratio, Cx2/Cx1 (stator)", "", "", f"{cx2 / cx1:.4f}"),
        ("Axial velocity ratio, Cx3/Cx2 (rotor)", "", "", f"{cx3 / cx2:.4f}"),
        ("Blade speed ratio, U3/U2", "", "", f"{u3 / u2:.4f}"),
        ("Degree of reaction, R", "", "", f"{reaction:.4f}"),
        ("Inlet (station 1)", f"{mach[0]:.4f}", f"{mrel[0]:.4f}", ""),
        ("Stator (1 -> 2)", f"{mach[0]:.4f} -> {mach[1]:.4f}", f"{mach[0]:.4f} -> {mach[1]:.4f}", ""),
        ("Rotor (2 -> 3)", f"{mach[1]:.4f} -> {mach[2]:.4f}", f"{mrel[1]:.4f} -> {mrel[2]:.4f}", ""),
    ]


# -----------------------------------------------------------------------------
# COMBINED DIAGRAM
# -----------------------------------------------------------------------------
# Coordinates: x = tangential velocity [m/s], y = axial velocity [m/s], origin = the common vertex.
# Every triangle ENDS at the origin, where its C and W vectors meet, and is drawn upward from it:
#     tail of C and U  = (C_theta, Cx)            (x is the absolute swirl, y the axial velocity)
#     tip of U         = (C_theta - U, Cx)        (x is the relative swirl W_theta)
#     C: tail -> origin,  U: tail -> tip of U (blade speed, drawn toward -x),  W: tip of U -> origin.
# Gas flows downward onto the vertex. Only y >= 0 is used. The stator exit / rotor inlet triangle has positive
# swirl and sits in the first quadrant; the rotor exit has NEGATIVE swirl (C_theta < 0), so its triangle
# necessarily sits on the negative-x side of the vertical axis (second quadrant).

def add_angle(ax, origin, angle_deg, radius, label, color):
    """Arc from the downward axial direction at `origin` to the vector heading to the vertex (angle measured
    from the axial direction; positive angles open toward -x).

    `origin` here is the point where the angle is drawn (the tail of C, or the tip of U), not the plot origin.
    Matplotlib measures arc angles counter-clockwise from the +x axis, so straight down (the axial flow direction,
    which every vector heads toward) is -90 degrees.
    """
    ref = -90.0                             # downward axial direction in matplotlib's angle convention
    # For a positive angle the vector to the vertex points down and toward -x, i.e. at (ref - angle); the arc runs from
    # there back up to the axial reference. For a negative angle (rotor exit swirl) it points down and toward +x,
    # so the arc runs from the reference to (ref + |angle|).
    ax.add_patch(Arc(origin, 2 * radius, 2 * radius,
                     theta1=ref - max(0, angle_deg) if angle_deg >= 0 else ref,
                     theta2=ref if angle_deg >= 0 else ref + abs(angle_deg),
                     color=color, lw=1.35, zorder=7))
    # Put the text label just outside the arc, halfway through its sweep, on a white background so it stays legible
    mid = math.radians(ref - angle_deg / 2)
    ax.text(origin[0] + 1.5 * radius * math.cos(mid), origin[1] + 1.5 * radius * math.sin(mid),
            f"{label}={angle_deg:.1f}°", color=color, fontsize=8.5, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.9), zorder=8)


def vec_label(ax, start, end, text, color, offset, frac=0.5, size=9):
    """Text next to a vector: at fraction `frac` along it, pushed sideways by `offset` (fraction of its length).

    (dx, dy) is the vector; (-dy, dx) is that vector turned 90 degrees counter-clockwise, so a positive `offset`
    moves the label to the left of the direction of travel and a negative one to the right. Because the push is a
    fraction of the vector's own length, the label keeps the same relative spot however long the vector is.
    """
    dx, dy = end[0] - start[0], end[1] - start[1]
    ax.text(start[0] + frac * dx - offset * dy, start[1] + frac * dy + offset * dx, text, color=color,
            fontsize=size, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.9), zorder=9)


def plot_combined(ax, stator_data, rotor_data):
    """C1, and the station 2 (solid) and station 3 (dashed) triangles, all ending at the origin."""
    c1, c2 = stator_data                    # stator inlet (C1) and exit (C2) dictionaries
    tri2, tri3 = rotor_data                 # rotor inlet (station 2) and exit (station 3) triangles
    origin = (0.0, 0.0)                     # the common vertex where C and W meet
    dashed = (0, (5, 3))                    # dash pattern used for every station 3 line

    def arrow(start, end, color, style="-", lw=ARROW_WIDTH):
        """Draw one arrow from `start` to `end` (shrinkA/B = 0 so it touches its end points exactly)."""
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ARROW_HEAD_SIZE,
                                     linewidth=lw, color=color, linestyle=style, shrinkA=0, shrinkB=0,
                                     capstyle="butt", joinstyle="round", zorder=5, clip_on=False))

    def pts(tri):
        """The two free corners of a triangle (the third corner is the origin)."""
        tail = (tri["ct"], tri["cx"])                             # tail of C and of U: (Ctheta, Cx)
        return tail, (tri["ct"] - tri["U"], tri["cx"])           # tail of C and U, tip of U: (Ctheta - U, Cx)

    tail2, utip2 = pts(tri2)
    tail3, utip3 = pts(tri3)
    tail1 = (0.0, c1["cx"])                                       # C1 is purely axial

    # axes limits: only y >= 0, tight x range, equal scaling
    xs = [tail2[0], utip2[0], tail3[0], utip3[0], 0.0]           # every x position that must fit on the plot
    ys = [tail1[1], tail2[1], tail3[1]]                           # every y position (the axial velocities)
    span = max(max(xs) - min(xs), max(ys))                        # larger of the x and y extents, sets all padding
    pad = 0.08 * span
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(0.0, Y_AXIS_MAX)                                  # vertical axis capped at Y_AXIS_MAX (600 m/s)
    ax.set_aspect("equal", adjustable="box")                      # 1 m/s looks the same on both axes (true angles)
    ax.grid(True, color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)                                        # grid sits behind the arrows
    ax.axvline(0, color=MUTED_COLOR, lw=1.0, zorder=1)            # axial axis through the vertex
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)                        # open box: keep only the left and bottom axes
    ax.spines["bottom"].set_color(MUTED_COLOR)
    ax.spines["left"].set_color(MUTED_COLOR)
    ax.set_xlabel("Tangential velocity  Cθ  [m/s]   (blade speed U points toward −x)", color=MUTED_COLOR)
    ax.set_ylabel("Axial velocity  Cx  [m/s]", color=MUTED_COLOR)

    # Stator inlet velocity (purely axial)
    arrow(tail1, origin, MUTED_COLOR, lw=2.0)
    vec_label(ax, tail1, origin, f"C₁ = {c1['C']:.0f}", MUTED_COLOR, offset=0.30, frac=0.55, size=8.5)

    # Station 2 (stator exit / rotor inlet): solid. U runs along the top, then W and C close the triangle at the vertex
    arrow(tail2, utip2, U_COLOR)
    arrow(utip2, origin, W_COLOR)
    arrow(tail2, origin, C_COLOR)
    # Station 3 (rotor exit): dashed
    arrow(tail3, utip3, U_COLOR, dashed)
    arrow(utip3, origin, W_COLOR, dashed)
    arrow(tail3, origin, C_COLOR, dashed)
    ax.plot(*origin, "o", color=TEXT_COLOR, ms=6, zorder=9)       # dot at the common vertex

    # Vector labels. Magnitudes are in m/s; each (offset, frac) pair places the label along the vector and to one side
    # of it so the labels do not sit on top of each other or on the arrows (values tuned by eye).
    vec_label(ax, tail2, origin, f"C₂ = {tri2['C']:.0f}", C_COLOR, offset=0.07, frac=0.35)
    vec_label(ax, tail3, origin, f"C₃ = {tri3['C']:.0f}", C_COLOR, offset=-0.10, frac=0.60)
    vec_label(ax, utip2, origin, f"W₂ = {tri2['W']:.0f}", W_COLOR, offset=-0.10, frac=0.45)
    vec_label(ax, utip3, origin, f"W₃ = {tri3['W']:.0f}", W_COLOR, offset=0.10, frac=0.40)
    vec_label(ax, tail2, utip2, f"U₂ = {tri2['U']:.0f}", U_COLOR, offset=-0.05, frac=0.5)
    vec_label(ax, tail3, utip3, f"U₃ = {tri3['U']:.0f}", U_COLOR, offset=-0.05, frac=0.5)

    # Angles: alpha at the tail of C, beta at the tip of U (both from the axial direction)
    r = ANGLE_RADIUS_FRACTION * span
    add_angle(ax, tail2, tri2["alpha"], 1.0 * r, "α₂", C_COLOR)
    add_angle(ax, tail3, tri3["alpha"], 1.0 * r, "α₃", C_COLOR)
    add_angle(ax, utip2, tri2["beta"], 1.0 * r, "β₂", W_COLOR)
    add_angle(ax, utip3, tri3["beta"], 1.0 * r, "β₃", W_COLOR)

    # Readout box (top right, in axes coordinates so it stays put): exact component values behind the arrows
    ax.text(0.985, 0.985, "\n".join([f"Cx₁ {c1['cx']:.1f}   Cx₂ {tri2['cx']:.1f}   Cx₃ {tri3['cx']:.1f} m/s",
                                     f"Cθ₂ {tri2['ct']:.1f}   Cθ₃ {tri3['ct']:.1f} m/s",
                                     f"U₂ {tri2['U']:.1f}   U₃ {tri3['U']:.1f} m/s"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, linespacing=1.35, color="#263241",
            bbox=dict(boxstyle="round,pad=.38", fc="#f7f9fc", ec=GRID_COLOR, lw=0.8), zorder=10)
    # Legend only explains solid vs dashed (which station); the colours already identify C, U and W
    ax.legend(handles=[plt.Line2D([0], [0], color=C_COLOR, lw=2.8, label="Station 2 (stator exit / rotor inlet)"),
                       plt.Line2D([0], [0], color=C_COLOR, lw=2.8, ls=dashed, label="Station 3 (rotor exit)")],
              loc="upper left", frameon=False, fontsize=8.5)


def plot_all(stator_data, rotor_data, prefix):
    """Create the figure, draw the triangles on it and save it as PNG (plus PDF / SVG if enabled)."""
    plt.rcParams.update({"font.family": FONT_FAMILY, "font.size": BASE_FONT_SIZE, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})   # white background in saved files
    fig, ax = plt.subplots(figsize=FIGSIZE)
    plot_combined(ax, stator_data, rotor_data)
    ax.set_title("Single-stage turbine velocity triangles (common vertex at the origin)", fontsize=12.5,
                 color=TEXT_COLOR, pad=10)
    fig.tight_layout()
    prefix.parent.mkdir(parents=True, exist_ok=True)              # create the output folder if it does not exist
    fig.savefig(prefix.with_suffix(".png"), dpi=PNG_DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    if SAVE_SVG:
        fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)                                                # free the figure (matters if called in a loop)


def save_metrics_csv(rows, path):
    """Write the metrics table; each row is (parameter, absolute Mach, relative Mach, value)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Parameter", "Absolute Mach", "Relative Mach", "Value"])
        w.writerows(rows)


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    """Command-line entry point: read the CSV, build the data, draw the figure, write the outputs."""
    ap = argparse.ArgumentParser(description="Single-stage turbine velocity triangles on one figure.")
    ap.add_argument("csv_file", help="Path to the turbine report CSV")
    ap.add_argument("--out-prefix", default=None, help="Output prefix (default: the CSV path without extension)")
    args = ap.parse_args()

    sections = read_report(args.csv_file)
    # Output files go next to the CSV (same name) unless --out-prefix says otherwise
    prefix = Path(args.out_prefix) if args.out_prefix else Path(args.csv_file).with_suffix("")
    metrics_path = prefix.with_name(prefix.name + "_metrics.csv")

    stator_data = make_stator_data(sections)         # C1 and C2 (absolute velocities at the stator)
    rotor_data = make_rotor_data(sections)           # rotor inlet and exit triangles (with each station's own U)
    metric_rows = get_stage_metrics(sections)        # loading, flow coefficients, reaction, Mach numbers

    plot_all(stator_data, rotor_data, prefix)
    save_metrics_csv(metric_rows, metrics_path)

    print(f"Created: {prefix.with_suffix('.png')}")
    if SAVE_PDF:
        print(f"         {prefix.with_suffix('.pdf')}")
    if SAVE_SVG:
        print(f"         {prefix.with_suffix('.svg')}")
    print(f"Metrics CSV: {metrics_path}")


if __name__ == "__main__":
    main()