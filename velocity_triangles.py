#!/usr/bin/env python3
"""Generate separate stator and rotor velocity-triangle figures from a turbine CSV.

CSV format expected:
  STATION RESULTS: station columns 1, 2, 3
  STAGE RESULTS:   one VALUE column

Velocity convention:
  x = axial direction, y = tangential direction
  C = absolute velocity, U = blade speed, W = relative velocity = C - U
  alpha and beta are measured from the positive axial (+x) direction.

Outputs (using the selected output prefix):
  <prefix>_stator.png/.pdf/.svg
  <prefix>_rotor.png/.pdf/.svg
  <prefix>_metrics.csv

WHAT YOU NORMALLY MODIFY:
  1. The CONFIGURATION section below for plot appearance and output settings.
  2. The input CSV path when running the script, or the default path in main().
  3. The station mapping only if your CSV uses a different station convention.
"""

# -----------------------------------------------------------------------------
# IMPORTS: Python modules used to read the report and draw/save the figures.
# -----------------------------------------------------------------------------
import argparse                         # Reads command-line options such as the CSV path.
import csv                              # Reads the comma-separated turbine report.
import math                             # Provides hypot(), atan2(), and degree conversion.
from pathlib import Path                # Handles file paths in a Windows/Linux-safe way.

import matplotlib.pyplot as plt         # Creates the figures and plots.
from matplotlib.patches import Arc, FancyArrowPatch  # Draws angle arcs and velocity arrows.


# =============================================================================
# CONFIGURATION: THESE ARE THE MAIN SETTINGS YOU MAY WANT TO CHANGE.
# =============================================================================

# Velocity-vector colors. Change these hex color strings to change the plots.
C_COLOR = "#20252b"                     # Absolute velocity C: dark gray/black.
U_COLOR = "#2872cf"                     # Blade speed U: blue.
W_COLOR = "#22965b"                     # Relative velocity W: green.
C2_COLOR = "#b34b4b"                    # Stator exit velocity C2: muted red.

# General plot colors and font settings.
GRID_COLOR = "#d9e0e8"                  # Light gray reference axes and table borders.
MUTED_COLOR = "#596579"                 # Secondary text color.
TEXT_COLOR = "#202b3a"                  # Main title and annotation color.
FONT_FAMILY = "DejaVu Sans"             # Font used throughout the figures.
BASE_FONT_SIZE = 9                      # Default Matplotlib font size, in points.

# Figure dimensions, in inches. Increase these if labels/arrows look crowded.
STATOR_FIGSIZE = (7.0, 6.4)             # Width, height of the stator figure.
ROTOR_FIGSIZE = (11.0, 5.8)             # Width, height of the two-panel rotor figure.

# Arrow and angle appearance.
ARROW_WIDTH = 2.8                       # Velocity-arrow line width.
ARROW_HEAD_SIZE = 15                    # Arrowhead size used by Matplotlib.
ANGLE_RADIUS_FRACTION = 0.095           # Angle-arc radius relative to plot span.

# Export settings.
PNG_DPI = 350                           # Resolution of exported PNG images.
SAVE_PDF = True                         # Also save vector-quality PDF versions.
SAVE_SVG = True                         # Also save editable/vector SVG versions.

# Station indices in the parsed CSV arrays. These are zero-based Python indices
# AFTER the first CSV column (the row label) has been removed:
#   CSV station 1 -> index 1; station 2 -> index 2; station 3 -> index 3.
STATOR_INLET_INDEX = 1                  # Station 1: stator inlet.
STATOR_EXIT_INDEX = 2                   # Station 2: stator exit / rotor inlet.
ROTOR_INLET_INDEX = 2                   # Station 2: rotor inlet.
ROTOR_EXIT_INDEX = 3                    # Station 3: rotor exit.


# -----------------------------------------------------------------------------
# CSV READING AND DATA EXTRACTION
# -----------------------------------------------------------------------------
def read_report(path):
    """Read the report's named sections into nested dictionaries."""
    sections = {}                       # Stores each report section and its rows.
    current = None                       # Tracks which section is currently being read.

    with open(path, newline="", encoding="utf-8-sig") as report_file:
        reader = csv.reader(report_file) # Creates a CSV row iterator.
        for row in reader:               # Processes one row at a time.
            if not row or not any(cell.strip() for cell in row):
                continue                # Skip empty rows.

            key = row[0].strip()         # First CSV field is the row label or section name.
            if key.endswith("RESULTS"):
                current = key            # A section header starts a new section.
                sections[current] = {}   # Create an empty dictionary for that section.
            elif current:
                # Store all fields after the row label. Index 0 is usually the units.
                sections[current][key] = [cell.strip() for cell in row[1:]]

    # These sections are required for the velocity diagrams and stage blade speed.
    for required_section in ("STATION RESULTS", "STAGE RESULTS"):
        if required_section not in sections:
            raise ValueError(f"CSV is missing section: {required_section}")

    return sections                      # Return the parsed report data.


def val(section, key, index, required=True):
    """Get a numeric value from a report row using a zero-based data index."""
    try:
        raw_value = section[key][index]  # Read the requested field.
        if not raw_value:                # Empty strings cannot be converted to floats.
            raise ValueError
        return float(raw_value)          # Convert the CSV text to a number.
    except (KeyError, IndexError, ValueError):
        if required:
            # index + 1 is the human-readable station number for these report rows.
            raise ValueError(f"Missing/invalid {key}, data column {index + 1}")
        return None                      # Optional values return None if unavailable.


def get_stage_metrics(sections):
    """Calculate the stage coefficients and collect Mach numbers for the table."""
    station = sections["STATION RESULTS"]
    stage = sections["STAGE RESULTS"]

    blade_speed = val(stage, "U", 1)    # Mean blade speed U, in m/s.
    cx_station_1 = val(station, "CX", STATOR_INLET_INDEX)
    cx_station_2 = val(station, "CX", STATOR_EXIT_INDEX)
    cx_station_3 = val(station,"CX",ROTOR_EXIT_INDEX)

    print(cx_station_3)

    psi = val(stage, "PSI", 1)          # Loading coefficient from the report.
    reaction = val(stage, "REACTION", 1)  # Degree of reaction from the report.

    # Absolute and relative Mach numbers at stations 1, 2, and 3.
    mach = [val(station, "MACH", i) for i in (1, 2, 3)]
    mrel = [val(station, "MREL", i) for i in (1, 2, 3)]

    # Each row is: parameter name, absolute Mach, relative Mach, scalar value.
    # A stationary stator has W=C, so its absolute and relative Mach values match.
    rows = [
        ("Loading coefficient, ψ", "—", "—", f"{psi:.4f}"),
        ("Stator flow coefficient, φₛ = Cx₁/U", "—", "—",
         f"{cx_station_2 / blade_speed:.4f}"),
        ("Rotor flow coefficient, φᵣ = Cx₂/U", "—", "—",
         f"{cx_station_3 / blade_speed:.4f}"),
        ("Degree of reaction, R", "—", "—", f"{reaction:.4f}"),
        ("Inlet (station 1)", f"{mach[0]:.4f}", f"{mrel[0]:.4f}", ""),
        ("Stator (1 → 2)", f"{mach[0]:.4f} → {mach[1]:.4f}",
         f"{mach[0]:.4f} → {mach[1]:.4f}", ""),
        ("Rotor (2 → 3)", f"{mach[1]:.4f} → {mach[2]:.4f}",
         f"{mrel[1]:.4f} → {mrel[2]:.4f}", ""),
    ]
    return rows                        # Send the table rows back to the caller.


# -----------------------------------------------------------------------------
# VELOCITY TRIANGLE DATA
# -----------------------------------------------------------------------------
def make_stator_data(sections):
    """Return stator inlet/exit absolute velocities and their flow angles."""
    station = sections["STATION RESULTS"]
    result = []

    # A stator does not rotate, so U=0 and W=C at both stator stations.
    for label, index in (("Stator inlet · station 1", STATOR_INLET_INDEX),
                         ("Stator exit · station 2", STATOR_EXIT_INDEX)):
        cx = val(station, "CX", index)   # Axial component of absolute velocity.
        ct = val(station, "CTHETA", index)  # Tangential component of absolute velocity.

        result.append({
            "label": label,
            "cx": cx,
            "ct": ct,
            "C": math.hypot(cx, ct),     # Magnitude sqrt(Cx^2 + Ctheta^2).
            "alpha": math.degrees(math.atan2(ct, cx)),  # Angle from +axial direction.
        })

    return result                        # Contains station 1 and station 2 data.


def make_rotor_data(sections):
    """Return rotor inlet and exit triangles, using W=C-U."""
    station = sections["STATION RESULTS"]
    stage = sections["STAGE RESULTS"]
    blade_speed = val(stage, "U", 1)     # Rotor blade speed, assumed constant at mean radius.
    result = []

    # Rotor inlet is station 2; rotor exit is station 3.
    for label, index in (("Station 2: Stator Exit/Rotor Inlet", ROTOR_INLET_INDEX),
                         ("Station 3: Rotor Exit", ROTOR_EXIT_INDEX)):
        cx = val(station, "CX", index)   # Axial component of absolute velocity C.
        ct = val(station, "CTHETA", index)  # Tangential component of absolute velocity C.

        wx = cx                            # Blade speed has no axial component.
        wt = ct - blade_speed              # Relative tangential component: Wtheta=Ctheta-U.

        result.append({
            "label": label,
            "cx": cx,
            "ct": ct,
            "wx": wx,
            "wt": wt,
            "C": math.hypot(cx, ct),      # Absolute velocity magnitude.
            "U": blade_speed,             # Blade speed magnitude.
            "W": math.hypot(wx, wt),      # Relative velocity magnitude.
            "alpha": math.degrees(math.atan2(ct, cx)),
            "beta": math.degrees(math.atan2(wt, wx)),
        })

    return result                        # Contains rotor inlet and rotor exit triangles.


# -----------------------------------------------------------------------------
# COMMON PLOTTING HELPERS
# -----------------------------------------------------------------------------
def draw_arrow(ax, start, end, color, linewidth=ARROW_WIDTH):
    """Draw a vector arrow from start=(x,y) to end=(x,y)."""
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",               # Filled arrow head.
        mutation_scale=ARROW_HEAD_SIZE,  # Arrow-head size.
        linewidth=linewidth,
        color=color,
        shrinkA=0, shrinkB=0,            # Do not shorten the vector at either end.
        capstyle="round", joinstyle="round",
        zorder=5,                        # Draw arrows above the reference axes.
    )
    ax.add_patch(arrow)                  # Add the arrow to the selected plot axes.


def set_equal_triangle_axes(ax, x_points, y_points):
    """Set equal x/y scaling and hide ticks for a clean velocity-vector diagram."""
    span_x = max(x_points) - min(x_points)
    span_y = max(y_points) - min(y_points)
    span = max(span_x, span_y, 1.0) * 1.38  # Add whitespace around the vectors.
    x_mid = (max(x_points) + min(x_points)) / 2
    y_mid = (max(y_points) + min(y_points)) / 2

    ax.set_xlim(x_mid - span / 2, x_mid + span / 2)
    ax.set_ylim(y_mid - span / 2, y_mid + span / 2)
    ax.set_aspect("equal", adjustable="box")  # One m/s has same scale in x and y.
    ax.set_xticks([])                    # Hide numeric x-axis ticks.
    ax.set_yticks([])                    # Hide numeric y-axis ticks.
    for spine in ax.spines.values():     # Remove the rectangular plot border.
        spine.set_visible(False)
    ax.axhline(0, color=GRID_COLOR, lw=0.8, zorder=0)  # Axial reference line.
    ax.axvline(0, color=GRID_COLOR, lw=0.8, zorder=0)  # Tangential reference line.
    return span                         # Return span for sizing angle arcs.


def add_angle_label(ax, origin, angle_deg, radius, label, color):
    """Draw an angle arc from +axial and place its text near the arc."""
    angle_rad = math.radians(angle_deg)
    ax.add_patch(Arc(
        origin, 2 * radius, 2 * radius,
        theta1=min(0, angle_deg), theta2=max(0, angle_deg),
        color=color, lw=1.35, zorder=7,
    ))
    mid_angle = angle_rad / 2
    text_x = origin[0] + 1.35 * radius * math.cos(mid_angle)
    text_y = origin[1] + 1.35 * radius * math.sin(mid_angle)
    ax.text(text_x, text_y, f"{label}={angle_deg:.1f}°",
            color=color, fontsize=8.5, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=8)


def add_magnitude_box(ax, lines):
    """Put velocity magnitudes in the upper-right corner of an axes."""
    ax.text(
        0.985, 0.985, "\n".join(lines), transform=ax.transAxes,
        ha="right", va="top", fontsize=8.5, linespacing=1.35,
        color="#263241",
        bbox=dict(boxstyle="round,pad=.38", fc="#f7f9fc",
                  ec=GRID_COLOR, lw=0.8),
        zorder=10,
    )


def set_plot_style():
    """Apply consistent white backgrounds, font, and default text sizing."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": BASE_FONT_SIZE,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_figure(fig, output_prefix):
    """Save a figure as PNG and, optionally, PDF and SVG; then close it."""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=PNG_DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    if SAVE_SVG:
        fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)                      # Free memory after exporting the figure.


# -----------------------------------------------------------------------------
# STATOR FIGURE: TWO ABSOLUTE VELOCITY VECTORS, C1 AND C2
# -----------------------------------------------------------------------------
def plot_stator(stator_data, output_prefix):
    """Create a standalone stator diagram showing station 1 and station 2."""
    fig, ax = plt.subplots(figsize=STATOR_FIGSIZE)

    # The two stator velocities are both drawn from the origin because U=0.
    c1, c2 = stator_data
    origin = (0.0, 0.0)
    end_1 = (c1["cx"], c1["ct"])
    end_2 = (c2["cx"], c2["ct"])

    span = set_equal_triangle_axes(
        ax,
        [origin[0], end_1[0], end_2[0]],
        [origin[1], end_1[1], end_2[1]],
    )

    draw_arrow(ax, origin, end_1, C_COLOR)  # C1: stator inlet absolute velocity.
    draw_arrow(ax, origin, end_2, C2_COLOR)  # C2: stator exit absolute velocity.

    # Both alpha angles are measured from the positive axial direction.
    # Use two radii so the angle arcs/text are distinguishable when close together.
    add_angle_label(ax, origin, c1["alpha"], ANGLE_RADIUS_FRACTION * span,
                    r"α₁", C_COLOR)
    add_angle_label(ax, origin, c2["alpha"], 1.55 * ANGLE_RADIUS_FRACTION * span,
                    r"α₂", C2_COLOR)

    # Magnitudes are displayed in a corner instead of being written on the arrows.
    add_magnitude_box(ax, [f"C₁  {c1['C']:.1f} m/s",
                           f"C₂  {c2['C']:.1f} m/s",
                           "U = 0 (stationary stator)",
                           "W = C (stator frame)"])

    ax.set_title("Stator velocity diagram", fontsize=12, weight="semibold",
                 color=TEXT_COLOR, pad=12)
    ax.text(0.5, -0.08, "x: axial velocity     y: tangential velocity",
            transform=ax.transAxes, ha="center", color=MUTED_COLOR, fontsize=8)

    # Legend explains the two vector colors.
    legend_handles = [
        plt.Line2D([0], [0], color=C_COLOR, lw=2.8, label="C₁  Stator inlet"),
        plt.Line2D([0], [0], color=C2_COLOR, lw=2.8, label="C₂  Stator exit"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=False, fontsize=8.5)

    save_figure(fig, output_prefix)     # Writes <prefix>.png/.pdf/.svg.


# -----------------------------------------------------------------------------
# ROTOR FIGURE: INLET AND EXIT VELOCITY TRIANGLES
# -----------------------------------------------------------------------------
def plot_rotor(rotor_data, output_prefix):
    """Create a standalone two-panel figure for rotor inlet and rotor exit."""
    fig, axes = plt.subplots(1, 2, figsize=ROTOR_FIGSIZE)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.86, bottom=0.16, wspace=0.18)

    for ax, tri in zip(axes, rotor_data):
        origin = (0.0, 0.0)           # Tail of the absolute velocity C and blade speed U.
        blade_tip = (0.0, tri["U"])  # End of U, directed in the positive tangential direction.
        absolute_tip = (tri["cx"], tri["ct"])  # End of C.

        # W is drawn from the tip of U to the tip of C, so C = U + W.
        span = set_equal_triangle_axes(
            ax,
            [origin[0], blade_tip[0], absolute_tip[0]],
            [origin[1], blade_tip[1], absolute_tip[1]],
        )

        draw_arrow(ax, origin, blade_tip, U_COLOR)       # Blade speed vector U.
        draw_arrow(ax, blade_tip, absolute_tip, W_COLOR) # Relative velocity vector W.
        draw_arrow(ax, origin, absolute_tip, C_COLOR)    # Absolute velocity vector C.

        # alpha is measured at the origin; beta is measured from +axial at the
        # rotor-relative-velocity tail (the tip of U).
        radius = ANGLE_RADIUS_FRACTION * span
        add_angle_label(ax, origin, tri["alpha"], radius, r"α", C_COLOR)
        add_angle_label(ax, blade_tip, tri["beta"], radius, r"β", W_COLOR)

        # Keep magnitudes in the top-right corner to avoid arrow overlap.
        add_magnitude_box(ax, [f"C  {tri['C']:.1f} m/s",
                               f"U  {tri['U']:.1f} m/s",
                               f"W  {tri['W']:.1f} m/s"])
        ax.set_title(tri["label"], fontsize=10.5, weight="semibold",
                     color=TEXT_COLOR, pad=8)

    # One shared legend for both rotor panels.
    legend_handles = [
        plt.Line2D([0], [0], color=C_COLOR, lw=2.8, label="C  Absolute velocity"),
        plt.Line2D([0], [0], color=U_COLOR, lw=2.8, label="U  Blade speed"),
        plt.Line2D([0], [0], color=W_COLOR, lw=2.8, label="W  Relative velocity"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.035))
    fig.suptitle("Rotor velocity triangles", fontsize=12, weight="semibold",
                 color=TEXT_COLOR, y=0.97)

    save_figure(fig, output_prefix)     # Writes <prefix>.png/.pdf/.svg.


# -----------------------------------------------------------------------------
# OPTIONAL METRICS TABLE DATA EXPORT
# -----------------------------------------------------------------------------
def save_metrics_csv(rows, output_path):
    """Save the stage coefficient and Mach-number table as a separate CSV."""
    with open(output_path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["Parameter", "Absolute Mach", "Relative Mach", "Value"])
        writer.writerows(rows)


# -----------------------------------------------------------------------------
# MAIN PROGRAM: READ INPUT, GENERATE TWO FIGURES, AND REPORT OUTPUT LOCATIONS
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate separate stator and rotor velocity-triangle figures."
    )

    # REQUIRED INPUT: the path to the turbine report CSV.
    parser.add_argument("csv_file", help="Path to turbine report CSV")

    # OPTIONAL OUTPUT PREFIX: controls the names and folder of generated files.
    parser.add_argument(
        "--out-prefix", default=None,
        help="Output filename prefix; defaults to the input CSV filename without extension",
    )
    args = parser.parse_args()

    sections = read_report(args.csv_file)  # Parse the report into named sections.

    # If no output prefix is supplied, use the input CSV's path and filename.
    prefix = Path(args.out_prefix) if args.out_prefix else Path(args.csv_file).with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)  # Create output folder if needed.

    # Add suffixes so the stator and rotor files are saved separately.
    stator_prefix = prefix.with_name(prefix.name + "_stator")
    rotor_prefix = prefix.with_name(prefix.name + "_rotor")
    metrics_path = prefix.with_name(prefix.name + "_metrics.csv")

    # Extract the vectors/angles and make each figure independently.
    stator_data = make_stator_data(sections)
    rotor_data = make_rotor_data(sections)
    metric_rows = get_stage_metrics(sections)

    plot_stator(stator_data, stator_prefix)  # Creates the stator-only figure.
    plot_rotor(rotor_data, rotor_prefix)     # Creates the rotor-only figure.
    save_metrics_csv(metric_rows, metrics_path)  # Exports coefficients and Mach numbers.

    # Print the exact files created so they are easy to locate.
    print("Created stator figure:")
    print(f"  {stator_prefix.with_suffix('.png')}")
    print("Created rotor figure:")
    print(f"  {rotor_prefix.with_suffix('.png')}")
    if SAVE_PDF:
        print(f"PDF versions: {stator_prefix.with_suffix('.pdf')} and {rotor_prefix.with_suffix('.pdf')}")
    if SAVE_SVG:
        print(f"SVG versions: {stator_prefix.with_suffix('.svg')} and {rotor_prefix.with_suffix('.svg')}")
    print(f"Metrics CSV: {metrics_path}")


if __name__ == "__main__":
    main()                                # Run main() only when this file is executed directly.
