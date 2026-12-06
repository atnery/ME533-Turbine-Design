import argparse
import csv
import json
from datetime import datetime

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox
from matplotlib.widgets import Button

# ---------------------------------------------------------------------------------------------
# Manufacturing limit and starting-value rules (units: inches for lengths, degrees for angles)
# ---------------------------------------------------------------------------------------------
TE_MIN_MM = 1.5                        # minimum trailing-edge thickness (structural), mm
R2_MIN_IN = 0.5 * TE_MIN_MM / 25.4     # TE is a circle of radius R2, so thickness = 2*R2 -> R2 >= 0.75 mm

LE_R_OVER_TMAX = 0.35                  # starting LE radius as a fraction of the meanline t_max (used if le_r_over_c is not given)
LE_R_OVER_C = 0.06                     # LE radius / chord used by the geometry iteration (independent of any assumed t_max)
DB1_DEFAULT = 50                       # starting LE wedge angle [deg] (same as the original script)
DB1_MIN = 10                           # thinnest LE wedge allowed [deg]
LE_TANGENT_MAX = 70                    # the LE wedge is narrowed so the suction-side tangent (B1 + dB1/2) stays below this [deg]
STAGGER_MODE = "arc"                   # "arc": stagger = (B2 - B1)/2 (circular-arc camber), ax/c is an OUTPUT
                                       # "axial_chord": stagger is solved so ax/c equals the meanline's value (old behaviour)
DB2_DEFAULT = 2                        # starting TE wedge angle [deg] (same as the original script)


def airfoil(B1, B2, Bg, s, c, gamma, R1, dB1, R2, dB2, S2=None, S4=None, P2=None, P3=None):
    # --- Minimum trailing-edge thickness: the TE radius is raised to the limit if it is too small.
    #     This sits inside airfoil() so it applies to every caller (picker, GUI text boxes, scripts).
    R2_requested = R2
    R2 = max(R2, R2_MIN_IN)

    B1, B2, Bg, gamma = 90 - B1, 90 - B2, 90 - Bg, 90 - gamma # Convert to tangential angle convention
    B1, B2, Bg, gamma, dB1, dB2 = np.radians([B1, B2, Bg, gamma, dB1, dB2]) # Convert to radians

    bz = c * np.sin(gamma) + R1 * (1 - np.sin(B1)) + R2 * (1 - np.sin(B2)) # Axial chord
    H = c * np.cos(gamma) + R1 * np.cos(B1) - R2 * np.cos(B2) # Tangential height
    o = s * np.sin(Bg) # Throat

    # Defining points
    P1 = R1 * (1 + np.cos(B1 + 0.5 * dB1)), H - R1 * np.sin(B1 + 0.5 * dB1), np.tan(0.5 * np.pi - B1 - 0.5 * dB1)
    P4 = bz - R2 * (1 + np.cos(B2 + 0.5 * dB2)), -R2 * np.sin(B2 + 0.5 * dB2), np.tan(B2 + 0.5 * dB2 - 0.5 * np.pi)
    S1 = R1 * (1 - np.cos(B1 - 0.5 * dB1)), H + R1 * np.sin(B1 - 0.5 * dB1), np.tan(0.5 * np.pi - B1 + 0.5 * dB1)
    S5 = bz - R2 * (1 - np.cos(B2 - 0.5 * dB2)), R2 * np.sin(B2 - 0.5 * dB2), np.tan(B2 - 0.5 * dB2 - 0.5 * np.pi)

    # Pressure surface
    x_pressure, y_pressure = zip(*[p[:2] for p in [P1, P2, P3, P4] if p is not None])
    cubic_P = CubicSpline(x_pressure, y_pressure, bc_type=((1, P1[2]), (1, P4[2])))
    x_P = np.linspace(P1[0], P4[0], 200)
    y_P = cubic_P(x_P)

    # Suction surface
    Gam = np.radians(20)
    err = 1
    n = 1
    while err > 1e-6:
        S3 = P4[0] - o * np.cos(Gam + B2 - 0.5 * dB2), P4[1] + s - o * np.sin(Gam + B2 - 0.5 * dB2), np.tan(Gam + B2 - 0.5 * dB2 - 0.5 * np.pi)

        x_suction, y_suction = zip(*[p[:2] for p in [S1, S2, S3, S4, S5] if p is not None])
        cubic_S = CubicSpline(x_suction, y_suction, bc_type=((1, S1[2]), (1, S5[2])))
        x_S = np.linspace(S1[0], S5[0], 100)
        y_S = cubic_S(x_S)

        width = lambda z: np.hypot(z - P4[0], cubic_S(z) - P4[1] - s)
        i = width(x_S).argmin()
        x_t = minimize_scalar(width, bounds=(x_S[max(i - 1, 0)], x_S[min(i + 1, len(x_S) - 1)]), method="bounded").x
        Gam_act = np.arctan(cubic_S(x_t, 1)) + 0.5 * np.pi - B2 + 0.5 * dB2

        err = abs(Gam_act - Gam)
        Gam = Gam_act if Gam_act >= 0 else 0.5 * Gam
        Gam = min(Gam, 0.475 * np.pi - B2 + 0.5 * dB2)

        n += 1
        if n > 100:
            raise RuntimeError("Failed to converge on uncovered turning in less than 100 iterations.")

    # Fine suction surface
    x_S = np.linspace(S1[0], S5[0], 200)
    y_S = cubic_S(x_S)

    # Leading edge radius
    phi_LE = np.linspace(B1 + 0.5 * dB1 - np.pi, B1 - 0.5 * dB1, 50)
    x_LE = R1 * (1 - np.cos(phi_LE))
    y_LE = H + R1 * np.sin(phi_LE)

    # Trailing edge radius
    phi_TE = np.linspace(B2 + 0.5 * dB2 - np.pi, B2 - 0.5 * dB2, 50)
    x_TE = bz - R2 * (1 - np.cos(phi_TE))
    y_TE = R2 * np.sin(phi_TE)

    # Throat location and width
    t_S = (x_t, cubic_S(x_t))
    t_P = (P4[0], P4[1] + s)
    o_act = width(x_t)

    # Passage width
    d = np.hypot(x_P[:,None] - x_S[None,:], y_P[:,None] + s - y_S[None, :])
    p_width = d.min(axis=1)

    # Geometric ratios
    thickness = np.hypot(x_S[:,None] - x_P[None,:], y_S[:,None] - y_P[None,:]).min(axis=1)
    t_max = thickness.max()
    t_c = t_max / c
    ax_c = bz / c
    t_o = 2 * R2 / o_act

    # Output dicts
    profile = {"x_S": x_S, "y_S": y_S, "x_P": x_P, "y_P": y_P, "x_LE": x_LE, "y_LE": y_LE, "x_TE": x_TE, "y_TE": y_TE, "t_S": t_S, "t_P": t_P}
    params = {"Gam": Gam, "p_width": p_width, "o_act": o_act, "t_max": t_max, "t_c": t_c, "ax_c": ax_c, "t_o": t_o,
              "R2": R2, "te_mm": 2 * R2 * 25.4, "te_clamped": R2 > R2_requested}   # TE thickness actually used

    return profile, params


# ---------------------------------------------------------------------------------------------
# Reading a meanline design CSV and turning one blade row into airfoil() inputs
# (this replaces the hard-coded B1, B2, Bg, s, c, gamma, R1, dB1, R2, dB2 values of the old script)
# ---------------------------------------------------------------------------------------------
def _num(text):
    try:
        return float(text)
    except ValueError:
        return None


def read_design_csv(path):
    """Read a design CSV written by the meanline script into
    {"stations": {name: [1, 2, 3]}, "blade": {name: {"stator": v, "rotor": v}}, "stage": {name: v}}."""
    design = {"stations": {}, "blade": {}, "stage": {}}
    section = None
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            name = row[0].strip()
            if name == "STATION RESULTS":
                section = "stations"
            elif name == "BLADE ROW RESULTS":
                section = "blade"
            elif name == "STAGE RESULTS":
                section = "stage"
            elif section == "stations":
                design["stations"][name] = [_num(x) for x in row[2:5]]
            elif section == "blade":
                design["blade"][name] = {"stator": _num(row[2]), "rotor": _num(row[3])}
            elif section == "stage":
                design["stage"][name] = _num(row[2])
    return design


def blade_inputs(design, row="stator", te_over_o=None, tmax=None, stagger=None, gamma_offset=0.0, dB1=None,
                 le_r_over_c=None):
    """Starting airfoil() inputs for one blade row ("stator" or "rotor") of a design from read_design_csv().

    From the CSV: inlet/exit angle, pitch, chord, axial chord, t_max.
    Chosen here:
      Bg    = exit flow angle, so the throat is o = s*cos(exit angle), the same estimate the meanline t/o uses
      R1    = LE_R_OVER_TMAX * t_max (or the `tmax` argument [in], so an iterated t_max does not feed back into the LE)
      R2    = from the meanline te/o if given (te_over_o * o / 2), never below the 1.5 mm minimum
      gamma = stagger angle, by `stagger` (default STAGGER_MODE):
                "arc"          (B2 - B1)/2 + gamma_offset   -> the airfoil's ax/c is a result, not forced
                "axial_chord"  solved so the airfoil reproduces the CSV axial chord (including the LE/TE radii)
      dB1   = `dB1` if given, else 50 deg narrowed for high inlet angles (the suction-side tangent at the LE is
              B1 + dB1/2, so a 65 deg inlet with a 50 deg wedge would point the surface past vertical)
      R1    = le_r_over_c * c if given
    """
    b = {k: v[row] for k, v in design["blade"].items()}
    B1 = b["ANG IN"] or 0.0
    B2 = b["ANG OUT"]
    s, c, bz = b["PITCH"], b["CHORD"], b["AX CHORD"]
    tmax = tmax if tmax is not None else b["TMAX"]

    Bg = B2
    R1 = le_r_over_c * c if le_r_over_c else LE_R_OVER_TMAX * tmax
    o_est = s * np.cos(np.radians(Bg))
    R2 = max(R2_MIN_IN, 0.5 * te_over_o * o_est) if te_over_o else R2_MIN_IN

    if (stagger or STAGGER_MODE) == "arc":
        gamma = float(np.clip((B2 - B1) / 2 + gamma_offset, 0.0, 85.0))
    else:
        cos_gamma = (bz - R1 * (1 - np.cos(np.radians(B1))) - R2 * (1 - np.cos(np.radians(B2)))) / c
        gamma = float(np.degrees(np.arccos(np.clip(cos_gamma, -1, 1))))

    if dB1 is None:
        dB1 = max(float(DB1_MIN), min(DB1_DEFAULT, 2 * (LE_TANGENT_MAX - abs(B1))))

    return dict(B1=float(B1), B2=float(B2), Bg=float(Bg), s=float(s), c=float(c), gamma=gamma,
                R1=float(R1), dB1=dB1, R2=float(R2), dB2=DB2_DEFAULT)


def passage_widening(params):
    """Separation proxy: how much the passage widens on its way to the throat, as a fraction of the throat width.
    A turbine passage should narrow steadily toward the throat; widening means diffusion (a hump / adverse gradient)."""
    pw = np.asarray(params["p_width"])
    i = int(np.argmin(pw))
    increases = np.clip(np.diff(pw[:i + 1]), 0, None)
    return float(increases.sum() / pw[i])


def save_designer_json(path, inputs, params=None):
    """Write airfoil inputs in the interactive designer's Save format, so its File/Load box opens them directly."""
    keys = ("B1", "B2", "Bg", "s", "c", "gamma", "R1", "dB1", "R2", "dB2")
    design = {"Inputs": {k: float(inputs[k]) for k in keys},
              "Params": {k: round(float(v), 4) for k, v in (params or {}).items() if k != "p_width"},
              "Points": {}}
    with open(path, "w") as f:
        json.dump(design, f, indent=2)


# ---------------------------------------------------------------------------------------------
# Interactive designer (the original GUI, now started with whatever inputs it is given)
# ---------------------------------------------------------------------------------------------
def launch_designer(inputs, pts=None, block=True):
    """Open the interactive airfoil designer. inputs: dict with B1, B2, Bg, s, c, gamma, R1, dB1, R2, dB2.
    pts: optional dict of extra control points, e.g. {"S2": [x, y], "P2": [x, y]} (inches)."""
    pts = {n: list(p) for n, p in (pts or {}).items()}
    B1, B2, Bg, s, c, gamma = [inputs[k] for k in ("B1", "B2", "Bg", "s", "c", "gamma")]
    R1, dB1, R2, dB2 = [inputs[k] for k in ("R1", "dB1", "R2", "dB2")]

    profile, params = airfoil(B1, B2, Bg, s, c, gamma, R1, dB1, R2, dB2, **pts)

    x_S, y_S, x_P, y_P, x_LE, y_LE, x_TE, y_TE, t_S, t_P = [profile[k] for k in ["x_S", "y_S", "x_P", "y_P", "x_LE", "y_LE", "x_TE", "y_TE", "t_S", "t_P"]]
    p_width = params["p_width"]

    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.subplots_adjust(left=0.25)

    lines = [ax1.plot(x_S, y_S, "tab:blue")[0], ax1.plot(x_S, y_S + s, "tab:blue")[0],
             ax1.plot(x_P, y_P, "tab:red")[0], ax1.plot(x_P, y_P + s, "tab:red")[0],
             ax1.plot(x_LE, y_LE, "tab:purple")[0], ax1.plot(x_LE, y_LE + s, "tab:purple")[0],
             ax1.plot(x_TE, y_TE, "tab:purple")[0], ax1.plot(x_TE, y_TE + s, "tab:purple")[0],
             ax1.plot([t_S[0], t_P[0]], [t_S[1], t_P[1]], "tab:green", linestyle="--")[0]]
    markers = {n: ax1.plot(*p, "ko", ms=7, picker=True)[0] for n, p in pts.items()}
    labels = {n: ax1.annotate(n, p, xytext=(5, 5), textcoords="offset points") for n, p in pts.items()}
    ax1.set_aspect("equal")
    ax1.grid()
    ax1.set_title("Blade airfoil")
    ax1.set_xlabel("Axial coordinate [in]")
    ax1.set_ylabel("Tangential coordinate [in]")

    p_width_line = ax2.plot(x_P, p_width)
    ax2.set_title("Passage width")
    ax2.set_xlabel("Axial coordinate [in]")
    ax2.set_ylabel("Passage width [in]")
    ax2.grid()

    dragging = None

    def update(text=None):
        try:
            vals = {arg: float(box.text) for arg, box in text_boxes.items()}
        except ValueError:
            ax1.set_title("Not a number")
            fig.canvas.draw_idle()
            return

        try:
            new_profile, new_params = airfoil(**vals, **pts)
        except ValueError:
            ax1.set_title("Invalid: points out of order")
            fig.canvas.draw_idle()
            return
        except RuntimeError:
            ax1.set_title("Invalid: failed to converge on uncovered turning")
            fig.canvas.draw_idle()
            return

        profile.update(new_profile)
        params.update(new_params)

        # Show the TE radius that was actually used (raised to the 1.5 mm limit if needed)
        if new_params["te_clamped"]:
            text_boxes["R2"].eventson = False
            text_boxes["R2"].set_val(f"{new_params['R2']:.5f}")
            text_boxes["R2"].eventson = True

        s = vals["s"]
        lines[0].set_data(profile["x_S"], profile["y_S"])
        lines[1].set_data(profile["x_S"], profile["y_S"] + s)
        lines[2].set_data(profile["x_P"], profile["y_P"])
        lines[3].set_data(profile["x_P"], profile["y_P"] + s)
        lines[4].set_data(profile["x_LE"], profile["y_LE"])
        lines[5].set_data(profile["x_LE"], profile["y_LE"] + s)
        lines[6].set_data(profile["x_TE"], profile["y_TE"])
        lines[7].set_data(profile["x_TE"], profile["y_TE"] + s)
        lines[8].set_data([profile["t_S"][0], profile["t_P"][0]], [profile["t_S"][1], profile["t_P"][1]])

        ax1.set_title("Blade airfoil")

        p_width_line[0].set_data(profile["x_P"], params["p_width"])
        ax2.relim()
        ax2.autoscale_view()

        info.set_text(
            f"Uncovered turning = {np.degrees(params['Gam']):.2f} deg\n"
            f"Throat width = {params['o_act']:.4f} in\n"
            f"Max thickness = {params['t_max']:.4f} in\n"
            f"t_max/c = {params['t_c']:.3f}\n"
            f"bz/c = {params['ax_c']:.3f}\n"
            f"te/o = {params['t_o']:.3f}\n"
            f"TE thickness = {params['te_mm']:.2f} mm" + (" (raised to min)" if params["te_clamped"] else "")
        )

        fig.canvas.draw_idle()

    def on_press(event):
        nonlocal dragging

        if event.inaxes is not ax1:
            return

        for name, m in markers.items():
            if m.contains(event)[0]:
                dragging = name
                return

    def on_move(event):
        if dragging is None or event.inaxes is not ax1:
            return

        pts[dragging] = [event.xdata, event.ydata]
        markers[dragging].set_data([event.xdata], [event.ydata])
        labels[dragging].xy = (event.xdata, event.ydata)

        update()

    def on_release(event):
        nonlocal dragging
        if dragging is not None:
            sync_point_boxes(dragging)
            update()
        dragging = None

    def set_point(name, k, text):
        try:
            pts[name][k] = float(text)
        except ValueError:
            ax1.set_title("Not a number")
            fig.canvas.draw_idle()
            return
        markers[name].set_data([pts[name][0]], [pts[name][1]])
        labels[name].xy = tuple(pts[name])
        update()

    def sync_point_boxes(name):
        for k, box in enumerate(point_boxes[name]):
            box.eventson = False
            box.set_val(f"{pts[name][k]:.4f}")
            box.eventson = True

    def save_inputs(event):
        design = {
            "Inputs": {arg: float(box.text) for arg, box in text_boxes.items()},
            "Params": {arg: round(float(v), 4) for arg, v in params.items() if arg != "p_width"},
            "Points": {name: [float(x), float(y)] for name, (x, y) in pts.items()}
        }
        name = f"blade_design_{datetime.now():%Y%m%d_%H%M%S}.json"
        with open(name, "w") as f:
            json.dump(design, f, indent=2)

        ax1.set_title(f"Design saved to {name}")
        fig.canvas.draw_idle()

    def save_profile(event):
        p = profile
        x = np.concatenate((p["x_LE"][::-1], p["x_P"], p["x_TE"], p["x_S"][::-1]))
        y = np.concatenate((p["y_LE"][::-1], p["y_P"], p["y_TE"], p["y_S"][::-1]))
        blade = np.column_stack((x, y)) * 25.4 # Convert to mm
        name = f"blade_profile_{datetime.now():%Y%m%d_%H%M%S}.txt"
        np.savetxt(name, blade, fmt="%.6f")

        ax1.set_title(f"Profile saved to {name}")
        fig.canvas.draw_idle()

    def load_inputs(event=None):
        name = file_box.text.strip()
        if not name.endswith(".json"):
            name += ".json"
        try:
            with open(name) as f:
                design = json.load(f)
        except FileNotFoundError:
            ax1.set_title(f"File not found: {name}")
            fig.canvas.draw_idle()
            return

        for k, box in text_boxes.items():
            box.eventson = False
            box.set_val(str(design["Inputs"][k]))
            box.eventson = True

        for pname, (x, y) in design["Points"].items():
            if pname in pts:
                pts[pname] = [x, y]
                markers[pname].set_data([x], [y])
                labels[pname].xy = (x, y)
                sync_point_boxes(pname)

        update()
        ax1.set_title(f"Loaded {name}")
        fig.canvas.draw_idle()

    def rescale(event):
        ax1.relim()
        ax1.autoscale_view()
        fig.canvas.draw_idle()

    def invert_y(event):
        ax1.invert_yaxis()
        fig.canvas.draw_idle()


    labelled_inputs = {"B1": ("Inlet angle [deg]    ", B1),
                       "B2": ("Exit angle [deg]    ", B2),
                       "Bg": ("Gauging angle [deg]    ", Bg),
                       "s": ("Pitch [in]    ", s),
                       "c": ("Chord [in]    ", c),
                       "gamma": ("Stagger angle [deg]    ", gamma),
                       "R1": ("LE radius [in]    ", R1),
                       "dB1": ("LE wedge [deg]   ", dB1),
                       "R2": ("TE radius [in]    ", R2),
                       "dB2": ("TE wedge [deg]   ", dB2)}

    top, h, gap = 0.9, 0.04, 0.015
    text_boxes = {}
    for n, (arg, (label, val)) in enumerate(labelled_inputs.items()):
        bottom = top - n * (h + gap)
        text_boxes[arg] = TextBox(fig.add_axes([0.1, bottom, 0.04, h]), label, initial=str(round(val, 5)))
        text_boxes[arg].on_submit(update)

    point_boxes = {}
    row_top = bottom - 2 * (h + gap)

    for n, (name, (x, y)) in enumerate(pts.items()):
        b = row_top - n * (h + gap)
        box_x = TextBox(fig.add_axes([0.10, b, 0.04, h]), name + "    ", initial=f"{x:.4f}")
        box_y = TextBox(fig.add_axes([0.15, b, 0.04, h]), "", initial=f"{y:.4f}")
        box_x.on_submit(lambda text, name=name: set_point(name, 0, text))
        box_y.on_submit(lambda text, name=name: set_point(name, 1, text))
        point_boxes[name] = (box_x, box_y)

    save_button = Button(fig.add_axes([0.05, 0.05, 0.04, 0.04]), "Save")
    save_button.on_clicked(save_inputs)

    profile_button = Button(fig.add_axes([0.1, 0.05, 0.04, 0.04]), "Profile")
    profile_button.on_clicked(save_profile)

    load_button = Button(fig.add_axes([0.15, 0.05, 0.04, 0.04]), "Load")
    load_button.on_clicked(load_inputs)

    file_box = TextBox(fig.add_axes([0.05, 0.10, 0.14, 0.04]), "File    ", initial="")
    file_box.on_submit(load_inputs)

    rescale_button = Button(fig.add_axes([0.175, 0.9, 0.04, 0.04]), "Rescale")
    rescale_button.on_clicked(rescale)

    invert_button = Button(fig.add_axes([0.175, 0.845, 0.04, 0.04]), "Invert")
    invert_button.on_clicked(invert_y)

    info = fig.text(0.02, 0.25, "", fontsize=10, va="top")

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_release_event", on_release)

    # Keep the widgets alive when the figure is opened without blocking
    fig._widgets = (text_boxes, point_boxes, save_button, profile_button, load_button, file_box,
                    rescale_button, invert_button)

    update()
    plt.show(block=block)
    return fig


if __name__ == "__main__":
    # Examples:
    #   python airfoil_designer.py                                    -> the old default blade
    #   python airfoil_designer.py "single stage design points/design_R0.34_phi0.32.csv" rotor
    #   python airfoil_designer.py design.csv stator --te-over-o 0.09
    parser = argparse.ArgumentParser(description="Interactive airfoil designer")
    parser.add_argument("csv", nargs="?", help="design CSV written by the meanline script")
    parser.add_argument("row", nargs="?", default="stator", choices=["stator", "rotor"])
    parser.add_argument("--te-over-o", type=float, default=None, help="meanline te/o used to size the TE radius")
    args = parser.parse_args()

    if args.csv:
        inputs = blade_inputs(read_design_csv(args.csv), args.row, args.te_over_o)
    else:
        inputs = dict(B1=30, B2=60, Bg=58, s=0.75, c=1, gamma=30, R1=0.08, dB1=50, R2=0.010, dB2=2)

    launch_designer(inputs)