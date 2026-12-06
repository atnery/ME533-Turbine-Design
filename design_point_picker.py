# Design point picker for the meanline sweep
#
# Called from the meanline run script. Click any panel of the combined contour figure and this module
#   1. snaps to the nearest grid point of the sweep and marks it on every panel,
#   2. runs the geometry routine chosen by the two switches below (meanline <-> airfoil convergence loop and/or
#      lowest-loss search) and writes a CSV (same format as the best-design CSV) to "single stage design points",
#      with convergence on only once the loop has converged,
#   3. opens a blade window: stator and rotor airfoils from airfoil_designer_2.py built from that design, with the
#      meanline assumptions (t_max/c, axial chord/c, te/o) compared against what the airfoil actually has.
#
# Points can also be typed in: a text box under the figure ("0.45, 0.50; 0.60, 0.40") or the `points` argument.
#
# Use:  DesignPointPicker(fig, panel_axes, Reac, Phi, valid, cfg, points=None, converge=True, minimize_loss=True)
#       then   plt.show()

import csv
import os
import re
import shutil
import tempfile
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox
from CoolProp.CoolProp import PropsSI

from single_stage import single_stage_turbine
import airfoil_designer_2 as ad
from geometry_convergence import converge_design
from geometry_optimizer import optimize_geometry

OUT_DIR = "single stage design points"    # folder for the clicked-point CSVs (created in the working directory)
EXPORT_ON_CLICK = True                    # False -> only show the blades, no CSV

# Geometry search / convergence (meanline <-> airfoil loop)
# Two independent switches (the run script can override them: DesignPointPicker(..., converge=, minimize_loss=)):
#
#   CONVERGE_GEOMETRY  feed the airfoil's t_max/c, ax/c, te/o back into the meanline until they agree
#   MINIMIZE_LOSS      search for the lowest-loss blade geometry (settings at the top of geometry_optimizer.py)
#
#   convergence | minimise loss | what happens
#   ------------+---------------+------------------------------------------------------------------------------
#   off         | off           | one meanline pass with your default ratios + the default-rule airfoil; CSV written
#   on          | off           | default-rule airfoil, meanline <-> airfoil loop until aligned; CSV once converged
#   off         | on            | lowest-loss search, but every trial is one pass with your ASSUMED ratios (so Y only
#               |               | responds to h/c; wedge and stagger are set by the limits alone); CSV after final pass
#   on          | on            | lowest-loss search on self-consistent blades; CSV only once the final loop converges
CONVERGE_GEOMETRY = True
MINIMIZE_LOSS = False
CONVERGE_TOL = 0.005                      # converged when every ratio changes by < 0.5 % between passes
CONVERGE_MAX_ITER = 15
CONVERGE_RELAX = 1.0                      # < 1 damps the update if the loop oscillates
WRITE_UNCONVERGED = False                 # True -> write the CSV even if the iteration limit is hit
AIRFOIL_POINTS = {}                       # hand-placed control points kept on every pass, e.g.
                                          # {"rotor": {"S2": [1.0, 2.2]}, "stator": {}}  (inches, see airfoil_designer.py)
DIFF_FLAG = 0.10                          # flag a ratio that differs from the meanline value by more than 10 %
TE_OVER_O_MAX = 0.4                       # KO trailing-edge loss is only valid up to t/o = 0.4

M_TO_IN = 39.3700787
M2_TO_IN2 = M_TO_IN**2


def fmt(x):
    """Format a CSV value (blank for None / non-finite)."""
    if x is None or not np.isfinite(x):
        return ""
    return f"{x:.6g}"


# ---------------------------------------------------------------------------------------------
# CSV export (the same calculation and layout as the meanline script's best-design CSV)
# ---------------------------------------------------------------------------------------------
def export_design_csv(reac, phi, cfg, path, debug=False):
    """Re-run one (reaction, phi) design and write the design CSV to `path`.

    cfg: dict with T01, P01, PR, mdot_core, mdot_cool_s, mdot_cool_r, r_mean, U_target, AN2_limit,
         geom_s, geom_r, loss_select, output_names.
    Returns a dict with the solved design (best, sol, psi, lambda_s, lambda_r, blades, ...).
    """
    T01, P01, PR = cfg["T01"], cfg["P01"], cfg["PR"]
    mdot_core, mdot_cool_s, mdot_cool_r = cfg["mdot_core"], cfg["mdot_cool_s"], cfg["mdot_cool_r"]
    r_mean, U_target = cfg["r_mean"], cfg["U_target"]
    geom_s, geom_r = cfg["geom_s"], cfg["geom_r"]

    # Recover the selected design
    best_output = single_stage_turbine(
        T01, P01, P01/PR,
        mdot_core, mdot_cool_s, mdot_cool_r,
        reac, r_mean, U_target,
        geom_s=geom_s,
        geom_r=geom_r,
        loss_select=cfg["loss_select"],
        phi=phi,
        debug=debug,
        AN2_max=cfg["AN2_limit"]
    )

    # Extract relevant outputs
    best = dict(zip(cfg["output_names"], best_output[:-1]))
    sol = best_output[-1]
    sc_opt_s = best_output[-6]
    sc_opt_r = best_output[-5]
    psi = best_output[-4]
    lambda_s = best_output[-3]
    lambda_r = best_output[-2]

    if not sol:
        raise ValueError("Selected design could not be recomputed.")

    # Design parameters
    reaction = reac
    N = best["N_rpm"]
    W = best["W"]

    h1, h2, h3 = best["h1"], best["h2"], best["h3"]
    A1, A2, A3 = best["A1"], best["A2"], best["A3"]

    # Radii (m)
    rh1, rt1 = best["r_hub1"], best["r_tip1"]
    rh2, rt2 = best["r_hub2"], best["r_tip2"]
    rh3, rt3 = best["r_hub3"], best["r_tip3"]

    # Computes chord based on blade height and h/c ratio
    chord_s = h2 / geom_s["h_over_c"]
    chord_r = h3 / geom_r["h_over_c"]

    # Station properties
    T = [sol["T1"], sol["T2"], sol["T3"]]
    P = [sol["P1"], sol["P2"], P01 / PR]
    T0 = [T01, sol["T02"], best["T03"]]
    P0 = [P01, sol["P02"], best["P03"]]

    rho = [PropsSI("D", "T", T[i], "P", P[i], "Air") for i in range(3)]
    a = [PropsSI("A", "T", T[i], "P", P[i], "Air") for i in range(3)]

    V1 = sol["V1"]
    V2 = best["M2"] * a[1]
    V3 = best["M3"] * a[2]
    V = [V1, V2, V3]

    Vx = [V1, V2*np.cos(np.radians(best["alpha2"])), V3*np.cos(np.radians(best["alpha3"]))]
    Vtheta = [
        0.0,
        np.sqrt(max(V2**2 - V1**2, 0)),
        V3 * np.sin(np.radians(best["alpha3"]))
    ]
    alpha = [0.0, best["alpha2"], best["alpha3"]]
    Mach = [V[i] / a[i] for i in range(3)]

    Wrel = [V[0], best["M2R"] * a[1], best["M3R"] * a[2]]
    beta = [0, best["beta2"], best["beta3"]]
    Mrel = [Mach[0], best["M2R"], best["M3R"]]

    P0rel = [P01, sol["P02R"], sol["P03R"]]
    T0rel = [T01, sol["T02R"], sol["T03R"]]

    area = [A1, A2, A3]
    height = [h1, h2, h3]

    Dmean = [2*r_mean, 2*r_mean, 2*r_mean]
    Dhub = [2*rh1, 2*rh2, 2*rh3]
    Dtip = [2*rt1, 2*rt2, 2*rt3]
    hub_tip = [rh1 / rt1, rh2 / rt2, rh3 / rt3]
    AN2 = [best["AN2_1"], best["AN2_2"], best["AN2_3"]]

    pitch = [chord_s*sc_opt_s, chord_r*sc_opt_r]
    BLADES = [np.ceil(2 * np.pi * r_mean / pitch[0]), np.ceil(2 * np.pi * r_mean / pitch[1])]

    # Station results
    station_rows = [
        ["STATION RESULTS", "UNITS", "1", "2", "3"],

        ["P0", "PA", *[fmt(x) for x in P0]],
        ["P", "PA", *[fmt(x) for x in P]],
        ["T0", "K", *[fmt(x) for x in T0]],
        ["T", "K", *[fmt(x) for x in T]],
        ["RHO", "KG/M3", *[fmt(x) for x in rho]],
        ["C", "M/S", *[fmt(x) for x in V]],
        ["CX", "M/S", *[fmt(x) for x in Vx]],
        ["CTHETA", "M/S", *[fmt(x) for x in Vtheta]],
        ["ALPHA", "DEG", *[fmt(x) for x in alpha]],
        ["MACH", "-", *[fmt(x) for x in Mach]],
        ["W", "M/S", *[fmt(x) for x in Wrel]],
        ["BETA", "DEG", *[fmt(x) for x in beta]],
        ["MREL", "-", *[fmt(x) for x in Mrel]],
        ["P0REL", "PA", *[fmt(x) for x in P0rel]],
        ["T0REL", "K", *[fmt(x) for x in T0rel]],
        ["AREA", "IN2", *[fmt(x*M2_TO_IN2) for x in area]],
        ["HEIGHT", "IN", *[fmt(x*M_TO_IN if x is not None else None) for x in height]],
        ["D HUB", "IN", *[fmt(x*M_TO_IN if x is not None else None) for x in Dhub]],
        ["D MEAN", "IN", *[fmt(x*M_TO_IN) for x in Dmean]],
        ["D TIP", "IN", *[fmt(x*M_TO_IN if x is not None else None) for x in Dtip]],
        ["HUB/TIP", "-", *[fmt(x) for x in hub_tip]],
        ["AN2", "IN2RPM2", *[fmt(x*M2_TO_IN2) for x in AN2]],
    ]

    # Blade row results
    # KO loss outputs: [total, profile, secondary, clearance, trailing edge, shock]
    Ys = sol["Y_s_all"]
    Yr = sol["Y_r_all"]

    blade_rows = [
        ["BLADE ROW RESULTS", "UNITS", "STATOR", "ROTOR"],

        ["H INLET", "IN", "", fmt(h1*M_TO_IN)],
        ["H EXIT", "IN", fmt(h2*M_TO_IN), fmt(h3*M_TO_IN)],

        ["CHORD", "IN", fmt(chord_s*M_TO_IN), fmt(chord_r*M_TO_IN)],
        ["AX CHORD", "IN",
         fmt(chord_s*geom_s["ax_over_c"]*M_TO_IN),
         fmt(chord_r*geom_r["ax_over_c"]*M_TO_IN)],

        ["PITCH", "IN",
         fmt(chord_s*sc_opt_s*M_TO_IN),
         fmt(chord_r*sc_opt_r*M_TO_IN)],

        ["S/C", "-", fmt(sc_opt_s), fmt(sc_opt_r)],

        ["BLADES", "-", fmt(BLADES[0]), fmt(BLADES[1])],

        ["TMAX", "IN",
         fmt(chord_s*geom_s["tmax_over_c"]*M_TO_IN),
         fmt(chord_r*geom_r["tmax_over_c"]*M_TO_IN)],

        ["TIP CLR", "IN", "",
         fmt(geom_r["clearance_over_h"]*h3*M_TO_IN)],

        ["ANG IN", "DEG", "0", fmt(best["beta2"])],
        ["ANG OUT", "DEG", fmt(best["alpha2"]), fmt(-best["beta3"])],

        ["TURNING", "DEG",
         fmt(abs(best["alpha2"])),
         fmt(abs(-best["beta3"] + best["beta2"]))],

        ["XI", "-", "", ""], # IDK WHAT THIS IS OR IF YOU NEED IT ANDREW!

        ["M IN", "-", fmt(Mach[0]), fmt(best["M2R"])],
        ["M OUT", "-", fmt(best["M2"]), fmt(best["M3R"])],

        ["Y PROFILE", "-", fmt(Ys[1]), fmt(Yr[1])],
        ["  SHOCK", "-", fmt(Ys[5]), fmt(Yr[5])],
        ["Y SECOND", "-", fmt(Ys[2]), fmt(Yr[2])],
        ["Y CLEAR", "-", fmt(Ys[3]), fmt(Yr[3])],
        ["Y TE", "-", fmt(Ys[4]), fmt(Yr[4])],
        ["Y TOTAL", "-", fmt(Ys[0]), fmt(Yr[0])],

        ["RPM", "RPM", "0", fmt(N)],
    ]

    # Stage results
    mdot_stator = mdot_core - mdot_cool_r - mdot_cool_s # Inlet stator mass flow, kg/s
    mdot_rotor = mdot_stator + mdot_cool_s # Flow rate through rotor that generates power, kg/s

    U_tip = U_target * rt3 / r_mean

    stage_rows = [
        ["STAGE RESULTS", "UNITS", "VALUE"],

        ["REACTION", "-", fmt(reaction)],
        ["PHI", "-", fmt(phi)],
        ["PSI", "-", fmt(psi)],
        ["ZWEIFEL LOADING STATOR", "-", fmt(lambda_s)],
        ["ZWEIFEL LOADING ROTOR", "-", fmt(lambda_r)],

        ["U", "M/S", fmt(U_target)],
        ["U TIP", "M/S", fmt(U_tip)],

        ["DH0", "J/KG", fmt(W)],
        ["POWER", "KW", fmt(mdot_rotor*W/1000)],

        ["MDOT CORE", "KG/S", fmt(mdot_core)],
        ["MDOT COOL STATOR", "KG/S", fmt(mdot_cool_s)],
        ["MDOT COOL ROTOR", "KG/S", fmt(mdot_cool_r)],
        ["MDOT STATOR", "KG/S", fmt(mdot_stator)],
        ["MDOT ROTOR", "KG/S", fmt(mdot_rotor)],

        ["T01", "K", fmt(T01)],
        ["P01", "PA", fmt(P01)],
        ["P01/P3", "-", fmt(PR)],

        ["ETA TS", "-", fmt(best["eta_ts"])],
        ["ETA TT", "-", fmt(best["eta_tt"])],
    ]

    # Write CSV
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerows(station_rows)
        writer.writerow([])

        writer.writerows(blade_rows)
        writer.writerow([])

        writer.writerows(stage_rows)

    return dict(path=path, reaction=reaction, phi=phi, best=best, sol=sol, psi=psi,
                lambda_s=lambda_s, lambda_r=lambda_r, blades=BLADES, N=N, W=W, rt3=rt3)


def parse_points(text):
    """"0.45, 0.5; 0.6 0.4" -> [(0.45, 0.5), (0.6, 0.4)]  (reaction, phi pairs separated by semicolons)."""
    points = []
    for chunk in text.split(";"):
        nums = [t for t in re.split(r"[,\s]+", chunk.strip().strip("()[]")) if t]
        if not nums:
            continue
        if len(nums) != 2:
            raise ValueError(f"Expected 'reaction, phi' but got '{chunk.strip()}'")
        points.append((float(nums[0]), float(nums[1])))
    return points


# ---------------------------------------------------------------------------------------------
# Click-to-select on the contour figure
# ---------------------------------------------------------------------------------------------
class DesignPointPicker:
    """Attach click-to-select to a figure of reaction-vs-phi contour panels."""

    def __init__(self, fig, axes, Reac, Phi, valid, cfg, points=None, converge=None, minimize_loss=None):
        self.fig, self.axes, self.cfg = fig, list(axes), cfg
        self.converge = CONVERGE_GEOMETRY if converge is None else converge              # switch 1
        self.minimize_loss = MINIMIZE_LOSS if minimize_loss is None else minimize_loss    # switch 2
        self.Reac, self.Phi = Reac.ravel(), Phi.ravel()
        self.valid = np.asarray(valid, dtype=bool).ravel()
        self.reac_span = np.ptp(self.Reac) or 1.0     # used to measure click distance in plot-normalised units
        self.phi_span = np.ptp(self.Phi) or 1.0

        # One hollow red circle per panel marks the selected point
        self.markers = [ax.plot([], [], "o", mfc="none", mec="red", mew=2.2, ms=15, zorder=10)[0] for ax in self.axes]
        self.blade_fig = None
        self.blade_axes = None

        self.extra = []                          # blue crosses for typed-in points

        fig.canvas.mpl_connect("button_press_event", self.on_click)
        fig.suptitle("Click a point on any panel, or type reaction, phi below (e.g. 0.45, 0.50; 0.60, 0.40)", fontsize=11)

        # Text box for typed-in points (exact values, not snapped to the grid)
        self.box = TextBox(fig.add_axes([0.40, 0.012, 0.30, 0.035]), "Reaction, phi:  ", initial="")
        self.box.on_submit(self.on_text)
        print("Design point picker ready: click any panel (zoom/pan tools must be off) or type points in the box.")

        if points:                               # points given up front: drawn when plt.show() opens the windows
            self.select_points(points, show=False)

    # -- event handling ---------------------------------------------------------------------
    def on_click(self, event):
        if event.inaxes not in self.axes or event.button != 1 or event.xdata is None:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)       # ignore clicks used for zoom / pan
        mode = getattr(toolbar, "mode", "")
        if str(getattr(mode, "value", mode)):
            return

        k = int(np.argmin(((self.Reac - event.xdata) / self.reac_span) ** 2 +
                          ((self.Phi - event.ydata) / self.phi_span) ** 2))     # nearest grid point
        reac, phi = self.Reac[k], self.Phi[k]
        if not self.valid[k]:
            print(f"Reaction {reac:.3f}, phi {phi:.3f} has no valid solution - click inside the coloured region.")
            return

        for m in self.markers:
            m.set_data([reac], [phi])
        self.fig.canvas.draw_idle()
        self.select(reac, phi)

    # -- one selected design ----------------------------------------------------------------
    def on_text(self, text):
        try:
            points = parse_points(text)
        except ValueError as e:
            print(e)
            return
        self.select_points(points)

    def select_points(self, points, show=True):
        """Export and draw each (reaction, phi) exactly as given. Several points get a blade window each."""
        for reac, phi in points:
            if not self.select(reac, phi, new_window=len(points) > 1, show=show):
                continue                         # no solution: nothing exported, nothing marked
            for ax in self.axes:
                limits = ax.get_xlim(), ax.get_ylim()
                self.extra += ax.plot([reac], [phi], "x", color="tab:blue", ms=10, mew=2.5, zorder=9)
                ax.set_xlim(limits[0]); ax.set_ylim(limits[1])      # a point outside the sweep must not rescale the map
        self.fig.canvas.draw_idle()

    def select(self, reac, phi, new_window=False, show=True):
        cfg = self.cfg
        path = os.path.join(OUT_DIR, f"design_reac{reac:.3f}_phi{phi:.3f}.csv") if EXPORT_ON_CLICK else None
        print(f"\nSelected reaction {reac:.3f}, phi {phi:.3f}  "
              f"[convergence {'on' if self.converge else 'off'}, loss minimisation {'on' if self.minimize_loss else 'off'}]")

        # The two switches (see the table at the top of this file) pick the routine; the CSV is written to `path`
        # only after the final pass succeeds (with convergence on: only once it has converged)
        if self.minimize_loss:
            res = optimize_geometry(reac, phi, cfg, path, export_design_csv, converge=self.converge,
                                    write_unconverged=WRITE_UNCONVERGED)
        else:
            res = converge_design(reac, phi, cfg, path, export_design_csv, tol=CONVERGE_TOL,
                                  max_iter=CONVERGE_MAX_ITER, relax=CONVERGE_RELAX,
                                  airfoil_points=AIRFOIL_POINTS, write_unconverged=WRITE_UNCONVERGED,
                                  iterate=self.converge)
        if res["info"] is None or res["error"]:
            print(f"  No CSV written: {res['error']}")
            shutil.rmtree(res["tmpdir"], ignore_errors=True)
            return False
        info, csv_path, tmpdir = res["info"], res["csv_path"], res["tmpdir"]
        geoms, airfoil = (res["geom_s"], res["geom_r"]), res["airfoil"]
        if res.get("single_pass"):
            note = "single pass, no convergence loop"
        elif res["converged"]:
            note = f"converged in {res['iterations']} iterations"
        else:
            note = f"NOT CONVERGED after {res['iterations']} iterations"
        if "summary" in res:
            f = res["summary"]["final"]
            note = (f"lowest-loss geometry: Y_s {f['stator']['Y']:.3f}, Y_r {f['rotor']['Y']:.3f}, "
                    f"J {res['summary']['J_final']:.3f} ({note})")

        b = info["best"]
        print(f"  eta_ts {b['eta_ts']:.4f}, eta_tt {b['eta_tt']:.4f}, psi {info['psi']:.3f}, "
              f"Zweifel S/R {info['lambda_s']:.2f}/{info['lambda_r']:.2f}, "
              f"blades S/R {info['blades'][0]:.0f}/{info['blades'][1]:.0f}")
        if path and csv_path == path:
            print(f"  CSV written to {path}")
        elif path:
            print("  No CSV written (not converged).")

        self.show_blades(csv_path, info, new_window=new_window, show=show, geoms=geoms, note=note, airfoil=airfoil)
        shutil.rmtree(tmpdir, ignore_errors=True)
        return True

    # -- blade window -----------------------------------------------------------------------
    def show_blades(self, path, info, new_window=False, show=True, geoms=None, note="", airfoil=None):
        """Draw stator and rotor for one CSV. Clicks reuse one window; typed point lists get their own."""
        design = ad.read_design_csv(path)
        if new_window:
            fig, axes = plt.subplots(1, 2, figsize=(13, 7.5))
            fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.34, wspace=0.18)
        else:
            if self.blade_fig is None or not plt.fignum_exists(self.blade_fig.number):
                self.blade_fig, self.blade_axes = plt.subplots(1, 2, figsize=(13, 7.5))
                self.blade_fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.34, wspace=0.18)
            fig, axes = self.blade_fig, self.blade_axes

        geoms = geoms or (self.cfg["geom_s"], self.cfg["geom_r"])        # ratios the meanline used for this design
        for ax, row, geom in zip(axes, ("stator", "rotor"), geoms):
            ax.clear()
            ax.set_title(row.capitalize())
            ax.set_aspect("equal")
            ax.grid(True)
            ax.set_xlabel("Axial coordinate [in]")
            ax.set_ylabel("Tangential coordinate [in]")

            if airfoil:                                                  # the airfoil the loop / search settled on
                inp = airfoil[row]["inputs"]
            else:                                                        # single-pass preview: default rules
                inp = ad.blade_inputs(design, row, None, le_r_over_c=ad.LE_R_OVER_C)
            try:
                profile, params = ad.airfoil(**inp, **({} if self.minimize_loss else AIRFOIL_POINTS.get(row, {})))
            except (RuntimeError, ValueError) as e:
                ax.text(0.5, 0.5, f"Airfoil failed:\n{e}\nTry a different ax_over_c / h_over_c / s_over_c for this row,\nor tune it by hand in airfoil_designer.py", ha="center", va="center", transform=ax.transAxes)
                print(f"  {row}: airfoil failed ({e})")
                continue

            s = inp["s"]
            for n in (0, 1):                                              # two blades, one pitch apart
                ax.plot(profile["x_S"], profile["y_S"] + n * s, "tab:blue")
                ax.plot(profile["x_P"], profile["y_P"] + n * s, "tab:red")
                ax.plot(profile["x_LE"], profile["y_LE"] + n * s, "tab:purple")
                ax.plot(profile["x_TE"], profile["y_TE"] + n * s, "tab:purple")
            ax.plot([profile["t_S"][0], profile["t_P"][0]], [profile["t_S"][1], profile["t_P"][1]],
                    "tab:green", linestyle="--")                          # throat

            ax.text(0.0, -0.13, self._summary(design, row, inp, params, geom), transform=ax.transAxes,
                    va="top", family="monospace", fontsize=8.5)

        b = info["best"]
        fig.suptitle(f"Reaction {info['reaction']:.3f}, phi {info['phi']:.3f}   |   eta_ts {b['eta_ts']:.3f}, "
                     f"psi {info['psi']:.2f}, Zweifel S/R {info['lambda_s']:.2f}/{info['lambda_r']:.2f}   |   {note}",
                     fontsize=10)
        fig.canvas.draw_idle()
        if show:
            with warnings.catch_warnings():          # non-interactive backends warn that show() does nothing
                warnings.simplefilter("ignore")
                fig.show()

    @staticmethod
    def _summary(design, row, inp, params, geom):
        """Text block: airfoil inputs/results and meanline-assumed vs actual geometric ratios."""
        blade = {k: v[row] for k, v in design["blade"].items()}
        te_over_o = geom["te_over_o"]
        rows = [("t_max/c", blade["TMAX"] / blade["CHORD"], params["t_c"]),
                ("ax/c", blade["AX CHORD"] / blade["CHORD"], params["ax_c"]),
                ("te/o", te_over_o, params["t_o"])]

        lines = [f"Turning {blade['TURNING']:.1f} deg (in {inp['B1']:.1f}, out {inp['B2']:.1f}),  "
                 f"blades {blade['BLADES']:.0f}",
                 f"s {inp['s']:.3f} in, c {inp['c']:.3f} in, stagger {inp['gamma']:.1f} deg",
                 f"Uncovered turning {np.degrees(params['Gam']):.1f} deg, throat {params['o_act']:.4f} in",
                 f"TE thickness {params['te_mm']:.2f} mm" + (" (raised to 1.5 mm minimum)" if params["te_clamped"] else ""),
                 "",
                 f"{'':8s}{'meanline':>10s}{'airfoil':>10s}"]
        for name, assumed, actual in rows:
            flag = "  <<" if abs(actual / assumed - 1) > DIFF_FLAG else ""
            lines.append(f"{name:8s}{assumed:10.3f}{actual:10.3f}{flag}")

        lines.append("")
        if params["t_o"] > TE_OVER_O_MAX:
            lines.append(f"te/o {params['t_o']:.2f} is outside the KO limit of {TE_OVER_O_MAX}")
        if abs(params["t_o"] / te_over_o - 1) > DIFF_FLAG:
            lines.append(f"Feed back: set te_over_o = {params['t_o']:.3f} in the {row} geom")
        return "\n".join(lines)
