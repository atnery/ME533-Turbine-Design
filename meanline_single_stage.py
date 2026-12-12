# Meanline Single Stage Analysis

# Author: Rugved Dikay
# Date: 11/24/2026

# Description: For a given blade speed, this script analyzes the velocity triangles of a single stage turbine design 
#              and produces an output CSV file with relevant information

### Imports

import numpy as np
from single_stage_u3 import single_stage_turbine, DEFAULT_GEOM_STATOR, DEFAULT_GEOM_ROTOR, DEFAULT_LOSSES, AN2_MAX_DEFAULT
import matplotlib.pyplot as plt
from design_point_picker import DesignPointPicker

### Chosen Design Point & Boundary Conditions

# Boundaries
mdot_core = 30 # Core engine mdot, kg/s
mdot_cool_s = 1.347 # Cooling mdot for stator, kg/s
mdot_cool_r = 0.851 # Cooling mdot for rotor, kg/s
P01 = 20*(10**5) # Inlet stag. pressure, Pa
T01 = 1850 # Inlet stag. temperature, K
r_mean = 0.28 # Arbritaraily chosen value (will change this to approach more reasonable design)
PR = 4.1                                        # P01/P3 (held fixed)
AN2_LIMIT = 3.2e7                               # structural limit on A*N^2 [m^2 rpm^2], applied at stations 1, 2 and 3
T3_min = T01 / (PR**(0.3/1.3)) # Minimum possible exit temperature (isentropic expansion to P3 = P01/PR)

# Target Speed
U_target = 500 # Target blade rotational speed, m/s

### Computations

# Sweep ranges
reac_vec = np.linspace(0.45, 0.7, 30) # Range of reaction values to sweep over
phi_vec = np.linspace(0.6, 0.8, 11) # Range of stator flow coefficient values to sweep over

# Generate all design point combinations
Reac, Phi = np.meshgrid(reac_vec, phi_vec)

# Number of design points
n_points = Reac.size

# Store numerical outputs (exclude final sol dictionary)
output_names = [
    "T03", "P03", "eta_tt", "eta_ts", "W",
    "A1", "A2", "A3", "h1", "h2", "h3",
    "Y_s", "Y_r", "alpha2", "beta2", "beta3",
    "M2", "M2R", "M3", "M3R",
    "P2", "T2", "T3", "P02", "T02", 
    "T02R", "T03R", "P02R", "P03R", 
    "alpha3",
    "N_rpm", "U_rotor",
    "r_hub1", "r_tip1",
    "r_hub2", "r_tip2",
    "r_hub3", "r_tip3",
    "AN2_1", "AN2_2", "AN2_3", 
    "sc_opt_s", "sc_opt_r", "psi", 
    "lambda_s","lambda_r"
]

# Preallocate storage
results = np.full((n_points, len(output_names)), np.nan)

# Store full solution dictionaries separately
solutions = []

# Store corresponding design inputs
design_points = np.column_stack((Reac.ravel(), Phi.ravel()))

# Run sweep for all design points
for k, (reac, phi) in enumerate(design_points):

    output = single_stage_turbine(
        T01, P01, P01/PR,
        mdot_core, mdot_cool_s, mdot_cool_r,
        reac, r_mean, U_target,
        geom_s=DEFAULT_GEOM_STATOR,
        geom_r=DEFAULT_GEOM_ROTOR,
        loss_select=DEFAULT_LOSSES,
        phi=phi,
        debug=False,
        AN2_max=AN2_LIMIT
    ) # Output vector from single_stage_turbine function, includes final sol dictionary as last element

    # Store numerical outputs (exclude final sol dictionary)
    results[k, :] = output[:-1]

    # Store full solution dictionary
    solutions.append(output[-1])

# Convert results into a dictionary for easier access
results_dict = {
    name: results[:, i]
    for i, name in enumerate(output_names)
}

# Add design inputs
results_dict["reaction"] = design_points[:, 0]
results_dict["phi"] = design_points[:, 1]

print(f"Completed {n_points} design points.")
print(f"Solved designs (incl. AN^2-violating): {np.sum(np.isfinite(results[:, 0]))}")
print(f"No-solution designs: {np.sum(~np.isfinite(results[:, 0]))}")

# Classify the points. Designs that violate the A*N^2 limit are still computed (single_stage_turbine only flags them),
# so: physics failure = no solution (NaN); AN2 violation = solved, but A*N^2 > limit at station 1, 2 or 3.
valid_flat = np.isfinite(results[:, 0])                                   # solved (physics OK)
AN2_all = np.column_stack([results_dict["AN2_1"], results_dict["AN2_2"], results_dict["AN2_3"]])
an2_only = valid_flat & (np.nanmax(np.where(np.isfinite(AN2_all), AN2_all, -np.inf), axis=1) > AN2_LIMIT)
physics_fail = ~valid_flat
feasible_flat = valid_flat & ~an2_only                                    # physics OK and within the A*N^2 limit
print(f"  Infeasible due to AN^2 limit: {an2_only.sum()}   Infeasible due to physics: {physics_fail.sum()}")

# Efficiency Contour Plots

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def _dilate(mask):
    """Grow a boolean grid by one cell in every direction (so the shading reaches the edge of the contours)."""
    p = np.pad(mask, 1)
    out = np.zeros_like(mask)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            out |= p[1 + di:1 + di + mask.shape[0], 1 + dj:1 + dj + mask.shape[1]]
    return out

def outline_an2(ax):
    """Dashed light-purple line around the region that violates the A*N^2 limit (its values stay visible inside)."""
    an2 = an2_only.reshape(Reac.shape)
    if an2.any():
        ax.contour(Reac, Phi, an2.astype(float), levels=[0.5],
                   colors=AN2_COLOR, linestyles="--", linewidths=2.0, zorder=5)

def shade_infeasible(ax):
    """Red fill = infeasible for physics reasons (no solution, choked, ...).
    Dashed light-purple outline = region that is only infeasible because of the A*N^2 limit
    (the stage itself works there, the structural limit rules it out). Feasible points are left clear."""
    phys = physics_fail.reshape(Reac.shape)
    an2 = an2_only.reshape(Reac.shape)

    # Physics: red fill, dilated one cell so it reaches the edge of the efficiency contours
    cat = np.full(Reac.shape, np.nan)
    cat[_dilate(phys)] = 0
    cat[phys] = 0
    ax.pcolormesh(Reac, Phi, np.ma.masked_invalid(cat),
                  cmap=ListedColormap(["lightcoral"]), vmin=0, vmax=1,
                  shading="nearest", zorder=0)

    outline_an2(ax)

    ax.set_xlim(reac_vec.min(), reac_vec.max())
    ax.set_ylim(phi_vec.min(), phi_vec.max())

AN2_COLOR = "#a98bd9"   # light purple
infeasible_legend = [Patch(fc="lightcoral", ec="k", label="Infeasible: physics"),
                     Line2D([0], [0], color=AN2_COLOR, ls="--", lw=2.0, label="Violates $A N^2$ limit (inside dashed line)")]

eta_tt = results_dict["eta_tt"]
eta_ts = results_dict["eta_ts"]

# Reshape results back into the meshgrid dimensions
ETA_TT = eta_tt.reshape(Reac.shape)
ETA_TS = eta_ts.reshape(Reac.shape)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

shade_infeasible(ax[0])
shade_infeasible(ax[1])

# Total-to-total efficiency
c1 = ax[0].contourf(
    Reac, Phi, ETA_TT,
    levels=20,
    cmap="viridis"
)
fig.colorbar(c1, ax=ax[0], label="Total-to-Total Efficiency")

ax[0].set_title("Total-to-Total Efficiency")
ax[0].set_xlabel("Degree of Reaction")
ax[0].set_ylabel("Flow Coefficient ($V_x/U$)")

# Total-to-static efficiency
c2 = ax[1].contourf(
    Reac, Phi, ETA_TS,
    levels=20,
    cmap="viridis"
)
fig.colorbar(c2, ax=ax[1], label="Total-to-Static Efficiency")

ax[1].set_title("Total-to-Static Efficiency")
ax[1].set_xlabel("Degree of Reaction")
ax[1].set_ylabel("Flow Coefficient ($V_x/U$)")

fig.legend(handles=infeasible_legend, loc="lower center", ncol=2, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.show()

valid = feasible_flat.reshape(Reac.shape)   # physics OK AND within the A*N^2 limit

fig, ax = plt.subplots(figsize=(7, 5))

c = ax.contourf(
    Reac, Phi, valid.astype(int),
    levels=[-0.5, 0.5, 1.5],
    colors=["lightcoral", "lightgreen"]
)

ax.set_title("Feasible Design Space")
ax.set_xlabel("Degree of Reaction")
ax.set_ylabel("Flow Coefficient ($V_x/U$)")

plt.tight_layout()
plt.show()

import csv
from CoolProp.CoolProp import PropsSI

# Finding Optimal Point and Exporting to CSV

valid = feasible_flat # Select only feasible designs (solved and within the A*N^2 limit)

if not np.any(valid):
    raise ValueError("No feasible turbine designs found.")

# Select the design point with the highest total-to-static efficiency (or any other metric you prefer)
valid_indices = np.where(valid)[0]
best_idx = valid_indices[np.argmax(results_dict["eta_tt"][valid])] # Comment this out if picking target point

# Uncomment the following lines to select a design point closest to a target point in the design space
# target_point = np.array([0.475, 0.70])
# distances = np.linalg.norm(design_points[valid] - target_point, axis=1)
# best_idx = valid_indices[np.argmin(distances)]

# ---------------------------------------------------------
# Contour plots: Zweifel loading, stage loading and blade count
# ---------------------------------------------------------

# Limits drawn as dashed black contour lines on the maps (edit as needed)
ZWEIFEL_LIMITS = (0.75, 1.25)   # acceptable Zweifel window, both rows
PSI_LIMIT = 2.2                 # maximum stage loading, psi = dh0 / U^2
BLADE_LIMIT = 80                # maximum blade count, both rows

# Blade counts for every design point, computed the same way as the CSV export further down:
# chord = h / (h/c), pitch = chord * (s/c), N = ceil(2*pi*r_mean / pitch)
chord_s_all = results_dict["h2"] / DEFAULT_GEOM_STATOR["h_over_c"]   # stator chord from exit height
chord_r_all = results_dict["h3"] / DEFAULT_GEOM_ROTOR["h_over_c"]    # rotor chord from exit height
blades_s_all = np.ceil(2 * np.pi * r_mean / (chord_s_all * results_dict["sc_opt_s"]))
blades_r_all = np.ceil(2 * np.pi * r_mean / (chord_r_all * results_dict["sc_opt_r"]))

best_reac, best_phi = design_points[best_idx]   # selected design, marked with a star on every map


def contour_panel(ax, values, title, label, limits=(), cmap="viridis"):
    """Filled contour of one quantity over reaction and flow coefficient (infeasible points are blank)."""
    Z = values.reshape(Reac.shape)
    c = ax.contourf(Reac, Phi, Z, levels=20, cmap=cmap)
    fig.colorbar(c, ax=ax, label=label)

    # Dashed lines at the limits (only those that fall inside the plotted data range)
    lines = [v for v in limits if np.nanmin(Z) < v < np.nanmax(Z)]
    if lines:
        cs = ax.contour(Reac, Phi, Z, levels=lines, colors="k", linestyles="--", linewidths=1.3)
        ax.clabel(cs, fmt="%g", fontsize=9)

    outline_an2(ax)
    ax.plot(best_reac, best_phi, "w*", mec="k", ms=14)
    ax.set_title(title)
    ax.set_xlabel("Degree of Reaction")
    ax.set_ylabel("Flow Coefficient ($V_x/U$)")


# ---------------------------------------------------------
# Contour plots: total losses for every meanline condition
# ---------------------------------------------------------
# Y is the KO total pressure-loss coefficient (profile + secondary + clearance + trailing edge, shock included in profile)
# of each row. Each row uses its own reference dynamic pressure, so the two Y values are not added together;
# the stage-level loss is shown as 1 - eta_ts (what the best-point pick is based on).

fig, loss_axes = plt.subplots(1, 3, figsize=(18, 5))

contour_panel(loss_axes[0], results_dict["Y_s"], "Stator Total Loss Coefficient", "$Y_{stator}$ (KO total)",
              cmap="magma_r")
contour_panel(loss_axes[1], results_dict["Y_r"], "Rotor Total Loss Coefficient", "$Y_{rotor}$ (KO total)",
              cmap="magma_r")
contour_panel(loss_axes[2], 1 - results_dict["eta_ts"], "Stage Total-to-Static Loss", r"$1 - \eta_{ts}$",
              cmap="magma_r")

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 3, figsize=(18, 9))

contour_panel(axes[0, 0], results_dict["lambda_s"], "Stator Zweifel Loading", "Zweifel coefficient",
              limits=ZWEIFEL_LIMITS)
contour_panel(axes[0, 1], results_dict["lambda_r"], "Rotor Zweifel Loading", "Zweifel coefficient",
              limits=ZWEIFEL_LIMITS)
contour_panel(axes[0, 2], results_dict["psi"], "Stage Loading", r"$\psi = \Delta h_0 / U^2$",
              limits=(PSI_LIMIT,), cmap="plasma")
contour_panel(axes[1, 0], blades_s_all, "Stator Blade Count", "Number of blades",
              limits=(BLADE_LIMIT,), cmap="cividis")
contour_panel(axes[1, 1], blades_r_all, "Rotor Blade Count", "Number of blades",
              limits=(BLADE_LIMIT,), cmap="cividis")

# Last panel: where every limit above is met at the same time
meets_all = (
    (results_dict["lambda_s"] >= ZWEIFEL_LIMITS[0]) & (results_dict["lambda_s"] <= ZWEIFEL_LIMITS[1]) &
    (results_dict["lambda_r"] >= ZWEIFEL_LIMITS[0]) & (results_dict["lambda_r"] <= ZWEIFEL_LIMITS[1]) &
    (results_dict["psi"] <= PSI_LIMIT) &
    (blades_s_all <= BLADE_LIMIT) & (blades_r_all <= BLADE_LIMIT) &
    feasible_flat
)   # NaN (infeasible) points compare False, so they are excluded automatically
axes[1, 2].contourf(Reac, Phi, meets_all.reshape(Reac.shape).astype(int),
                    levels=[-0.5, 0.5, 1.5], colors=["lightcoral", "lightgreen"])
axes[1, 2].plot(best_reac, best_phi, "k*", ms=14)
axes[1, 2].set_title("Meets Zweifel, Stage Loading and Blade Count Limits")
axes[1, 2].set_xlabel("Degree of Reaction")
axes[1, 2].set_ylabel("Flow Coefficient ($V_x/U$)")

print(f"Points meeting all limits: {int(meets_all.sum())} of {n_points}")

# Inputs the point picker needs to re-run and export any design you click on
design_cfg = dict(
    T01=T01, P01=P01, PR=PR,
    mdot_core=mdot_core, mdot_cool_s=mdot_cool_s, mdot_cool_r=mdot_cool_r,
    r_mean=r_mean, U_target=U_target, AN2_limit=AN2_LIMIT,
    geom_s=DEFAULT_GEOM_STATOR, geom_r=DEFAULT_GEOM_ROTOR, loss_select=DEFAULT_LOSSES,
    output_names=output_names,
)

# Optional: (reaction, phi) points to export and draw as soon as the figure opens (exact values, not grid-snapped).
# You can also click any panel, or type points into the box under the figure at any time.
POINTS_OF_INTEREST = []          # e.g. [(0.45, 0.50), (0.60, 0.40)]

# Geometry options for every point you pick (what each combination does: table at the top of design_point_picker.py)
CONVERGE_GEOMETRY = True         # 1. feed the airfoil's t_max/c, ax/c, te/o back into the meanline until they agree
MINIMIZE_LOSS = False             # 2. search for the lowest-loss blade geometry (KO Y_s and Y_r, 50/50)

plt.tight_layout(rect=(0, 0.05, 1, 0.97))   # leave room for the point entry box (done before the box is added)

# Click any panel (or type a point): runs the meanline <-> airfoil geometry convergence loop and, once converged,
# writes that design's CSV to "single stage design points" and opens its blades
picker = DesignPointPicker(fig, list(axes.ravel()), Reac, Phi, feasible_flat, design_cfg,
                           points=POINTS_OF_INTEREST, converge=CONVERGE_GEOMETRY, minimize_loss=MINIMIZE_LOSS)
plt.show()   # close the figure windows to continue to the best-design export below

# Recover the selected design
best_output = single_stage_turbine(
    T01, P01, P01/PR,
    mdot_core, mdot_cool_s, mdot_cool_r,
    design_points[best_idx, 0], r_mean, U_target,
    geom_s=DEFAULT_GEOM_STATOR,
    geom_r=DEFAULT_GEOM_ROTOR,
    loss_select=DEFAULT_LOSSES,
    phi=design_points[best_idx, 1],
    debug=True,
    AN2_max=AN2_LIMIT
)

# Extract relevant outputs
best = dict(zip(output_names, best_output[:-1]))
sol = best_output[-1]
sc_opt_s = best_output[-6]
sc_opt_r = best_output[-5]
psi = best_output[-4]
lambda_s = best_output[-3]
lambda_r = best_output[-2]

if not sol:
    raise ValueError("Selected design could not be recomputed.")

# ---------------------------------------------------------
# 2. Extract design parameters
# ---------------------------------------------------------

reaction = design_points[best_idx, 0]
phi = design_points[best_idx, 1]

N = best["N_rpm"]
W = best["W"]

h1 = best["h1"]
h2 = best["h2"]
h3 = best["h3"]

A1 = best["A1"]
A2 = best["A2"]
A3 = best["A3"]

# Radii (m)
rh1 = best["r_hub1"]
rt1 = best["r_tip1"]
rh2 = best["r_hub2"]
rt2 = best["r_tip2"]
rh3 = best["r_hub3"]
rt3 = best["r_tip3"]

# Geometry conversions
M_TO_IN = 39.3700787
M2_TO_IN2 = M_TO_IN**2

# Blade geometry
geom_s = DEFAULT_GEOM_STATOR
geom_r = DEFAULT_GEOM_ROTOR

# Computes chord based on blade height and h/c ratio
chord_s = h2 / geom_s["h_over_c"]
chord_r = h3 / geom_r["h_over_c"]

# ---------------------------------------------------------
# 3. Calculate station properties
# ---------------------------------------------------------

# Static temperatures and pressures
T = [sol["T1"], sol["T2"], sol["T3"]]
P = [sol["P1"], sol["P2"], P01 / PR]

# Total temperatures and pressures
T0 = [T01, sol["T02"], best["T03"]]
P0 = [P01, sol["P02"], best["P03"]]

# Density and speed of sound
rho = [
    PropsSI("D", "T", T[i], "P", P[i], "Air")
    for i in range(3)
]

a = [
    PropsSI("A", "T", T[i], "P", P[i], "Air")
    for i in range(3)
]

# Absolute velocity
V1 = sol["V1"]
V2 = best["M2"] * a[1]
V3 = best["M3"] * a[2]

V = [V1, V2, V3]

# Axial velocity (varies through stage)
Vx = [V1, V2*np.cos(np.radians(best["alpha2"])), V3*np.cos(np.radians(best["alpha3"]))]

# Tangential velocity
Vtheta = [
    0.0,
    V2 * np.sin(np.radians(best["alpha2"])),
    V3 * np.sin(np.radians(best["alpha3"]))
]

# Absolute flow angles
alpha = [0.0, best["alpha2"], best["alpha3"]]

# Mach numbers
Mach = [V[i] / a[i] for i in range(3)]

# Relative velocity and angles
Wrel = [
    V[0],
    best["M2R"] * a[1],
    best["M3R"] * a[2]
]

beta = [
    0,
    best["beta2"],
    best["beta3"]
]

Mrel = [Mach[0], best["M2R"], best["M3R"]]

# Relative total conditions
P0rel = [P01, sol["P02R"], sol["P03R"]]
T0rel = [T01, sol["T02R"], sol["T03R"]]

# Annulus areas
area = [A1, A2, A3]

# Blade heights
height = [h1, h2, h3]

# Mean, hub and tip diameters
Dmean = [2*(rh1 + rt1)/2, 2*(rh2 + rt2)/2, 2*(rh3 + rt3)/2]

Dhub = [
    2*rh1,
    2*rh2,
    2*rh3
]

Dtip = [
    2*rt1,
    2*rt2,
    2*rt3
]

hub_tip = [
    rh1 / rt1,
    rh2 / rt2,
    rh3 / rt3
]

AN2 = [best["AN2_1"], best["AN2_2"], best["AN2_3"]]

pitch = [chord_s*sc_opt_s,chord_r*sc_opt_r]
BLADES = [np.ceil(2 * np.pi * r_mean / pitch[0]), np.ceil(2 * np.pi * r_mean / pitch[1])]



# ---------------------------------------------------------
# 4. Helper for formatting CSV values
# ---------------------------------------------------------

def fmt(x):
    if x is None:
        return ""
    if not np.isfinite(x):
        return ""
    return f"{x:.6g}"


# ---------------------------------------------------------
# 5. Create station results
# ---------------------------------------------------------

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

# ---------------------------------------------------------
# 6. Create blade row results
# ---------------------------------------------------------

# KO loss outputs:
# [total, profile, secondary, clearance, trailing edge, shock]

Ys = sol["Y_s_all"]
Yr = sol["Y_r_all"]

# Stator and rotor values
blade_rows = [
    ["BLADE ROW RESULTS", "UNITS", "STATOR", "ROTOR"],

    ["H INLET", "IN", fmt(h1*M_TO_IN), fmt(h2*M_TO_IN)],   # rotor inlet height = stator exit height h2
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

    ["RPM", "RPM", fmt(N), fmt(N)],
]

# ---------------------------------------------------------
# 7. Create stage results
# ---------------------------------------------------------

mdot_stator_inlet = mdot_core
mdot_stator_exit = mdot_core + mdot_cool_s
mdot_rotor_exit = mdot_core + mdot_cool_s + mdot_cool_r

stage_rows = [
    ["STAGE RESULTS", "UNITS", "VALUE"],

    ["REACTION", "-", fmt(reaction)],
    ["PHI", "-", fmt(phi),fmt(Vx[2]/sol["U_rotor"])],
    ["PSI", "-", fmt(psi)],
    ["ZWEIFEL LOADING STATOR", "-", fmt(lambda_s)],
    ["ZWEIFEL LOADING ROTOR", "-", fmt(lambda_r)],

    ["U", "M/S", fmt(U_target), fmt(sol["U_rotor"])],

    ["DH0", "J/KG", fmt(W)],
    ["POWER", "KW", fmt(mdot_stator_exit*W/1000)],

    ["MDOT CORE", "KG/S", fmt(mdot_core)],
    ["MDOT COOL STATOR", "KG/S", fmt(mdot_cool_s)],
    ["MDOT COOL ROTOR", "KG/S", fmt(mdot_cool_r)],
    ["MDOT STATOR", "KG/S", fmt(mdot_stator_inlet)],
    ["MDOT ROTOR", "KG/S", fmt(mdot_stator_exit)],
    ["MDOT EXIT", "KG/S", fmt(mdot_rotor_exit)],

    ["T01", "K", fmt(T01)],
    ["P01", "PA", fmt(P01)],
    ["P01/P3", "-", fmt(PR)],

    ["ETA TS", "-", fmt(best["eta_ts"])],
    ["ETA TT", "-", fmt(best["eta_tt"])],
]

# ---------------------------------------------------------
# 8. Write CSV
# ---------------------------------------------------------

filename = "best_single_stage_turbine_design.csv"

with open(filename, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerows(station_rows)
    writer.writerow([])

    writer.writerows(blade_rows)
    writer.writerow([])

    writer.writerows(stage_rows)

print(f"\nBest design exported to: {filename}")
print(f"Reaction: {reaction:.4f}")
print(f"Flow coefficient: {phi:.4f}")
print(f"Total-to-static efficiency: {best['eta_ts']:.4f}")
print(f"Total-to-total efficiency: {best['eta_tt']:.4f}")