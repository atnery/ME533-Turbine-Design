import csv
import math
import sys
from CoolProp.CoolProp import PropsSI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# INputs

design_file = "final_single_stage_turbine_design.csv"
vortex_file = "free_vortex_hub_mid_tip.csv"
if len(sys.argv) > 1:
    design_file = sys.argv[1]
if len(sys.argv) > 2:
    vortex_file = sys.argv[2]

# Rig choices
mdot_rig = 8.0
Tt_rig = 400.0

# Rig air properties
gam_rig = 1.4
R_rig = 287.0

# Facility limits
mdot_hot_max = 4.0
T_hot = 1090.0
T_cold = 288.0
P_supply_max = 55.0e5
p_atm = 101325.0
p_vacuum_min = 10.0e3
Re_min = 3.0e4
Re_max = 4.0e6
ht_min = 0.70
ht_max = 0.94

# Smallest gauze loss coefficient applied at tip
Yg_min = 0.10

# Number of radii for the profiles
n_radii = 11

inch = 0.0254


# Viscosity of air from CoolProp
def viscosity(T, P):
    mu = PropsSI("V", "T", T, "P", P, "Air")
    return mu


# Read meanline CSV

station = {}
rotor = {}
stage = {}
section = ""

f = open(design_file, "r")
reader = csv.reader(f)
for row in reader:
    if len(row) == 0 or row[0].strip() == "":
        continue
    name = row[0].strip()

    if name == "STATION RESULTS":
        section = "station"
        continue
    if name == "BLADE ROW RESULTS":
        section = "row"
        continue
    if name == "STAGE RESULTS":
        section = "stage"
        continue

    if section == "station":
        # Columns are station 1, 2, 3
        values = []
        for j in range(2, 5):
            try:
                values.append(float(row[j]))
            except (ValueError, IndexError):
                values.append(None)
        station[name] = values

    if section == "row":
        # Rotor is the last column
        try:
            rotor[name] = float(row[3])
        except (ValueError, IndexError):
            pass

    if section == "stage":
        try:
            stage[name] = float(row[2])
        except (ValueError, IndexError):
            pass
f.close()

if "RPM" not in rotor:
    print("Could not find RPM in", design_file)
    sys.exit()


# hub, tip radii at stations 2 and 3

r2_hub = 0.0
r2_tip = 0.0
r3_hub = 0.0
r3_tip = 0.0

# Can pull from either meanline or free vortex CSV
use_meanline_radii = False
if "D HUB" in station and "D TIP" in station:
    if station["D HUB"][1] is not None and station["D HUB"][2] is not None:
        use_meanline_radii = True

if use_meanline_radii:
    r2_hub = station["D HUB"][1] / 2.0 * inch
    r2_tip = station["D TIP"][1] / 2.0 * inch
    r3_hub = station["D HUB"][2] / 2.0 * inch
    r3_tip = station["D TIP"][2] / 2.0 * inch
else:
    f = open(vortex_file, "r")
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        if len(row) < 3:
            continue
        st = row[0].strip()
        span_name = row[1].strip()
        r = float(row[2])
        if st == "2" and span_name == "hub":
            r2_hub = r
        if st == "2" and span_name == "tip":
            r2_tip = r
        if st == "3" and span_name == "hub":
            r3_hub = r
        if st == "3" and span_name == "tip":
            r3_tip = r
    f.close()

if r2_hub == 0.0 or r2_tip == 0.0 or r3_hub == 0.0 or r3_tip == 0.0:
    print("Could not find hub/tip radii in", vortex_file)
    sys.exit()


# Get engine values

T0_2 = station["T0"][1]
P0_2 = station["P0"][1]
T2_mid = station["T"][1]
P2_mid = station["P"][1]
Cx = station["CX"][1]
Ctheta2_mid = station["CTHETA"][1]
C2_mid = station["C"][1]
M2_mid = station["MACH"][1]

rho3_eng = station["RHO"][2]
T3_eng = station["T"][2]
P3_eng = station["P"][2]
W3_eng = station["W"][2]
Cx3_eng = station["CX"][2]
M3rel_eng = station["MREL"][2]
P0rel3_eng = station["P0REL"][2]
M2rel_eng = station["MREL"][1]

r_mid = station["D MEAN"][1] / 2.0 * inch
rpm = rotor["RPM"]
omega = rpm * 2.0 * math.pi / 60.0

# Mass flow at the rotor exit and rotor inlet
if "MDOT EXIT" in stage:
    mdot_eng = stage["MDOT EXIT"]
elif "MDOT CORE" in stage:
    mdot_eng = stage["MDOT CORE"]
elif "MDOT STAGE" in stage:
    mdot_eng = stage["MDOT STAGE"]
else:
    print("Could not find the stage mass flow in", design_file)
    sys.exit()

if "MDOT ROTOR" in stage:
    mdot_eng_in = stage["MDOT ROTOR"]
else:
    mdot_eng_in = mdot_eng

mdot_cool_rotor = 0.0
if "MDOT COOL ROTOR" in stage:
    mdot_cool_rotor = stage["MDOT COOL ROTOR"]

rho2_eng = station["RHO"][1]
Cx2_eng = station["CX"][1]
W2_eng = station["W"][1]

chord_eng = rotor["CHORD"] * inch
cx_eng = rotor["AX CHORD"] * inch
pitch_eng = rotor["PITCH"] * inch
tmax_eng = rotor["TMAX"] * inch
clr_eng = rotor["TIP CLR"] * inch
h_in_eng = rotor["H INLET"] * inch
h_ex_eng = rotor["H EXIT"] * inch
n_blades = rotor["BLADES"]

# Rotor loss coefficient without the tip clearance part
Y_total = rotor["Y TOTAL"]
Y_clear = rotor["Y CLEAR"]
Y_rig = Y_total - Y_clear

# Back out the gas properties the meanline code used at station 2
cp = C2_mid**2 / (2.0 * (T0_2 - T2_mid))
n_exp = math.log(P2_mid / P0_2) / math.log(T2_mid / T0_2)
gR = (C2_mid / M2_mid)**2 / T2_mid


# Generate rotor inlet target profiles from free vortex

K = Ctheta2_mid * r_mid

span = []
radius = []
beta = []
mrel = []
p0rel = []

for i in range(n_radii):
    frac = i / (n_radii - 1)
    r = r2_hub + frac * (r2_tip - r2_hub)

    U = omega * r
    Ctheta = K / r
    C = math.sqrt(Cx**2 + Ctheta**2)

    # Static props
    T = T0_2 - C**2 / (2.0 * cp)
    P = P0_2 * (T / T0_2)**n_exp

    # Relative frame
    Wtheta = Ctheta - U
    W = math.sqrt(Cx**2 + Wtheta**2)
    b = math.degrees(math.atan(Wtheta / Cx))
    M_rel = W / math.sqrt(gR * T)
    T0_rel = T + W**2 / (2.0 * cp)
    P0_rel = P * (T0_rel / T)**n_exp

    span.append(frac * 100.0)
    radius.append(r)
    beta.append(b)
    mrel.append(M_rel)
    p0rel.append(P0_rel)

# Midspan relative total pressure
i_mid = (n_radii - 1) // 2
p0rel_mid = p0rel[i_mid]


# Determine scale factor for the rig

# Engine exit Reynolds number
mu3_eng = viscosity(T3_eng, P3_eng)
Re3_eng = rho3_eng * W3_eng * chord_eng / mu3_eng

# Rig exit static temperature at the matched exit Mach number
T3_rig = Tt_rig / (1.0 + (gam_rig - 1.0) / 2.0 * M3rel_eng**2)

# Assume near atmospheric pressure for the rig exit
mu3_rig = viscosity(T3_rig, p_atm)

Re3_rig = Re3_eng
k = (mdot_rig / mdot_eng) * (mu3_eng / mu3_rig) * (Re3_eng / Re3_rig)


# Scale the geometry for the rig based on the scale factor k

r_mid_rig = k * r_mid
r2_hub_rig = k * r2_hub
r2_tip_rig = k * r2_tip
r3_hub_rig = k * r3_hub
r3_tip_rig = k * r3_tip
chord_rig = k * chord_eng
cx_rig = k * cx_eng
pitch_rig = k * pitch_eng
tmax_rig = k * tmax_eng
clr_rig = k * clr_eng
h_in_rig = k * h_in_eng
h_ex_rig = k * h_ex_eng

ht_in = r2_hub / r2_tip
ht_ex = r3_hub / r3_tip
AR_eng = h_in_eng / cx_eng
AR_rig = h_in_rig / cx_rig
sc_eng = pitch_eng / chord_eng
sc_rig = pitch_rig / chord_rig


# Find rig operating conditions

# Exit static pressure from the matched Reynolds number
p3_rig = Re3_rig * mu3_rig / (M3rel_eng * chord_rig) * math.sqrt(R_rig * T3_rig / gam_rig)
rho3_rig = p3_rig / (R_rig * T3_rig)
W3_rig = M3rel_eng * math.sqrt(gam_rig * R_rig * T3_rig)
Pt3_rig = p3_rig * (1.0 + (gam_rig - 1.0) / 2.0 * M3rel_eng**2)**(gam_rig / (gam_rig - 1.0))

# Check: mass flow through the scaled exit annulus
A3_rig = math.pi * (r3_tip_rig**2 - r3_hub_rig**2)
axial_frac = Cx3_eng / W3_eng
mdot_check = rho3_rig * W3_rig * axial_frac * A3_rig

# Rig has no coolant, so the same mass flow passes the rotor inlet and exit need to find mach inlet
A2_rig = math.pi * (r2_tip_rig**2 - r2_hub_rig**2)
axial_frac_in = Cx2_eng / W2_eng
Tt2_rig = Tt_rig

# Rotor inlet total pressure from loss eq
Pt2_mid_rig = Pt3_rig + Y_rig * (Pt3_rig - p3_rig)

# Bisection loop
M_lo = 0.01
M_hi = 1.0
for it in range(100):
    M_try = 0.5 * (M_lo + M_hi)
    flow = A2_rig * axial_frac_in * Pt2_mid_rig / math.sqrt(R_rig * Tt2_rig) * math.sqrt(gam_rig) * M_try
    flow = flow * (1.0 + (gam_rig - 1.0) / 2.0 * M_try**2)**(-(gam_rig + 1.0) / (2.0 * (gam_rig - 1.0)))
    if flow < mdot_rig:
        M_lo = M_try
    else:
        M_hi = M_try
M2_rig_actual = 0.5 * (M_lo + M_hi)

# Rig Pt2
Pt2_rig = []
p2_rig = []
for i in range(n_radii):
    pt = Pt2_mid_rig * p0rel[i] / p0rel_mid
    ps = pt / (1.0 + (gam_rig - 1.0) / 2.0 * mrel[i]**2)**(gam_rig / (gam_rig - 1.0))
    Pt2_rig.append(pt)
    p2_rig.append(ps)

# Gauze inlet total pressure
i_max = 0
for i in range(n_radii):
    if Pt2_rig[i] > Pt2_rig[i_max]:
        i_max = i
Pt1_rig = (Pt2_rig[i_max] - Yg_min * p2_rig[i_max]) / (1.0 - Yg_min)

# Gauze loss coefficient needed at each radius
Yg_needed = []
for i in range(n_radii):
    Yg_needed.append((Pt1_rig - Pt2_rig[i]) / (Pt1_rig - p2_rig[i]))

# Hot and cold line split to reach Tt_rig
mdot_hot = mdot_rig * (Tt_rig - T_cold) / (T_hot - T_cold)
mdot_cold = mdot_rig - mdot_hot



# Output formatted results

print("==================================================")
print(" AMBRA test planning")
print("==================================================")
print("")
print("Gas properties from meanline (station 2):")
print("  cp = %.1f J/kg-K,  gamma/(gamma-1) = %.4f,  gamma*R = %.2f" % (cp, n_exp, gR))
print("")

print("ROTOR INLET TARGET PROFILES (engine relative frame)")
print("  Span[%]  r[mm]    beta[deg]  Mrel    P0rel[kPa]  P0rel/mid")
for i in range(n_radii):
    print("  %6.1f  %7.2f   %7.3f   %.4f   %9.1f   %.4f" % (
        span[i], radius[i] * 1000.0, beta[i], mrel[i], p0rel[i] / 1000.0, p0rel[i] / p0rel_mid))
print("")

print("SCALE FACTOR")
print("  k = %.4f" % k)
print("  mu3 engine = %.3e Pa-s at %.1f K,  mu3 rig = %.3e Pa-s at %.1f K" % (mu3_eng, T3_eng, mu3_rig, T3_rig))
print("  (mdot_rig = %.2f kg/s, Tt_rig = %.1f K, Re3 matched)" % (mdot_rig, Tt_rig))
print("")

print("MATCHED VALUES              Engine        Rig")
print("  Inlet M_rel (mid)         %.4f        %.4f  (from rig mass flow)" % (M2rel_eng, M2_rig_actual))
print("  Exit M_rel                %.4f        %.4f" % (M3rel_eng, M3rel_eng))
print("  Exit Re (chord)           %.3e     %.3e" % (Re3_eng, Re3_rig))
print("  Hub/tip inlet             %.4f        %.4f" % (ht_in, ht_in))
print("  Hub/tip exit              %.4f        %.4f" % (ht_ex, ht_ex))
print("  Aspect ratio h/cx         %.4f        %.4f" % (AR_eng, AR_rig))
print("  Pitch/chord s/c           %.4f        %.4f" % (sc_eng, sc_rig))
print("  Blade count               %d            %d" % (n_blades, n_blades))
print("")

print("SCALED GEOMETRY             Engine [mm]   Rig [mm]")
print("  Mean radius               %8.2f      %8.2f" % (r_mid * 1000, r_mid_rig * 1000))
print("  Hub radius, inlet         %8.2f      %8.2f" % (r2_hub * 1000, r2_hub_rig * 1000))
print("  Tip radius, inlet         %8.2f      %8.2f" % (r2_tip * 1000, r2_tip_rig * 1000))
print("  Hub radius, exit          %8.2f      %8.2f" % (r3_hub * 1000, r3_hub_rig * 1000))
print("  Tip radius, exit          %8.2f      %8.2f" % (r3_tip * 1000, r3_tip_rig * 1000))
print("  Span, inlet               %8.2f      %8.2f" % (h_in_eng * 1000, h_in_rig * 1000))
print("  Span, exit                %8.2f      %8.2f" % (h_ex_eng * 1000, h_ex_rig * 1000))
print("  Chord                     %8.2f      %8.2f" % (chord_eng * 1000, chord_rig * 1000))
print("  Axial chord               %8.2f      %8.2f" % (cx_eng * 1000, cx_rig * 1000))
print("  Pitch                     %8.2f      %8.2f" % (pitch_eng * 1000, pitch_rig * 1000))
print("  Max thickness             %8.2f      %8.2f" % (tmax_eng * 1000, tmax_rig * 1000))
print("  Tip clearance             %8.2f      %8.2f (not in AMBRA)" % (clr_eng * 1000, clr_rig * 1000))
print("")

print("MASS FLOW")
print("  Engine, rotor exit        %.2f kg/s" % mdot_eng)
print("  Engine, rotor inlet       %.2f kg/s" % mdot_eng_in)
print("  Engine, rotor coolant     %.2f kg/s (not in the rig)" % mdot_cool_rotor)
print("  Rig (chosen)              %.2f kg/s" % mdot_rig)
print("  Rig (check, exit annulus) %.2f kg/s" % mdot_check)
print("  Hot line                  %.2f kg/s at %.0f K" % (mdot_hot, T_hot))
print("  Cold line                 %.2f kg/s at %.0f K" % (mdot_cold, T_cold))
print("")

print("RIG OPERATING PARAMETERS")
print("  Inlet total temperature Tt1     %.1f K" % Tt_rig)
print("  Gauze inlet total pressure Pt1  %.1f kPa" % (Pt1_rig / 1000.0))
print("  Rotor inlet Pt2 (mid)           %.1f kPa" % (Pt2_mid_rig / 1000.0))
print("  Rotor exit total pressure Pt3   %.1f kPa" % (Pt3_rig / 1000.0))
print("  Exit static pressure p3         %.1f kPa" % (p3_rig / 1000.0))
print("  Exit static temperature T3      %.1f K" % T3_rig)
print("  Exit density rho3               %.4f kg/m3" % rho3_rig)
print("  Exit relative velocity W3       %.1f m/s" % W3_rig)
print("  Loss used (Y total - Y clear)   %.4f" % Y_rig)
print("")

print("RIG INLET PROFILE AT P2 (what the gauze must produce)")
print("  Span[%]  Pt2[kPa]  p2[kPa]  alpha[deg]  M      Yg needed")
for i in range(n_radii):
    print("  %6.1f  %8.1f  %7.1f   %7.3f   %.4f   %.4f" % (
        span[i], Pt2_rig[i] / 1000.0, p2_rig[i] / 1000.0, beta[i], mrel[i], Yg_needed[i]))
print("")



# Save profiles

out = open("rotor_inlet_targets.csv", "w", newline="")
writer = csv.writer(out)
writer.writerow(["span_pct", "r_eng_m", "r_rig_m", "beta_deg", "Mrel", "P0rel_eng_Pa",
                 "Pt2_rig_Pa", "p2_rig_Pa", "Yg_needed"])
for i in range(n_radii):
    writer.writerow([round(span[i], 1), round(radius[i], 6), round(radius[i] * k, 6),
                     round(beta[i], 4), round(mrel[i], 5), round(p0rel[i], 1),
                     round(Pt2_rig[i], 1), round(p2_rig[i], 1), round(Yg_needed[i], 5)])
out.close()


# Plot the profiles

r_mm = []
p0rel_mpa = []
for i in range(n_radii):
    r_mm.append(radius[i] * 1000.0)
    p0rel_mpa.append(p0rel[i] / 1.0e6)

fig, ax = plt.subplots(1, 3, figsize=(13, 5), sharey=True)

ax[0].plot(p0rel_mpa, r_mm, "o-", color="tab:blue")
ax[0].set_xlabel("P0,rel [MPa]")
ax[0].set_ylabel("Radius [mm]")
ax[0].set_title("Relative total pressure")
ax[0].grid(True)

ax[1].plot(beta, r_mm, "o-", color="tab:red")
ax[1].set_xlabel("Relative flow angle beta [deg]")
ax[1].set_title("Relative flow angle")
ax[1].grid(True)

ax[2].plot(mrel, r_mm, "o-", color="tab:green")
ax[2].set_xlabel("Relative Mach number [-]")
ax[2].set_title("Relative Mach number")
ax[2].grid(True)

# Mark hub and tip
for j in range(3):
    ax[j].axhline(r2_hub * 1000.0, color="gray", linestyle="--", linewidth=0.8)
    ax[j].axhline(r2_tip * 1000.0, color="gray", linestyle="--", linewidth=0.8)

fig.suptitle("Rotor inlet target profiles (station 2, free vortex, RPM = %.0f)" % rpm)
fig.tight_layout()
fig.savefig("rotor_inlet_targets.png", dpi=150)

print("Saved rotor_inlet_targets.png and rotor_inlet_targets.csv")