import numpy as np

CSV_FILE = "final_single_stage_turbine_design.csv"
OUT_FILE = "free_vortex_hub_mid_tip.csv"
IN = 0.0254  # in to m

# Read meanline CSV
station = {}
blade = {}
section = ""
f = open(CSV_FILE)
for line in f:
    parts = line.strip().split(",")
    if len(parts) < 2:
        continue
    if parts[0] == "STATION RESULTS" or parts[0] == "BLADE ROW RESULTS" or parts[0] == "STAGE RESULTS":
        section = parts[0]
        continue
    label = parts[0].strip()
    vals = []
    for p in parts[2:]:
        if p == "":
            vals.append(None)
        else:
            vals.append(float(p))
    if section == "STATION RESULTS":
        station[label] = vals
    elif section == "BLADE ROW RESULTS":
        blade[label] = vals
f.close()

omega = blade["RPM"][1] * 2 * np.pi / 60
names = ["hub", "mid", "tip"]

# Free vortex at each station r*Ct = k (hub, mean, tip)
results = []
for k in range(3):
    r_mean = station["D MEAN"][k] / 2 * IN
    T0 = station["T0"][k]
    T_m = station["T"][k]
    P0 = station["P0"][k]
    P_m = station["P"][k]
    C_m = station["C"][k]
    Cx = station["CX"][k]
    Ct_m = station["CTHETA"][k]

    # Calculate gamma. Assume constant across radial span
    g = np.log(P0 / P_m) / np.log(T0 / T_m)  # exponent in isentropic eq
    gamma = g / (g - 1)
    cp = C_m**2 / (2 * (T0 - T_m))
    R = P_m / (station["RHO"][k] * T_m)

    if station["D HUB"][k] is None:
        # Station 1 radii (not included in meanline csv sometimes for some reason...cmon Rugved)
        h = station["AREA"][k] * IN**2 / (2 * np.pi * r_mean) 
        r_hub = r_mean - h / 2
        r_tip = r_mean + h / 2
    else:
        r_hub = station["D HUB"][k] / 2 * IN
        r_tip = station["D TIP"][k] / 2 * IN
    radii = [r_hub, r_mean, r_tip]

    if k == 0:
        w = 0.0  # stator inlet: no blade speed
    else:
        w = omega  # rotor inlet (2) and exit (3) seen in the rotor frame

    for j in range(3):
        r = radii[j]
        Ct = Ct_m * r_mean / r
        C = np.sqrt(Cx**2 + Ct**2)
        alpha = np.degrees(np.arctan(Ct / Cx))
        U = w * r
        Wt = Ct - U
        W = np.sqrt(Cx**2 + Wt**2)
        beta = np.degrees(np.arctan(Wt / Cx))
        T = T0 - C**2 / (2 * cp)
        
        P = P0 * (T / T0) ** (gamma / (gamma - 1))
        rho = P / (R * T)
        a = np.sqrt(gamma * R * T)
        M = C / a
        Mrel = W / a
        P0rel = P * (1 + (gamma - 1) / 2 * Mrel**2) ** (gamma / (gamma - 1))
        results.append([k + 1, names[j], r, U, Cx, Ct, C, alpha, Wt, W, beta, T, P, P0rel, rho, M, Mrel])

# Rotor work and reaction checks at hub, mid, tip
U2 = []
Ct2 = []
Ct3 = []
for row in results:
    if row[0] == 2:
        U2.append(row[3])
        Ct2.append(row[5])
    if row[0] == 3:
        Ct3.append(row[5])

# Print
header = ["ST", "SPAN", "r[m]", "U", "Cx", "Ct", "C", "alpha", "Wt", "W", "beta", "T[K]", "P[kPa]", "P0rel[kPa]", "rho[kg/m^3]", "M", "Mrel"]
print("%3s %4s %7s %7s %7s %8s %7s %7s %8s %7s %7s %7s %8s %8s %7s %6s %6s" % tuple(header))
for row in results:
    print("%3d %4s %7.4f %7.1f %7.1f %8.1f %7.1f %7.2f %8.1f %7.1f %7.2f %7.1f %8.1f %8.1f %7.4f %6.3f %6.3f" % (
        row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9],
        row[10], row[11], row[12] / 1000, row[13], row[14], row[15], row[16]))

print("\nRotor (inlet beta2 -> exit beta3) by span")
for j in range(3):
    b2 = results[3 + j][10]
    b3 = results[6 + j][10]
    work = omega * (results[3 + j][2] * Ct2[j] - results[6 + j][2] * Ct3[j])
    print("%4s  beta2 = %6.2f  beta3 = %7.2f  turning = %6.2f deg  work = %6.1f kJ/kg" % (
        names[j], b2, b3, abs(b2 - b3), work / 1000))

rows = [("STATOR", 0, 1, blade["BLADES"][0]), ("ROTOR", 1, 2, blade["BLADES"][1])]
pitch_rows = []
for row_name, k_in, k_out, N in rows:
    for j in range(3):
        r_in = results[3 * k_in + j][2]
        r_out = results[3 * k_out + j][2]
        r_m = 0.5 * (r_in + r_out)
        s = 2 * np.pi * r_m / N
        pitch_rows.append([row_name, names[j], r_m, s])
        print("%6s %4s  r_m = %.5f m  pitch = %.3f mm" % (row_name, names[j], r_m, s * 1000))

# Write output CSV
f = open(OUT_FILE, "w")
f.write("STATION,SPAN,R [M],U [M/S],CX [M/S],CTHETA [M/S],C [M/S],ALPHA [DEG],WTHETA [M/S],W [M/S],"
        "BETA [DEG],T [K],P [PA],P0REL [PA],rho [kg/m^3],MACH,MREL\n")
for row in results:
    line = str(row[0]) + "," + row[1]
    for v in row[2:]:
        line = line + "," + str(round(v, 5))
    f.write(line + "\n")

f.write("\nROW,SPAN,R_MEAN [M],PITCH [MM]\n")
for row in pitch_rows:
    f.write("%s,%s,%.5f,%.4f\n" % (row[0], row[1], row[2], row[3] * 1000))

f.close()
print("\nWrote " + OUT_FILE)