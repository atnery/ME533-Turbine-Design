import os
import numpy as np
from multiprocessing import Pool
from functools import partial
from itertools import product

from two_stage_contra import two_stage_contra
from report import print_report, write_csv

# Operating conditions
OPERATING = dict(fluid="air", T01=1850.0, P01=20e5, P0_Pe=4.1, mdot=30.0)  # K, Pa, -, kg/s

# Blade geometry ratios: h/c, tmax/c, ax/c, clr/h, shrouded, t/o
GEOM = (1.5, 0.2, 0.8, 0.01, False, 0.05)

# Validity limits (per blade row)
LIMITS = dict(
    xi=(-0.4, 1.0),          # beta1/alpha2, KO convention
    turning=(40.0, 120.0),   # deg
    exit=(40.0, 75.0),       # deg from axial, extent of the AM charts
    AN2=3.2e7,               # m^2 rpm^2, both rotors
    U_mean=500.0,            # m/s, mean blade speed, both rotors
    hub_tip=(0.7, 0.94),     # all stations
)


def R1_from_static(R1s, psi1):
    """Triangle reaction parameter R1 (the two_stage_contra input) that gives rotor-1 static reaction
    R1s = (h2 - h3) / (h1 - h3). Exact for this meanline with alpha1 = 0:
        rotor static drop  = psi1 * R1 * U1^2
        stator static drop = (1 + psi1/2 - R1)^2 * U1^2 / 2
    so R1s = psi1*R1 / (psi1*R1 + (1 + psi1/2 - R1)^2 / 2), independent of phi1.
    Valid for 0 <= R1s < 1; returns the physical (smaller) root of the quadratic in R1."""
    a = 1 + 0.5 * psi1
    b = a * R1s + psi1 * (1 - R1s)
    return R1s * a**2 / (b + np.sqrt(b**2 - (R1s * a)**2))


def evaluate(x, geom, T01, P01, mdot, P0_Pe, fluid):
    try:
        return two_stage_contra(*x, geom, T01, P01, mdot, P0_Pe, fluid) # x = (phi1, psi1, R1, R2, exit, rpm1)
    except (ValueError, RuntimeError):
        return None


def angles_ok(o):
    """Blade-row angles inside the loss-model validity ranges (needs only the velocity triangles)."""
    xi, turn, ex = LIMITS["xi"], LIMITS["turning"], LIMITS["exit"]
    return (np.all((o["xi"] >= xi[0]) & (o["xi"] <= xi[1]))
            and np.all((o["turning"] >= turn[0]) & (o["turning"] <= turn[1]))
            and np.all((o["exit_deg"] >= ex[0]) & (o["exit_deg"] <= ex[1])))


def limits_ok(o):
    """AN^2, blade-speed and hub/tip limits on a converged design."""
    ht = LIMITS["hub_tip"]
    return (max(o["AN2_r1"], o["AN2_r2"]) <= LIMITS["AN2"]
            and max(abs(o["U1"]), abs(o["U2"])) <= LIMITS["U_mean"]
            and ht[0] <= min(o["hub_tip"]) and max(o["hub_tip"]) <= ht[1])


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__))) # Write outputs next to this script
    # Operating conditions and geometry
    fluid, T01, P01, P0_Pe, mdot = (OPERATING[k] for k in ("fluid", "T01", "P01", "P0_Pe", "mdot"))
    geom = GEOM

    # Two stage contra-rotating sweep
    phi1_range = np.linspace(0.3, 0.9, 5)
    psi1_range = np.linspace(1.0, 3.0, 6)
    R1s_range = np.linspace(0.0, 0.9, 10) # rotor 1 static reaction (h2 - h3) / (h1 - h3)
    R2_range = np.linspace(0.0, 1.0, 11)
    exit_range = np.radians(np.linspace(0, 0, 1))
    rpm1_range = np.linspace(14000, 24000, 6)

    # Static reaction -> triangle R1 for each psi1 (the model's input)
    grid = [(phi1, psi1, R1_from_static(R1s, psi1), R2, ex)
            for phi1, psi1, R1s, R2, ex in product(phi1_range, psi1_range, R1s_range, R2_range, exit_range)]

    # Pre-filter on velocity-triangle angles (no thermodynamics needed; angles do not depend on rpm)
    cands = []
    n_fail = 0
    n_invalid = 0
    for x in grid:
        try:
            ang = two_stage_contra(*x, rpm1_range[0], geom, T01, P01, mdot, P0_Pe, fluid, angles_only=True)
        except (ValueError, ZeroDivisionError):
            n_fail += 1
            continue
        if angles_ok(ang):
            cands.append(x)
        else:
            n_invalid += 1
    print(f"{len(grid)} grid points, {len(cands)} pass angle checks")
    cands = [x + (rpm1,) for x in cands for rpm1 in rpm1_range]

    # Full evaluation in parallel
    with Pool() as pool:
        results = pool.map(partial(evaluate, geom=geom, T01=T01, P01=P01, mdot=mdot,
                                   P0_Pe=P0_Pe, fluid=fluid), cands)

    # Highest total-to-total efficiency among designs inside all limits
    best = None
    for (phi1, psi1, R1, R2, exit_swirl, rpm1), out in zip(cands, results):
        if out is None:
            n_fail += 1
            continue
        eta_tt = out["report"]["stage"]["eta_tt"]
        if not (limits_ok(out) and np.isfinite(eta_tt)):
            n_invalid += 1
            continue
        if best is None or eta_tt > best["eta_tt"]:
            best = dict(out, eta_tt=eta_tt, phi1=phi1, psi1=psi1, R1=R1, R2=R2,
                        exit_deg_swirl=np.degrees(exit_swirl), rpm1=rpm1)

    print(f"Infeasible/failed points: {n_fail}")
    print(f"Outside valid range: {n_invalid}")
    if best is None:
        print("No valid design point found")
        return
    print_report(best["report"])
    write_csv(best["report"], "two_stage_contra.csv")
    print(f"Best eta_tt = {best['eta_tt']:.4f} (eta_ts = {best['eta_ts']:.4f}) at phi1 = {best['phi1']:.3f}, "
          f"psi1 = {best['psi1']:.3f}, R1 static = {best['R1_static']:.2f} (triangle R1 = {best['R1']:.3f}), "
          f"R2 = {best['R2']:.2f}, rpm1 = {best['rpm1']:.0f}")


if __name__ == "__main__":
    main()