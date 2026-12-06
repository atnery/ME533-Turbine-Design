# Geometry optimiser: lowest-loss blade geometry for one flow condition
#
# For a chosen (reaction, phi) this searches the blade-geometry knobs the airfoil can realise. Every trial runs the
# meanline <-> airfoil convergence loop (geometry_convergence.py), so the KO losses Y_s and Y_r are always evaluated
# on a self-consistent blade. Objective: W_STATOR*Y_s + (1 - W_STATOR)*Y_r  (50/50 by default).
#
# Knobs, per row:
#   h/c        blade height / chord        (sets chord and blade count; the blade-count cap bounds it from above)
#   dB1        LE wedge angle [deg]        (sets how steeply the suction side leaves the LE, i.e. thickness and hump)
#   dgamma     stagger offset [deg]        (stagger = (B2 - B1)/2 + dgamma; sets ax/c, which the meanline sees)
# Fixed: TE at the minimum thickness (thinner is always lower KO loss), s/c from the angle-based optimum (inside
# single_stage.py), LE radius as a fraction of chord.
#
# KO cannot see surface shape, so it would happily pick thin, flat, humped blades. The limits below keep the
# geometry realistic: blade count, t_max/c window, uncovered turning, and passage widening (a separation proxy).
# A trial that breaks a limit is penalised by how far it breaks it. Everything in SETTINGS is a placeholder to edit.
#
# Called by design_point_picker.py. Writes the CSV (and one airfoil-designer JSON per row) only if the final
# meanline <-> airfoil loop converges.

import math
import os
import shutil
import tempfile

import numpy as np
from scipy.optimize import minimize

import airfoil_designer_2 as ad
from geometry_convergence import converge_design, ROWS

# ---------------------------------------------------------------------------------------------
# SETTINGS (placeholders - edit)
# ---------------------------------------------------------------------------------------------
W_STATOR = 0.5            # objective = W*Y_s + (1-W)*Y_r
N_MAX = 80                # blade-count cap, both rows
HC_MIN, HC_MAX = 0.70, 2.00          # h/c search range (the blade-count cap can lower the upper end)
HC_CAP_MARGIN = 0.99      # stay this fraction below the exact blade-count cap (N is rounded up)
DB1_MAX = 50.0            # widest LE wedge searched [deg] (narrowest is airfoil_designer_2.DB1_MIN)
LE_TANGENT_LIMIT = 80.0   # LE wedge is also limited so B1 + dB1/2 stays below this [deg]
DGAMMA_MAX = 10.0         # stagger offset searched: +/- this many degrees from the arc stagger

TC_MIN, TC_MAX = 0.12, 0.30          # allowed airfoil t_max/c
UNCOV_MAX = 10.0          # allowed uncovered turning [deg]
WIDEN_MAX = 0.05          # allowed passage widening before the throat, as a fraction of the throat width
ZWEIFEL_WINDOW = (0.75, 1.25)        # reported only: s/c is set by the angle rule, so geometry cannot change it

PENALTY = 1.0             # score = Y + PENALTY * (sum of normalised limit violations)

N_GLOBAL = 64             # paired random trials, both rows at once
N_LOCAL = 60              # Nelder-Mead evaluations per row
OPT_TOL, OPT_MAX_ITER = 0.02, 6      # looser convergence while searching
FINAL_TOL = 0.005         # strict convergence for the reported design
SEED = 0


class _Search:
    """Evaluates trial geometries: one meanline <-> airfoil convergence per trial, warm-started from the last one."""

    def __init__(self, reac, phi, cfg, export_fn, workdir, iterate=True):
        self.reac, self.phi, self.cfg, self.export_fn, self.workdir = reac, phi, cfg, export_fn, workdir
        self.iterate = iterate          # False -> every trial is one meanline pass with the assumed ratios
        self.warm = None
        self.n_evals = 0

    def cfg_for(self, theta):
        """cfg with each row's trial h/c."""
        return dict(self.cfg, geom_s=dict(self.cfg["geom_s"], h_over_c=theta["stator"][0]),
                    geom_r=dict(self.cfg["geom_r"], h_over_c=theta["rotor"][0]))

    @staticmethod
    def opts_for(theta):
        """Airfoil settings for each row (theta = (h/c, dB1, dgamma); dB1 None -> the default LE rule)."""
        return {r: dict(stagger="arc", gamma_offset=theta[r][2], dB1=theta[r][1]) for r in ROWS}

    def evaluate(self, theta, tol=OPT_TOL, max_iter=OPT_MAX_ITER):
        """theta = {row: (h/c, dB1, dgamma)} -> (convergence result, {row: score details})."""
        self.n_evals += 1
        res = converge_design(self.reac, self.phi, self.cfg_for(theta), None, self.export_fn, tol=tol,
                              max_iter=max_iter, row_opts=self.opts_for(theta),
                              start_ratios=self.warm if self.iterate else None,
                              verbose=False, workdir=self.workdir, iterate=self.iterate)
        if res["error"] is None and self.iterate:
            keys = ("tmax_over_c", "ax_over_c", "te_over_o")
            self.warm = {"stator": {k: res["geom_s"][k] for k in keys}, "rotor": {k: res["geom_r"][k] for k in keys}}
        return res, {r: score_row(res, r) for r in ROWS}


def score_row(res, row):
    """Loss plus penalties for one row of a converged trial. Lower is better."""
    if res["error"] or res["info"] is None or row not in res["airfoil"]:
        return dict(score=10.0, ok=False, Y=np.nan, note=res["error"] or "no result")
    info, p = res["info"], res["airfoil"][row]["params"]
    Y = info["best"]["Y_s" if row == "stator" else "Y_r"]
    N = info["blades"][0 if row == "stator" else 1]
    tc, unc, wid = p["t_c"], math.degrees(p["Gam"]), ad.passage_widening(p)
    viol = {"blade count": max(0, (N - N_MAX) / N_MAX),
            "t_max/c low": max(0, (TC_MIN - tc) / TC_MIN),
            "t_max/c high": max(0, (tc - TC_MAX) / TC_MAX),
            "uncovered turning": max(0, (unc - UNCOV_MAX) / UNCOV_MAX),
            "passage widening": max(0, (wid - WIDEN_MAX) / WIDEN_MAX)}
    total = sum(viol.values())
    score = Y + PENALTY * total
    if not np.isfinite(score):
        return dict(score=10.0, ok=False, Y=np.nan, note="non-finite loss")
    return dict(score=score, ok=total == 0, Y=Y, N=N, tc=tc, unc=unc, wid=wid, viol=viol)


def _bounds(cfg, res):
    """Search bounds per row from the baseline result: h/c upper end from the blade-count cap, dB1 from the LE tangent."""
    out = {}
    r_in = cfg["r_mean"] * 39.3700787
    for row, key in (("stator", "geom_s"), ("rotor", "geom_r")):
        inp = res["airfoil"][row]["inputs"]
        n_raw = 2 * math.pi * r_in / res["design"]["blade"]["PITCH"][row]          # unrounded blade count at this h/c
        hc0 = cfg[key]["h_over_c"]
        hc_hi = min(HC_MAX, hc0 * N_MAX / n_raw * HC_CAP_MARGIN)                    # N is proportional to h/c
        hc_lo = min(HC_MIN, 0.8 * hc_hi)                                            # the blade-count cap beats HC_MIN
        db_hi = max(ad.DB1_MIN, min(DB1_MAX, 2 * (LE_TANGENT_LIMIT - abs(inp["B1"]))))
        out[row] = (np.array([hc_lo, ad.DB1_MIN, -DGAMMA_MAX]), np.array([hc_hi, db_hi, DGAMMA_MAX]))
    return out


def _to_theta(bounds, row, u):
    lo, hi = bounds[row]
    x = lo + np.clip(u, 0, 1) * (hi - lo)
    return (float(x[0]), float(x[1]), float(x[2]))


def _latin_hypercube(rng, n, d):
    cut = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        cut[:, j] = rng.permutation(cut[:, j])
    return cut


def optimize_geometry(reac, phi, cfg, final_path, export_fn, verbose=True, write_unconverged=False, converge=True):
    """Find the blade geometry with the lowest W*Y_s + (1-W)*Y_r for this flow condition.

    Same arguments and result keys as geometry_convergence.converge_design (so the picker can use either), plus
    result["summary"] with the baseline-vs-optimised numbers, result["n_evals"], and the written file names.

    converge=False: every trial (and the final design) is a single meanline pass that keeps your assumed ratios, so
    Y responds to h/c only; the LE wedge and stagger are then chosen by the limits alone. The CSV is written after
    the final pass.
    """
    workdir = tempfile.mkdtemp(prefix="optimize_")
    S = _Search(reac, phi, cfg, export_fn, workdir, iterate=converge)
    log = print if verbose else (lambda *a, **k: None)
    J = lambda sc: W_STATOR * sc["stator"]["Y"] + (1 - W_STATOR) * sc["rotor"]["Y"]

    # ---- 1. Baseline: the starting h/c from cfg, default LE wedge, arc stagger --------------------------------
    base_theta = {"stator": (cfg["geom_s"]["h_over_c"], None, 0.0), "rotor": (cfg["geom_r"]["h_over_c"], None, 0.0)}
    res0, sc0 = S.evaluate(base_theta, tol=FINAL_TOL, max_iter=15)
    if res0["error"]:
        res0["tmpdir"] = workdir
        return res0
    bounds = _bounds(cfg, res0)
    u0 = {}
    for row in ROWS:
        lo, hi = bounds[row]
        x = np.array([base_theta[row][0], res0["airfoil"][row]["inputs"]["dB1"], 0.0])
        u0[row] = np.clip((x - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)
    best = {row: dict(u=u0[row], sc=sc0[row]) for row in ROWS}
    log(f"  Baseline (h/c {base_theta['stator'][0]:.2f}/{base_theta['rotor'][0]:.2f}, default wedge, arc stagger): "
        f"Y_s {sc0['stator']['Y']:.4f}, Y_r {sc0['rotor']['Y']:.4f}")
    log(f"  Searching: {N_GLOBAL} paired trials, then {N_LOCAL} refinements per row ...")

    # ---- 2. Global stage: paired random trials (stator trial i and rotor trial i evaluated together) ----------
    rng = np.random.default_rng(SEED)
    U = {row: _latin_hypercube(rng, N_GLOBAL, 3) for row in ROWS}
    for i in range(N_GLOBAL):
        _, sc = S.evaluate({row: _to_theta(bounds, row, U[row][i]) for row in ROWS})
        for row in ROWS:
            if sc[row]["score"] < best[row]["sc"]["score"]:
                best[row] = dict(u=U[row][i], sc=sc[row])

    # ---- 3. Local stage: Nelder-Mead on each row, the other row held at its best -------------------------------
    for row in ROWS:
        other = [r for r in ROWS if r != row][0]
        other_theta = _to_theta(bounds, other, best[other]["u"])

        def f(u, row=row, other=other, other_theta=other_theta):
            _, sc = S.evaluate({row: _to_theta(bounds, row, u), other: other_theta})
            return sc[row]["score"]

        x0 = best[row]["u"]
        simplex = np.vstack([x0] + [np.clip(x0 + 0.12 * np.eye(3)[j] * (1 if x0[j] < 0.88 else -1), 0, 1) for j in range(3)])
        out = minimize(f, x0, method="Nelder-Mead",
                       options=dict(maxfev=N_LOCAL, initial_simplex=simplex, xatol=1e-3, fatol=1e-6))
        u_new = np.clip(out.x, 0, 1)
        _, sc = S.evaluate({row: _to_theta(bounds, row, u_new), other: other_theta})
        if sc[row]["score"] < best[row]["sc"]["score"]:
            best[row] = dict(u=u_new, sc=sc[row])

    # ---- 4. Final: strict convergence at the best geometry; CSV only if it converges ----------------------------
    theta = {row: _to_theta(bounds, row, best[row]["u"]) for row in ROWS}
    res = converge_design(reac, phi, S.cfg_for(theta), final_path, export_fn, tol=FINAL_TOL, max_iter=15,
                          row_opts=S.opts_for(theta), start_ratios=S.warm, verbose=verbose, workdir=workdir,
                          write_unconverged=write_unconverged, iterate=converge)
    res["n_evals"] = S.n_evals
    res["convergence_on"] = converge
    res["theta"] = theta
    res["bounds"] = {row: (bounds[row][0].tolist(), bounds[row][1].tolist()) for row in ROWS}
    if res["error"]:
        return res
    sc_final = {row: score_row(res, row) for row in ROWS}
    res["summary"] = dict(baseline=sc0, final=sc_final, J_baseline=J(sc0), J_final=J(sc_final))

    # Airfoil designer files (inputs the interactive designer's File/Load box reads)
    written = []
    if res["csv_path"] == final_path and final_path:
        for row in ROWS:
            path = final_path.replace(".csv", f"_{row}_airfoil.json")
            ad.save_designer_json(path, res["airfoil"][row]["inputs"], res["airfoil"][row]["params"])
            written.append(path)
    res["airfoil_files"] = written

    if verbose:
        _report(res, theta, bounds, best, sc0, sc_final, J, written)
        if not converge:
            print("  Convergence is off: losses used your assumed t_max/c, ax/c and te/o, so Y only responds to h/c here; "
                  "LE wedge and stagger were set by the limits alone.")
    return res


def _report(res, theta, bounds, best, sc0, sc_final, J, written):
    """Console summary: baseline vs optimised losses, chosen geometry, limits that are active or broken."""
    info = res["info"]
    print(f"\n  Optimised in {res['n_evals']} trials  (objective {W_STATOR:.0%} Y_s + {1 - W_STATOR:.0%} Y_r)")
    print(f"    {'':14s}{'baseline':>10s}{'optimised':>11s}")
    print(f"    {'Y stator':14s}{sc0['stator']['Y']:10.4f}{sc_final['stator']['Y']:11.4f}")
    print(f"    {'Y rotor':14s}{sc0['rotor']['Y']:10.4f}{sc_final['rotor']['Y']:11.4f}")
    print(f"    {'objective J':14s}{J(sc0):10.4f}{J(sc_final):11.4f}")
    print(f"    eta_ts {info['best']['eta_ts']:.4f}, eta_tt {info['best']['eta_tt']:.4f}")
    for row in ROWS:
        a = res["airfoil"][row]
        hc, dB1, dg = theta[row]
        sc = sc_final[row]
        print(f"  {row.capitalize():7s}: h/c {hc:.3f}, LE wedge {dB1:.1f} deg, stagger {a['inputs']['gamma']:.1f} deg "
              f"(arc {dg:+.1f}) | blades {sc.get('N', float('nan')):.0f}, t/c {sc.get('tc', float('nan')):.3f}, "
              f"ax/c {a['params']['ax_c']:.3f}, te/o {a['params']['t_o']:.3f}, uncovered {sc.get('unc', float('nan')):.1f} deg, "
              f"widening {sc.get('wid', float('nan')):.3f}")
        names = ("h/c", "LE wedge", "stagger offset")
        lo, hi = bounds[row]
        at = [f"{n} at {'upper' if best[row]['u'][k] > 0.98 else 'lower'} bound" for k, n in enumerate(names)
              if best[row]["u"][k] > 0.98 or best[row]["u"][k] < 0.02]
        if at:
            print(f"           active search bounds: {', '.join(at)}")
        if best[row]["u"][0] < 0.02:
            note = ("the blade-count cap needs a longer chord than HC_MIN" if hi[0] < HC_MIN else
                    "loss is still falling with a longer chord, so the result is set by HC_MIN (your chord / axial-length limit)")
            print(f"           NOTE: h/c is at its lower bound ({lo[0]:.2f}): {note}")
        broken = {k: v for k, v in sc.get("viol", {}).items() if v > 0}
        if broken:
            print(f"           LIMITS BROKEN: {', '.join(f'{k} (+{v:.0%})' for k, v in broken.items())}")
    lam = (info["lambda_s"], info["lambda_r"])
    for name, z in zip(("stator", "rotor"), lam):
        if not ZWEIFEL_WINDOW[0] <= z <= ZWEIFEL_WINDOW[1]:
            print(f"  Note: {name} Zweifel {z:.2f} is outside {ZWEIFEL_WINDOW}; geometry cannot change it "
                  f"(s/c follows the angle rule) - pick a different flow condition.")
    for w in written:
        print(f"  Airfoil designer file: {w}")