"""Headless replication demo for SPD-Geometric-Calibration (RA-L 2022).

Steps (see the Dockerfile header):
  1. Fig. 9: regenerate data/evaluation/plane_reconstruction.csv from the raw
     real-world trials (GEN_DATA=True on a temporary copy) and compare it with
     the bundled CSV and with the claims in Sec. VI-B of the paper.
  2. Table II: cross-validated precision of the solved sensor poses.
  3. Fig. 7: simulated noise sweep with DEMO_SIM_SAMPLES samples per level.

Prints "[demo] RESULT: PASS" or "[demo] RESULT: FAIL" and exits 0 or 1.
Pass criterion (fixed before the first run):
  - all 16 recomputed calibrated-pose ("Solution") residuals equal the bundled
    ones within 0.01 mm;
  - all 8 VL53L3CX Solution residuals < 2 mm (paper, Sec. VI-B);
  - VL53L3CX perturbed poses that beat the calibrated pose <= 2 % (paper: 2 of
    600, bundled CSV: 3 of 400).
Table II and Fig. 7 numbers are printed for comparison but are not part of
the pass criterion.
"""
import itertools
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.environ.get("SPD_REPO", "/opt/spd")
SEED = int(os.environ.get("DEMO_SEED", "0"))
SIM_SAMPLES = int(os.environ.get("DEMO_SIM_SAMPLES", "20"))
OUT = os.environ.get("DEMO_OUT", "")
HERE = os.path.dirname(os.path.abspath(__file__))

# Table II of the paper: average deviation of solved poses (position, orientation)
PAPER_TABLE2 = {"VL53L3CX": (3.18, 0.61), "VL6180X": (7.29, 2.01)}


def log(msg):
    print("[demo] " + msg, flush=True)


def patch_copy(work, script, replacements):
    """Rewrite constants in the temporary copy of a figure script."""
    path = os.path.join(work, script)
    with open(path) as f:
        src = f.read()
    for old, new in replacements:
        if old not in src:
            raise RuntimeError("%s: %r not found" % (script, old))
        src = src.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(src)
    return path


def run_script(path):
    cmd = [sys.executable, os.path.join(HERE, "run_seeded.py"), path, str(SEED)]
    log("running " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=os.path.dirname(path),
                   env=dict(os.environ, MPLBACKEND="Agg"))


def perturbed_better(df):
    sol = df[df.perturbed == "Solution"].set_index("calibrate_trial").avg_residual
    per = df[df.perturbed == "Perturbed"]
    better = per.avg_residual.values < sol.loc[per.calibrate_trial].values
    return per.assign(better=better).groupby("sensor").better.agg(["sum", "size"])


def fig9(work):
    log("=== Fig. 9: unseen-plane reconstruction from the 16 real-world trials ===")
    path = patch_copy(work, "plane_reconstruction.py",
                      [("GEN_DATA = False", "GEN_DATA = True")])
    run_script(path)
    new = pd.read_csv(os.path.join(work, "data/evaluation/plane_reconstruction.csv"))
    ref = pd.read_csv(os.path.join(REPO, "data/evaluation/plane_reconstruction.csv"))

    s_new = new[new.perturbed == "Solution"].set_index("calibrate_trial")
    s_ref = ref[ref.perturbed == "Solution"].set_index("calibrate_trial")
    cmp = pd.DataFrame({"sensor": s_ref.sensor,
                        "bundled_mm": s_ref.avg_residual,
                        "ours_mm": s_new.avg_residual.reindex(s_ref.index)})
    cmp["diff_mm"] = (cmp.ours_mm - cmp.bundled_mm).abs()
    print(cmp.to_string(float_format=lambda x: "%.4f" % x), flush=True)

    ok_match = bool(len(s_new) == 16 and cmp.diff_mm.max() < 0.01)
    l3 = cmp[cmp.sensor == "VL53L3CX"]
    ok_l3 = bool(len(l3) == 8 and (l3.ours_mm < 2.0).all())
    pb_new = perturbed_better(new)
    pb_ref = perturbed_better(ref)
    log("perturbed poses beating the calibrated pose (ours):\n" + pb_new.to_string())
    log("perturbed poses beating the calibrated pose (bundled CSV):\n" + pb_ref.to_string())
    n_l3, tot_l3 = pb_new.loc["VL53L3CX", "sum"], pb_new.loc["VL53L3CX", "size"]
    ok_pert = bool(tot_l3 == 400 and n_l3 <= 0.02 * tot_l3)
    for sensor, grp in cmp.groupby("sensor"):
        log("%s: Solution residual mean %.3f mm, max %.3f mm" %
            (sensor, grp.ours_mm.mean(), grp.ours_mm.max()))
    for sensor in ("VL53L3CX", "VL6180X"):
        per = new[(new.perturbed == "Perturbed") & (new.sensor == sensor)]
        log("%s: perturbed residual mean %.3f mm" % (sensor, per.avg_residual.mean()))
    log("check: 16 Solution residuals match bundled (max diff %.2e mm < 0.01): %s"
        % (cmp.diff_mm.max(), ok_match))
    log("check: all VL53L3CX Solution residuals < 2 mm (max %.3f): %s"
        % (l3.ours_mm.max(), ok_l3))
    log("check: VL53L3CX perturbed better than calibrated %d/%d <= 2%%: %s"
        % (n_l3, tot_l3, ok_pert))
    if OUT:
        shutil.copy(os.path.join(work, "figures/plane_reconstruction.png"), OUT)
        new.to_csv(os.path.join(OUT, "plane_reconstruction.csv"), index=False)
    return ok_match and ok_l3 and ok_pert


def table2():
    log("=== Table II: precision of solved sensor poses (cross-validation) ===")
    sys.path.insert(0, REPO)
    from calibration.solver import bf_slsqp
    from calibration.util import angle_between, read_data

    data_dir = os.path.join(REPO, "data/real-world")
    solved = {}
    for trial in sorted(os.listdir(data_dir)):
        m, tfs = read_data(os.path.join(data_dir, trial))
        soln, loss = bf_slsqp(tfs, m, [[-1000, 1000]] * 3, [-1000, 1000])
        solved[trial] = (np.array(soln[0]), np.array(soln[1]))
        log("%s: p=%s mm, u=%s, loss=%.2f" % (
            trial, np.round(solved[trial][0], 2), np.round(solved[trial][1], 4), loss))

    rows = []
    for pose in ("P1", "P2", "P3", "P4"):
        trials = [t for t in solved if t.endswith(pose)]
        sensor = "VL53L3CX" if pose in ("P1", "P2") else "VL6180X"
        ps = np.array([solved[t][0] for t in trials])
        us = np.array([solved[t][1] for t in trials])
        u_mean = us.mean(axis=0)
        u_mean /= np.linalg.norm(u_mean)
        for i, j in itertools.combinations(range(len(trials)), 2):
            rows.append(("pairwise", sensor, np.linalg.norm(ps[i] - ps[j]),
                         np.degrees(angle_between(us[i], us[j]))))
        for i in range(len(trials)):
            rows.append(("to_mean", sensor, np.linalg.norm(ps[i] - ps.mean(axis=0)),
                         np.degrees(angle_between(us[i], u_mean))))
    df = pd.DataFrame(rows, columns=["kind", "sensor", "p_dev_mm", "u_dev_deg"])
    summary = df.groupby(["sensor", "kind"]).mean()
    for sensor, (pp, pu) in PAPER_TABLE2.items():
        summary.loc[(sensor, "paper Table II"), :] = (pp, pu)
    print(summary.sort_index().to_string(float_format=lambda x: "%.2f" % x), flush=True)
    return summary


def fig7(work):
    log("=== Fig. 7: simulated noise sweep, %d samples per level (paper: 100) ===" % SIM_SAMPLES)
    path = patch_copy(work, "vary_noise.py",
                      [("SAMPLES = 100", "SAMPLES = %d" % SIM_SAMPLES),
                       ("GEN_DATA = False", "GEN_DATA = True")])
    run_script(path)
    new = pd.read_csv(os.path.join(work, "data/simulated/vary_noise.csv"))
    ref = pd.read_csv(os.path.join(REPO, "data/simulated/vary_noise.csv"))
    cmp = pd.DataFrame({
        "p_med_bundled_mm": ref.groupby("noise").p_error.median(),
        "p_med_ours_mm": new.groupby("noise").p_error.median(),
        "u_med_bundled_deg": ref.groupby("noise").u_error.median(),
        "u_med_ours_deg": new.groupby("noise").u_error.median(),
    })
    print(cmp.to_string(float_format=lambda x: "%.3f" % x), flush=True)
    if OUT:
        shutil.copy(os.path.join(work, "figures/vary_noise.png"), OUT)


def main():
    log("seed %d, repo %s" % (SEED, REPO))
    with tempfile.TemporaryDirectory(prefix="spd_demo_") as tmp:
        work = os.path.join(tmp, "spd")
        shutil.copytree(REPO, work)
        ok = fig9(work)
        table2()
        if SIM_SAMPLES > 0:
            fig7(work)
    log("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
