---
venue: RAL
year: 2022
repo: uwgraphics__SPD-Geometric-Calibration
url: https://github.com/uwgraphics/SPD-Geometric-Calibration
commit: 2284fd6
paper: Geometric Calibration of Single-Pixel Distance Sensors
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/run_demo.py, docker/demo/run_seeded.py
base_image: python:3.8-slim-bullseye
gpu_required: "no"
data: bundled (16 UR5 real-world trials with VL53L3CX/VL6180X, 32 poses each; simulated CSVs)
demo: recalibrates all 16 real-world trials from raw data and reruns the Fig. 9 unseen-plane reconstruction (GEN_DATA=True on a temp copy), computes Table II pose precision, reruns a 20-sample Fig. 7 noise sweep
run_command: docker build --progress=plain -t osrr/uwgraphics__spd-geometric-calibration:demo . && docker run --rm --name osrr_spd --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/uwgraphics__spd-geometric-calibration:demo
result: partial
result_detail: "Fig. 9: 16 calibrated-pose residuals reproduce the bundled CSV within 0.013 mm (criterion 0.01 mm missed on 1 trial, so demo prints FAIL); all 8 VL53L3CX < 2 mm (max 1.806) as in paper; perturbed poses beating calibration VL53L3CX 5/400 and 2/400 (paper 2/600); Table II VL53L3CX 3.19 mm/0.61 deg (paper 3.18/0.61), VL6180X 9.28 mm/2.29 deg (paper 7.29/2.01)"
fixes: none in code; README package versions pinned on Python 3.8; GEN_DATA switched on a temporary copy of the scripts; runpy runner adds a NumPy seed and the script folder to sys.path; Table II evaluator written (no upstream script)
image_size: 377 MB
build_minutes: 1
work_minutes: 40
date: "2026-12-21"
---

## Summary

Pure-Python SLSQP calibration of a single-pixel distance sensor on a robot arm (sensor position
`p`, direction `u`, plane `a, d`). The repo ships all real-world data (16 UR5 trials) and the
result CSVs behind each paper figure. The image (Python 3.8 with the README versions: SciPy 1.5.2,
NumPy 1.21.2, Pandas 1.1.4, Matplotlib 3.3.2, Seaborn 0.11.0) built in under a minute, with no
code fixes. The demo recalibrates every real-world trial from the raw CSVs and regenerates Fig. 9.
The paper's claims hold: every VL53L3CX calibrated pose reconstructs the unseen plane with an
average residual below 2 mm, and almost no perturbed pose does better. The 16 calibrated-pose
residuals match the authors' CSV to 0.013 mm. That misses the 0.01 mm tolerance I set before the
first run on one trial (L3CX_R1_P2: 0.9614 vs 0.9744 mm), so the demo prints `RESULT: FAIL` and the
result is `partial`. Table II, which I computed with my own evaluator, matches the paper for the
VL53L3CX (3.19 mm / 0.61° vs 3.18 mm / 0.61°) but not for the VL6180X (9.28 mm / 2.29° vs 7.29 mm / 2.01°).

## Repository

- `calibration/solver.py`: `loss_fn`, `slsqp`, `bf_slsqp` (best of 6 axis-aligned initial `u`).
- `calibration/util.py`: simulation helpers, `read_data` (averages ~31 readings per pose; transforms m → mm), `fit_plane` (L1 SLSQP), `perturb_p`/`perturb_u`.
- One script per figure (`initial_est_test.py` Fig. 4, `degen_*.py` Fig. 5, `vary_num_obs.py` Fig. 6, `vary_noise.py` Fig. 7, `plane_reconstruction.py` Fig. 9). Each has `GEN_DATA = False`, which only re-plots the stored CSV. Setting it to True regenerates the CSV and figure in place.
- `data/real-world/`: 16 trials (`L3CX_*_P1/P2` = VL53L3CX, `6180_*_P3/P4` = VL6180X), each with `measurements.csv` and `transforms.csv`. The real-world data has 511 lines in total (`wc -l`).
- No Table II script, no tests, no Dockerfile.
- Paper text: NSF PAR preprint (https://par.nsf.gov/servlets/purl/10340416), extracted with `pdftotext`.

## Steps

1. Read the README, the scripts and the paper. Targets:
   - Fig. 9 / Sec. VI-B: "In each trial with the VL53L3CX sensor, the average residual is < 2mm", and "only two of 600 perturbed sensor poses better reconstruct a plane than the calibrated pose" for the VL53L3CX.
   - Table II: average deviation of solved poses, VL53L3CX 3.18 mm / 0.61°, VL6180X 7.29 mm / 2.01°.
   - The bundled `data/evaluation/plane_reconstruction.csv` has 8 Solution + 400 Perturbed rows per sensor; 3/400 VL53L3CX and 14/400 VL6180X perturbed rows beat their calibrated pose (counted with pandas). The paper's "600" does not match the code's 400 (8 trials × 25 × 2 symmetric perturbations).
2. **Pass criterion, written before the first run** (and in the `run_demo.py` docstring):
   (a) all 16 recomputed Solution residuals equal the bundled ones within 0.01 mm;
   (b) all 8 VL53L3CX Solution residuals < 2 mm;
   (c) VL53L3CX perturbed poses better than the calibrated one ≤ 2 % (≤ 8/400).
   Table II and Fig. 7 are reported for information only.
3. `Dockerfile`: `python:3.8-slim-bullseye` with the README versions pinned by pip (all wheels available; build log: `Successfully installed ... matplotlib-3.3.2 numpy-1.21.2 pandas-1.1.4 scipy-1.5.2 seaborn-0.11.0`). `OMP/OPENBLAS_NUM_THREADS=1`, `MPLBACKEND=Agg`, non-root `USER demo`. The build took 24 s. No compile step. Containers ran with `--cpus=3`.
4. `docker/demo/run_demo.py` copies the repo into a `tempfile` directory and replaces `GEN_DATA = False` with True in the copy (plus `SAMPLES = 100` → 20 for `vary_noise.py`). It runs each script via `docker/demo/run_seeded.py` (`runpy`, `np.random.seed(DEMO_SEED)`), then compares the results with the bundled CSVs. Upstream files are untouched.
5. First run: `ModuleNotFoundError: No module named 'calibration'`, because `runpy.run_path` does not put the script's folder on `sys.path` the way `python script.py` does. Fixed in `run_seeded.py`.
6. Run 1 (`DEMO_SEED=0`, 4 min 01 s) and run 2 (`DEMO_SEED=1`, `DEMO_OUT` mounted to keep the outputs). Both print `RESULT: FAIL`, only because check (a) misses its tolerance; (b) and (c) pass. Logs: `run1.log`, `run2.log` (not included).
7. Table II evaluator (my own; the repo has none): it solves each trial with `bf_slsqp(…, [[-1000,1000]]*3, [-1000,1000])` as in `plane_reconstruction.py` and groups the trials by sensor pose (P1…P4, 4 trials each). It reports two measures: the mean pairwise deviation, and the mean deviation from the group mean (position in mm, angle of `u` in degrees). The paper does not define "average deviation". The deviation-from-the-mean measure reproduces the VL53L3CX row exactly.

## Result

Run 1 (`run1.log`); run 2 gives the same Solution table (it does not depend on the seed):

```
                   sensor  bundled_mm  ours_mm  diff_mm
L3CX_W1_P1       VL53L3CX      0.8925   0.8921   0.0005
L3CX_W2_P1       VL53L3CX      1.2919   1.2887   0.0032
L3CX_R2_P1       VL53L3CX      1.8054   1.8060   0.0005
L3CX_R1_P1       VL53L3CX      1.3034   1.3055   0.0021
L3CX_R1_P2       VL53L3CX      0.9744   0.9614   0.0130
L3CX_W1_P2       VL53L3CX      0.7736   0.7736   0.0001
L3CX_R2_P2       VL53L3CX      0.9189   0.9190   0.0000
L3CX_W2_P2       VL53L3CX      1.1217   1.1217   0.0000
6180_W2_P3        VL6180X      2.5041   2.5042   0.0001
...                                              (all other VL6180X diffs <= 0.0005)
[demo] check: 16 Solution residuals match bundled (max diff 1.30e-02 mm < 0.01): False
[demo] check: all VL53L3CX Solution residuals < 2 mm (max 1.806): True
[demo] check: VL53L3CX perturbed better than calibrated 5/400 <= 2%: True
                         p_dev_mm  u_dev_deg
VL53L3CX pairwise            5.26       1.01
         paper Table II      3.18       0.61
         to_mean             3.19       0.61
VL6180X  pairwise           15.47       3.78
         paper Table II      7.29       2.01
         to_mean             9.28       2.29
[demo] RESULT: FAIL
```

| Quantity | Paper | Bundled CSV | Run 1 (seed 0) | Run 2 (seed 1) |
| --- | --- | --- | --- | --- |
| VL53L3CX max Solution residual (Fig. 9) | < 2 mm | 1.805 mm | 1.806 mm | 1.806 mm |
| VL53L3CX mean Solution residual | – | – | 1.133 mm | 1.133 mm |
| VL6180X mean Solution residual | – | – | 3.084 mm | 3.084 mm |
| VL53L3CX perturbed better than calibrated | 2 / 600 | 3 / 400 | 5 / 400 | 2 / 400 |
| VL6180X perturbed better than calibrated | "aside from trial 14" | 14 / 400 | 9 / 400 | 9 / 400 |
| Table II VL53L3CX p / u (deviation from mean) | 3.18 mm / 0.61° | – | 3.19 mm / 0.61° | same |
| Table II VL6180X p / u (deviation from mean) | 7.29 mm / 2.01° | – | 9.28 mm / 2.29° | same |

Fig. 7 (simulation, 20 samples per noise level instead of 100), median position error in mm compared with the bundled `vary_noise.csv`. σ = 0/5/10/15 mm: bundled 0.000/3.23/6.42/12.05; run 1 0.000/3.67/7.44/9.52; run 2 0.000/3.19/8.74/9.99. The orientation medians agree to within 0.06°. The figures were regenerated (`out/plane_reconstruction.png`, `out/vary_noise.png` from run 2) and match the paper's figures qualitatively: each blue calibrated point sits at or near the bottom of its orange cloud.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/uwgraphics__SPD-Geometric-Calibration.git
cd uwgraphics__SPD-Geometric-Calibration
docker build --progress=plain -t osrr/uwgraphics__spd-geometric-calibration:demo .
docker run --rm --cpus=3 osrr/uwgraphics__spd-geometric-calibration:demo
# second seed, keep outputs:
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e DEMO_SEED=1 -e DEMO_OUT=/out -v "$PWD/out:/out" \
  osrr/uwgraphics__spd-geometric-calibration:demo
```
(Add `-e NVIDIA_VISIBLE_DEVICES=void` on hosts whose default Docker runtime is `nvidia`. `-e DEMO_SIM_SAMPLES=0` skips the Fig. 7 sweep.)

## Limitations / notes

- The demo's `FAIL` comes from my own strict 0.01 mm check against the authors' CSV. The criterion was kept, not relaxed. On L3CX_R1_P2 the recomputed residual is 0.013 mm lower than the authors' value; the other 15 trials agree to within 0.0032 mm. The calibrated-pose residuals involve no randomness. Is the gap from SciPy/BLAS differences in SLSQP convergence (the L1 `fit_plane` is non-smooth), or from a different software stack used for the bundled CSV? Not confirmed.
- Table II has no script in the repo, and the paper does not define "average deviation". My deviation-from-the-mean measure matches the VL53L3CX row but gives 9.28 mm / 2.29° for the VL6180X (paper 7.29 mm / 2.01°). 6180_W1_P4 has a much larger calibration loss (14275, against 8.7–1993 for the other trials), so did the authors handle it differently? Not confirmed.
- Perturbations are random and the upstream scripts do not seed them. The demo seeds NumPy, and the perturbed counts vary with the seed (VL53L3CX 5 and 2 of 400).
- The trial order on the Fig. 9 x-axis follows `os.listdir`, so it depends on the filesystem. In the regenerated figure both panels are labelled 9–16 (`set_xticklabels` on the shared axes with Matplotlib 3.3.2/Seaborn 0.11.0), whereas the bundled figure shows 1–8 and 9–16. This is cosmetic.
- Figs. 4, 5 and 6 (simulation) were not rerun; their scripts can be run the same way. Fig. 7 used 20 samples per level instead of 100.
- No GPU is needed and none was used.

## Reviewer note (2026-12-21)

Checked: the residual table in `run1.log` matches the bundled CSV for 15 of 16 trials to ≤ 0.0032 mm, and L3CX_R1_P2 is 0.9614 vs 0.9744 mm (Δ 0.0130), so check (a) fails and the demo prints FAIL; all eight VL53L3CX residuals are below 2 mm (max 1.806). No upstream code needed changing.

The result stays `partial`: Fig. 9 reproduces from the raw bundled data to within 0.013 mm and the VL53L3CX row of Table II matches, but the pre-set criterion was narrowly missed, the VL6180X row of Table II is worse than the paper (9.28 mm / 2.29° vs 7.29 / 2.01, with an evaluator of our own because the repo has none), Fig. 7 used 20 samples per level, and Figs. 4–6 were not rerun.
