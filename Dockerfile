# Headless replication image for "Geometric Calibration of Single-Pixel Distance
# Sensors" (Sifferman, Mehrotra, Gupta, Gleicher, RA-L 2022).
#
# Python 3.8 with the package versions listed in the README (SciPy 1.5.2,
# Seaborn 0.11.0, Matplotlib 3.3.2, Pandas 1.1.4, NumPy 1.21.2). CPU only.
#
# Build (from the repository root):
#   docker build --progress=plain -t spd_calib:demo .
#
# Run the default demo (about 5-10 min on 3 CPUs; prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm spd_calib:demo
#
# The demo (docker/demo/run_demo.py):
#   1. Fig. 9: recalibrates all 16 bundled real-world trials (UR5 + VL53L3CX /
#      VL6180X) from the raw measurements, reruns the unseen-plane
#      reconstruction with GEN_DATA=True (on a temporary copy of the scripts)
#      and compares with the bundled data/evaluation/plane_reconstruction.csv
#      and the claims in the paper.
#   2. Table II: cross-validated precision of the solved sensor poses.
#   3. Fig. 7 (optional, DEMO_SIM_SAMPLES>0): simulated noise sweep with fewer
#      samples than the paper's 100, compared with data/simulated/vary_noise.csv.
# Options: -e DEMO_SIM_SAMPLES=20 (0 skips step 3) -e DEMO_OUT=/out (keep outputs,
#   mount a writable folder there).
#
# Regenerate one paper figure from the bundled data instead:
#   docker run --rm -v "$PWD/out:/out" \
#     spd_calib:demo sh -c 'cp -r /opt/spd /tmp/spd && cd /tmp/spd && \
#     python vary_noise.py && cp figures/*.png /out/'
FROM python:3.8-slim-bullseye

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN pip install \
        numpy==1.21.2 \
        scipy==1.5.2 \
        pandas==1.1.4 \
        matplotlib==3.3.2 \
        seaborn==0.11.0

COPY calibration /opt/spd/calibration
COPY data /opt/spd/data
COPY figures /opt/spd/figures
COPY *.py README.md LICENSE /opt/spd/
COPY docker/demo /opt/spd_demo

RUN useradd --create-home --uid 1000 demo
USER demo
WORKDIR /home/demo

ENV SPD_REPO=/opt/spd
CMD ["python", "/opt/spd_demo/run_demo.py"]
