"""Run one of the repository's figure scripts with a fixed NumPy seed.

Usage: python run_seeded.py <script.py> <seed>
"""
import os
import runpy
import sys

import numpy as np

if __name__ == "__main__":
    script, seed = sys.argv[1], int(sys.argv[2])
    np.random.seed(seed)
    sys.argv = [script]
    # as with `python script.py`: the script's folder holds the calibration package
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
