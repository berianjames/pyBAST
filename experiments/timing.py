"""How long a tie and one prediction take, in seconds of processor time on one core, with the hyperparameters learned for SDSS.

  python experiments/timing.py
"""

import os
import pickle
import platform
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import record

from pybast import Tie

HYPER = record.ROOT / "data" / "sdss" / "instrument.pkl"


def seconds(n, h, repeats):
    rng, t = np.random.default_rng(0), []
    for _ in range(repeats):
        p, S = rng.uniform(-400, 400, (n, 2)), np.full(n, 0.01**2)
        u = rng.normal(0, 0.03, (n, 2))
        z = rng.normal(0, 0.005, (n, 1))
        t0 = time.process_time()
        Tie(p, u, S, h, center=(0, 0), extra=z).predict(np.zeros((1, 2)), extra=np.zeros((1, 1)))
        t.append(time.process_time() - t0)
    return float(np.median(t))


if __name__ == "__main__":
    h = pickle.load(open(HYPER, "rb"))["hyper"]["joint + plate prior"]
    out = dict(seconds={str(n): seconds(n, h, r) for n, r in ((5, 200), (100, 20), (1000, 3))}, machine=platform.machine(), system=platform.system())
    print(out)
    record.save("timing", out, [HYPER])
