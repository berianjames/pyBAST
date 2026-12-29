"""Two single images in detail, for two of the paper's figures. Results go to experiments/results/sdss/.

  python experiments/sdss/example.py distortion   the two parts of a tie, an affine and a map of the distortion, and stars held out to check it
  python experiments/sdss/example.py five         what three recipes claim about a tie with five stars, across the image
"""

import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import DATA, N_TEST, SETTINGS, WORKERS, fewstar, load, path, ready, record  # noqa: I001  sets the thread limits before numpy is loaded

import numpy as np
import methods as M  # experiments/baselines

from pybast import Tie, metrics
from pybast.tie import _basis

INPUTS = [DATA / "frames.pkl", path("instrument.pkl"), path("rivals.pkl")]


def tie(f, k, h):
    return Tie(f["p"][k], f["u"][k], f["S"][k], h, center=f["center"], extra=f["extra"][k])


def _amplitude(a):
    f, h = a
    T = tie(f, np.arange(len(f["star"])), h)
    return float(sum(w * s.f for w, s in zip(T.weights, T.states, strict=True)))


def grid(f, n):
    lo, hi = f["p"].min(0) - 5, f["p"].max(0) + 5
    x, y = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], round(n * (hi[1] - lo[1]) / (hi[0] - lo[0])))
    return x, y, np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)


def distortion(held_out=15, seed=4, least=45):
    """Of the N_TEST images of the few-star test with at least ``least`` bright stars, the one with the strongest distortion."""
    F, H = ready(load("test"))
    bright = lambda f: np.sqrt(np.einsum("nii->n", f["S"]) / 2) < 0.012
    F, h = [f for f in fewstar.subset(F, N_TEST, 2) if bright(f).sum() >= least], H["joint + plate prior"]
    with Pool(WORKERS) as p:
        amp = np.array(p.map(_amplitude, [(f, h) for f in F], chunksize=4))
    f = F[int(np.argmax(amp))]
    n, out = len(f["star"]), np.random.default_rng(seed).permutation(np.flatnonzero(bright(f)))[:held_out]
    ref = np.setdiff1d(np.arange(n), out)
    T, A = tie(f, ref, h), tie(f, ref, H["no distortion"])
    beta = sum(w * s.b for w, s in zip(T.weights, T.states, strict=True)).reshape(-1, 2)

    def affine(p, z):
        return _basis(p, f["center"], h, z)[0] @ beta  # with the image's own small color term

    x, y, q = grid(f, 26)
    zero = np.zeros((len(q), 1))
    field = T.predict(q, extra=zero)[0] - affine(q, zero)
    X, Y, Q = grid(f, 90)
    sd = np.sqrt(np.einsum("nii->n", T.predict(Q, extra=np.zeros((len(Q), 1)))[1]) / 2)
    a, b = (t.predict(f["p"][out], f["S"][out], extra=f["extra"][out]) for t in (A, T))
    rms = lambda e: 1e3 * np.sqrt(np.mean(e**2))
    ea, eb = f["u"][out] - a[0], f["u"][out] - b[0]
    good = T.p_bad < 0.5
    res = dict(image=f["name"], amplitude=amp.max(), typical_amplitude=float(np.median(amp)), images=len(F), stars=n, reference_stars=len(ref), held_out=len(out), bad=int((~good).sum()), rms_affine=rms(ea), rms_tie=rms(eb), ratio_affine=metrics.error_ratio(metrics.whiten(ea, a[1])), ratio_tie=metrics.error_ratio(metrics.whiten(eb, b[1])),
               rms_linear=rms(affine(f["p"][ref], f["extra"][ref]) - affine(f["p"][ref], f["extra"][ref]).mean(0)), rms_field=rms(field),
               ref=dict(p=f["p"][ref][good], offset=1e3 * (f["u"][ref] - f["u"][ref].mean(0))[good], residual=1e3 * (f["u"][ref] - affine(f["p"][ref], f["extra"][ref]))[good], S=1e6 * f["S"][ref][good][:, [0, 0, 1], [0, 1, 1]], linear=1e3 * (affine(f["p"][ref], f["extra"][ref]) - f["u"][ref].mean(0))[good]),
               field=dict(x=x, y=y, vector=1e3 * field.reshape(len(y), len(x), 2)), error=dict(x=X, y=Y, sd=1e3 * sd.reshape(len(Y), len(X))), out=dict(p=f["p"][out], affine=1e3 * ea, tie=1e3 * eb, frame_sd=1e3 * np.sqrt(np.einsum("nii->n", b[1]) / 2)))
    print({k: v for k, v in res.items() if not isinstance(v, dict)})
    record.save("sdss/example_distortion", res, INPUTS, dict(SETTINGS, seed=seed))


def five(tries=300):
    """Of the random draws of five reference stars from one image, the first for which the error ratio of the frozen recipe is close to its
    average over all images."""
    target = json.loads((record.RESULTS / "sdss" / "score.json").read_text())["fit_then_gp"]["5"]["ratio"]
    F, H = ready(load("test"))
    R = pickle.load(open(path("rivals.pkl"), "rb"))
    F = [f for f in F if len(f["star"]) > 80]
    f = F[len(F) // 3]
    q2, m = R["err_scale"] ** 2, f["extra"].shape[1]
    for seed in range(tries):
        k = np.random.default_rng(seed).permutation(len(f["star"]))
        a, b = k[:5], k[5:]
        b = b[np.sqrt(f["S"][b, 0, 0]) < 0.012]
        mu, C = M.predict_star(M.fit_then_gp, dict(xy=f["p"][a], u=f["u"][a], S=q2 * f["S"][a], mag=f["G"][a]), f["p"][b], q2 * f["S"][b], R["fit_then_gp"], np.full(len(b), 17.0))
        if abs(metrics.error_ratio(metrics.whiten(f["u"][b] - mu, C)) / target - 1) < 0.05:
            break
    x, y, q = grid(f, 60)
    train = dict(xy=f["p"][a], u=f["u"][a], S=q2 * f["S"][a], mag=f["G"][a])
    recipes = {"frozen": lambda x, S, z: M.predict_star(M.fit_then_gp, train, x, q2 * S, R["fit_then_gp"], np.full(len(x), 17.0)), "joint": lambda x, S, z: tie(f, a, H["joint"]).predict(x, S, extra=z), "prior": lambda x, S, z: tie(f, a, H["joint + plate prior"]).predict(x, S, extra=z)}
    res = dict(image=f["name"], average_ratio=target, ref=f["p"][a], targets=f["p"][b], x=x, y=y, recipes={})
    for name, predict in recipes.items():
        s = 1e3 * np.sqrt(np.einsum("nii->n", predict(q, np.zeros((len(q), 2, 2)), np.zeros((len(q), m)))[1]) / 2)
        mu, C = predict(f["p"][b], f["S"][b], f["extra"][b])
        z = np.sqrt((metrics.whiten(f["u"][b] - mu, C) ** 2).sum(1) / 2)
        res["recipes"][name] = dict(sd=s.reshape(len(y), len(x)), z=z, ratio=np.sqrt(np.mean(z**2)), median_sd=np.median(s), beyond_two=int((z > 2).sum()))
        print(name, f"median predicted error {np.median(s):.0f} mas, error ratio {np.sqrt(np.mean(z**2)):.2f}, beyond 2 sigma {(z > 2).sum()} of {len(z)}")
    record.save("sdss/example_five", res, INPUTS, dict(SETTINGS, seed=seed))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        {"distortion": distortion, "five": five}[step]()
