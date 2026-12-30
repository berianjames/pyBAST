"""What does quoting the scatter of the reference stars do to the error of a tie? Published ties of supernovae to images from before the explosion.

supernovae.tsv holds the numbers as they stand in the papers, each read there; ``place`` says where. The selection: ties with a stated number of stars and
a stated error. It is a sample, not a census.

For independent errors of equal size, a transformation with k terms per axis fitted to N stars has an error of sqrt(k / N) times that of one star, root mean
square over the places of the stars, and the scatter about the fit is sqrt(1 - k / N) of that of one star. Quoted / actual is then sqrt((N - k) / k).
k is 3 where the paper does not say (an affine transformation) or has fewer terms, except for a pure shift (1).

  python experiments/published/ties.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import record

TABLE = Path(__file__).with_name("supernovae.tsv")
MEAN = "in the mean"  # errors that the paper calls those of the mean are not scatters


def year(date):
    """2012.25 for 2012-03-31; a date without a day or a month is taken in its middle."""
    y, m, d = (*map(int, date.split("-")), None, None)[:3]
    return y + 0.5 if m is None else y + (m - 1 + (0.5 if d is None else (d - 0.5) / 30.5)) / 12


def read():
    out = []
    for r in csv.DictReader(TABLE.open(), delimiter="\t"):
        for k in ("stars", "terms_per_axis", "error_x_mas", "error_y_mas", "total_mas", "offset_mas", "offset_error_mas"):
            r[k] = float(r[k]) if r[k] else None
        r["years"] = year(r["after"]) - year(r["before"]) if r["before"] else None
        r["error_mas"] = float(np.sqrt((r["error_x_mas"] ** 2 + r["error_y_mas"] ** 2) / 2))
        out.append(r)
    return out


def of_the_fit(r):
    """Error of the tie at a typical place (mas, per axis) if the quoted error is the scatter of independent stars."""
    k, n = r["terms_per_axis"] or 3.0, r["stars"]
    return r["error_mas"] * float(np.sqrt(k / (n - k)))


def main():
    rows = read()
    for r in rows:
        r["scatter"] = MEAN not in r["called"]
        r["independent_mas"] = of_the_fit(r) if r["scatter"] else None
        r["too_large"] = r["error_mas"] / r["independent_mas"] if r["scatter"] else None
    S = [r for r in rows if r["scatter"]]
    x, n = (np.array([r[k] for r in S]) for k in ("too_large", "stars"))
    y = [r["years"] for r in rows if r["years"]]
    # accepted candidates: offset over the quoted error (the total where the paper has one), per axis; it would be 1 for honest errors, and less if candidates
    # beyond two standard deviations had been turned down
    z2 = np.array([(r["offset_mas"] / (r["total_mas"] or r["error_mas"])) ** 2 / 2 for r in S if r["candidate"] == "accepted"])
    cut = float(np.sqrt(1 - 2 * np.exp(-2.0) / (1 - np.exp(-2.0))))
    w = np.random.default_rng(0).integers(0, len(z2), (4000, len(z2)))
    out = dict(rows=rows, listed=len(rows), supernovae=len({r["supernova"].split()[0] for r in rows}), ties=len(S), stars_median=np.median(n), stars_least=n.min(), stars_most=n.max(), too_large=np.median(x), too_large_least=x.min(), too_large_most=x.max(), area=np.median(x) ** 2,
               years_median=np.median(y), years_most=max(y), dated=len(y), accepted=len(z2), accepted_ratio=np.sqrt(z2.mean()), accepted_ratio_se=np.sqrt(z2[w].mean(1)).std(), honest_within_two_sigma=cut)
    for r in rows:
        print(f"SN {r['supernova']:9s} {r['stars']:4.0f} stars  quoted {r['error_mas']:5.1f} mas" + (f", of the fit {r['independent_mas']:5.1f} if independent ({r['too_large']:.1f} times less)" if r["scatter"] else f" ({r['called']})"))
    print({k: v for k, v in out.items() if k != "rows"})
    record.save("published/supernovae", out, [TABLE])


if __name__ == "__main__":
    main()
