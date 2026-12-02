"""Sampled vs analytic probe under psgd.py's step normalisation (scalar example).

Scalar whitening fit with A = q^2 u (gradient part, u standardized) and B = v / q (probe), as in the
EQ chart with one 1x1 factor.  The direction is a^2 - b^2; psgd.py divides it by a running bound
L = max(betaL L + (1 - betaL) ell, ell).  Sampled (EQ chart): ell = a^2 + b^2, b^2 drawn.  Analytic
(QEP/QEQ/... charts): b^2 replaced by its expectation 1/q^2, ell = a^2 + 1/q^2.  The unnormalised
direction has the same mean in both and the fixed point q^4 = 1; the normalised step does not,
because L is correlated with the draw.  Reports the long-run mean of q^4 (target 1).

Writes assets/images/probe_normalization.json.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "assets" / "images"


def run(mode, law_u, law_v, betaL, lr=0.01, T=400_000, seed=0):
    rng = np.random.default_rng(seed)
    q, L, acc = 1.0, 0.0, []
    for t in range(T):
        u = rng.standard_normal() if law_u == "gaussian" else rng.choice([-1.0, 1.0])
        a2 = (q * q * u) ** 2
        if mode == "sampled":
            v = rng.standard_normal() if law_v == "gaussian" else rng.choice([-1.0, 1.0])
            b2 = (v / q) ** 2
        else:
            b2 = 1.0 / q ** 2
        ell = a2 + b2
        L = max(betaL * L + (1 - betaL) * ell, ell)
        q -= lr / L * (a2 - b2) * q
        if t > T // 2:
            acc.append(q ** 4)
    return float(np.mean(acc))


def main():
    rows = []
    for law_u, law_v in [("gaussian", "gaussian"), ("rademacher", "gaussian"), ("gaussian", "rademacher")]:
        for betaL in (0.0, 0.9):
            r = {"gradient": law_u, "probe": law_v, "betaL": betaL,
                 "sampled_q4": run("sampled", law_u, law_v, betaL), "analytic_q4": run("analytic", law_u, law_v, betaL)}
            rows.append(r)
            print(r, flush=True)
    json.dump({"doc": __doc__, "lr": 0.01, "steps": 400_000, "average_over": "second half", "target_q4": 1.0,
               "rows": rows}, open(OUT / "probe_normalization.json", "w"), indent=1)


if __name__ == "__main__":
    main()
