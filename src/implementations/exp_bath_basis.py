#!/usr/bin/env python3
"""Experiments for "BATH Is a PSGD Chart" (posts/bath-is-a-psgd-chart.qmd).

The Kronecker problem of exp_whitening_rotations.py: a 16 x 16 matrix parameter E on a noisy quadratic with
Fisher = Hessian = H_R (x) H_L (each side condition 10, Haar mixing), gradient G = H_L E H_R + A_L S A_R^T, S i.i.d.
sources (Gaussian, elliptical t_3, or independent t_3).  P_L, P_R = C_L^{-1/2}, C_R^{-1/2} from a calibration window
(Li's whitening fit with Kronecker factors).  Every arm keeps an EMA M of G (beta = 0.9) and steps
    E <- E - lr_t * back,   lr_t = lr (1 - t/T).

Arms (U = P_L M P_R is PSGD's preconditioned momentum):
  PSGD               back = U
  PSGD normalized    back = U sqrt(mn) / ||U||_F      (what a sign step becomes in a basis where every |entry| is equal)
  PSGD + clip        back = clip(U, tau)
  ICA + sign         per-mode FastICA rotations of the whitened window, back = R_L^T sign(R_L U R_R^T) R_R
  SPlus              eigenbases Q_L, Q_R of C_L, C_R (raw coordinates), back = Q_L sign(Q_L^T M Q_R) Q_R^T
  Muon               back = polar(M) sqrt(n)               (sign in M's singular basis)
  BATH/k             Q_L, Q_R refreshed every k steps by BATH's Eq. 5 with M in place of G:
                       A = Q_L^T M Q_R,  B_L = Q_L^T C_L Q_L,  B_R = Q_R^T C_R Q_R
                       Z_L = 2 M Q_R sign(A)^T / ||A||_1 - 2 C_L Q_L sign(B_L) / ||B_L||_1
                       Z_R = 2 M^T Q_L sign(A) / ||A||_1 - 2 C_R Q_R sign(B_R) / ||B_R||_1
                       Q_L <- qf(Z_L), Q_R <- qf(Z_R)      (both from the current bases)
                     back = Q_L sign(Q_L^T M Q_R) Q_R^T
  BATH-whitened/k    the same refresh on U, with C_L, C_R replaced by their whitened values I (so B = I exactly and
                     the curvature term is 2 Q / d); back = Q_L sign(Q_L^T U Q_R) Q_R^T

lr (and tau) tuned on 4 tuning seeds, reported on 10 fresh seeds, paired across arms.
Also checks BATH's curvature term ||Q^T C Q||_1 over random Q, raw and whitened.

Run:
  uv run --no-project --with numpy --with scipy --with scikit-learn python src/implementations/exp_bath_basis.py
Output: assets/images/bath_basis.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import polar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_whitening_rotations as wr  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "../../assets/images")
KM, KN, T = wr.KM, wr.KN, wr.T
BETA = 0.9
LRS = np.logspace(-4.0, 1.0, 31)
TAUS = [0.5, 1.0, 2.0, 4.0]
REFRESH = [int(k) for k in os.environ.get("BB_REFRESH", "1,10,100").split(",")]
ARMS = (["PSGD", "PSGD normalized", "PSGD + clip", "ICA + sign", "SPlus", "Muon"]
        + [f"BATH/{k}" for k in REFRESH] + [f"BATH-whitened/{k}" for k in REFRESH])
NOISES = os.environ.get("BB_NOISES", "gauss,ellip_t3,ind_t3").split(",")


def problem(noise, seed):
    p = wr.make_kron_problem(noise, seed)
    p["CL"] = np.linalg.inv(p["PL"] @ p["PL"]); p["CR"] = np.linalg.inv(p["PR"] @ p["PR"])   # Kronecker factors
    p["EL"] = np.linalg.eigh(p["CL"])[1]; p["ER"] = np.linalg.eigh(p["CR"])[1]               # columns: eigenvectors
    return p


def qf(Z):
    Q, Rr = np.linalg.qr(Z)
    return Q * np.where(np.diagonal(Rr, axis1=-2, axis2=-1) < 0, -1.0, 1.0)[..., None, :]


def tr(X):
    return np.transpose(X, (0, 2, 1))


def l1(X):
    return np.abs(X).sum((1, 2))[:, None, None]


def run(probs, arm, lrs, tau=1.0):
    B = len(probs)
    st = lambda k: np.stack([p[k] for p in probs])
    HL, HR, AL, AR, PL, PR, CL, CR = (st(k) for k in ("HL", "HR", "AL", "AR", "PL", "PR", "CL", "CR"))
    S = np.stack([p["S"] for p in probs], 1)
    E = st("E0").copy()
    M = np.zeros_like(E)
    arm, _, every = arm.partition("/")
    every = int(every or 1)
    white = arm == "BATH-whitened"
    if arm == "ICA + sign":
        RL = np.stack([p["Rs"]["per-mode ICA"][0] for p in probs]); RR = np.stack([p["Rs"]["per-mode ICA"][1] for p in probs])
    if arm == "SPlus":
        QL, QR = st("EL"), st("ER")
    if arm.startswith("BATH"):
        QL = np.broadcast_to(np.eye(KM), (B, KM, KM)).copy(); QR = np.broadcast_to(np.eye(KN), (B, KN, KN)).copy()
    for t in range(T):
        G = HL @ E @ HR + AL @ S[t] @ tr(AR)
        M = BETA * M + (1 - BETA) * G
        if arm in ("PSGD", "PSGD normalized", "PSGD + clip", "ICA + sign") or white:
            U = PL @ M @ PR
        if arm == "PSGD":
            back = U
        elif arm == "PSGD normalized":
            back = U * np.sqrt(KM * KN) / np.maximum(np.sqrt((U ** 2).sum((1, 2)))[:, None, None], 1e-30)
        elif arm == "PSGD + clip":
            back = np.clip(U, -tau, tau)
        elif arm == "ICA + sign":
            back = tr(RL) @ np.sign(RL @ U @ tr(RR)) @ RR
        elif arm == "Muon":
            back = np.stack([polar(m)[0] for m in M]) * np.sqrt(KN)
        else:
            V = U if white else M
            if arm.startswith("BATH") and t % every == 0:
                A = tr(QL) @ V @ QR
                sA = np.sign(A) / l1(A)
                ZL = 2 * V @ QR @ tr(sA)
                ZR = 2 * tr(V) @ QL @ sA
                if white:              # B_L = Q_L^T I Q_L = I exactly, ||I||_1 = m
                    ZL = ZL - (2.0 / KM) * QL
                    ZR = ZR - (2.0 / KN) * QR
                else:
                    CQL, CQR = CL @ QL, CR @ QR
                    BL, BR = tr(QL) @ CQL, tr(QR) @ CQR
                    ZL = ZL - 2 * CQL @ np.sign(BL) / l1(BL)
                    ZR = ZR - 2 * CQR @ np.sign(BR) / l1(BR)
                QL, QR = qf(ZL), qf(ZR)
            back = QL @ np.sign(tr(QL) @ V @ QR) @ tr(QR)
        E = E - (lrs * (1 - t / T))[:, None, None] * back
        if not np.all(np.isfinite(E)):
            E = np.where(np.isfinite(E), E, 1e30)
    return 0.5 * np.einsum("bij,bij->b", HL @ E @ HR, E)


def tune_and_eval(tp, ep, arm):
    best = None
    for tau in (TAUS if arm == "PSGD + clip" else [1.0]):
        L = run([p for p in tp for _ in LRS], arm, np.tile(LRS, len(tp)), tau).reshape(len(tp), len(LRS))
        score = np.log10(np.minimum(np.where(np.isfinite(L), L, 1e30), 1e30)).mean(0)
        i = int(np.argmin(score))
        if best is None or score[i] < best[0]:
            best = (score[i], i, tau)
    _, i, tau = best
    Lev = run(ep, arm, np.full(len(ep), LRS[i]), tau)
    return dict(lr=float(LRS[i]), interior=bool(0 < i < len(LRS) - 1), tau=tau, final=Lev.tolist())


def curvature_term(p, n=500, seed=0):
    """BATH's b(Q_L) = ||Q_L^T C_L Q_L||_1 over Haar Q_L, raw and whitened (P_L C_L P_L), relative spread."""
    rng = np.random.default_rng(seed)
    Cw = p["PL"] @ p["CL"] @ p["PL"]
    out = {}
    for name, Cm in (("raw", p["CL"]), ("whitened", Cw)):
        vals = [np.abs(Q.T @ Cm @ Q).sum() for Q in (wr.haar(KM, rng) for _ in range(n))]
        vals.append(np.abs(p["EL"].T @ Cm @ p["EL"]).sum())
        out[name] = dict(min=float(np.min(vals)), max=float(np.max(vals)), rel_spread=float(np.ptp(vals) / np.mean(vals)))
    return out


def main():
    res = {"config": dict(KM=KM, KN=KN, T=T, BETA=BETA, LRS=LRS.tolist(), TAUS=TAUS, REFRESH=REFRESH,
                          tune=wr.TUNE_SEEDS, eval=wr.EVAL_SEEDS)}
    t0 = time.perf_counter()
    for noise in NOISES:
        tp = [problem(noise, s) for s in wr.TUNE_SEEDS]
        ep = [problem(noise, s) for s in wr.EVAL_SEEDS]
        arms = {a: tune_and_eval(tp, ep, a) for a in ARMS}
        ref = np.log(np.array(arms["PSGD"]["final"]))
        for a in ARMS:
            d = np.log(np.array(arms[a]["final"])) - ref
            arms[a]["log_ratio_vs_psgd"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                                wins=int((d < 0).sum()))
        res[noise] = dict(arms=arms, curvature=curvature_term(ep[0]))
        print(f"[{time.perf_counter() - t0:6.0f}s] {noise}", flush=True)
        for a in ARMS:
            r = arms[a]; q = r["log_ratio_vs_psgd"]
            print(f"   {a:18s} mean {np.mean(r['final']):.4g}  median {np.median(r['final']):.4g}  "
                  f"log-ratio vs PSGD {q['mean']:+.3f}±{q['se']:.3f} wins {q['wins']}/{len(ep)}  lr {r['lr']:.2g}"
                  f"{'' if r['interior'] else ' (edge)'}{'  tau ' + str(r['tau']) if a == 'PSGD + clip' else ''}",
                  flush=True)
        print("   b(Q) over Haar Q:", res[noise]["curvature"], flush=True)
    with open(os.path.join(OUT, "bath_basis.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote bath_basis.json")


if __name__ == "__main__":
    main()
