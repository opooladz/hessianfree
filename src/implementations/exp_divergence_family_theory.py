#!/usr/bin/env python3
"""Numerical checks for the divergence-family note (docs/divergence_family_results.md).

  D1  forward-KL Kron argmin = flip-flop fixed point = KL-Shampoo Claim 2, for a non-Kronecker C
  D2  … = psgd.py's mode-whitening conditions E[YYᵀ] = n I, E[YᵀY] = m I (Y = P_a G P_b), any C
  D3  Li's criterion Kron argmin satisfies P_a E[G P_b Gᵀ] P_a = tr(P_b⁻¹) I, and differs from D1
      off the Kronecker family (audit's ~30% on a rank-one-perturbed 3×4)
  D4  psgd.py stochastic: QEQ / QUAD / Q0.5EQ1.5 / QEP converge to the forward-KL point, EQ to
      Li's point (shipped code, decaying lr)
  D5  invariance table: value invariance of each divergence under scalar, orthogonal and GL
      congruence; Kron argmin equivariance under O(m)⊗O(n) and GL(m)⊗GL(n)
  D6  linearity in C (the online-fittability test): which D(C,K) − D(C,K') are affine in C
  D7  Li's excess = matrix Pearson χ²:  tr(PC)+tr(P⁻¹)−2tr C^{1/2} = tr(M⁻¹(S−M)²), S=C^{1/2}, M=P⁻¹
  D8  scale-invariant separable Bregman ⇒ Burg/Itakura–Saito (φ'' ∝ 1/x²), finite-difference check
      on the β-divergence family
  D9  elliptical (Tyler / Student-t) Kron M-estimators: congruence equivariance and per-sample
      scale invariance (Tyler) on a sample, and their misspecified target vs forward KL

Writes assets/images/divergence_family_theory.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

import exp_divergence_family_core as core  # noqa: E402
from exp_divergence_family_core import (DIVERGENCES, DIV_BY_NAME, context, fit_kron, flip_flop, kron,  # noqa: E402
                                        kron_distance, mode_grams, rel_frob_P, spd_pow, sym)

RESULTS: dict = {}
NPASS = [0, 0]


def check(name, ok, msg):
    NPASS[0] += int(bool(ok))
    NPASS[1] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)
    RESULTS[name] = {"ok": bool(ok), "msg": msg}


def tt(x):
    return torch.tensor(x)


def perturbed(m, n, seed=0, eps=0.5, kind="spike"):
    rng = np.random.default_rng(seed)
    Ck = core.kron_population(rng, m, n)
    return tt(core.departure(Ck, eps, kind, rng)), tt(Ck)


# ---------------------------------------------------------------- D1–D3
def d1_d3():
    m, n = 4, 6
    C, _ = perturbed(m, n, seed=1, eps=0.5)
    ctx = context(C)
    Ka, Kb = flip_flop(C, m, n)
    A, B = mode_grams(C, torch.eye(m), torch.linalg.inv(Kb), m, n)[0] / n, None
    r_a = torch.linalg.norm(A - Ka) / torch.linalg.norm(Ka)
    B = mode_grams(C, torch.linalg.inv(Ka), torch.eye(n), m, n)[1] / m
    r_b = torch.linalg.norm(B - Kb) / torch.linalg.norm(Kb)
    Fa, Fb, _ = fit_kron(DIV_BY_NAME["fwd_kl"], C, m, n, init=(torch.eye(m), torch.eye(n)))
    dist = kron_distance((Ka, Kb), (Fa, Fb))
    check("D1 forward-KL argmin = flip-flop (KL-Shampoo Claim 2)", r_a < 1e-10 and r_b < 1e-10 and dist < 1e-6,
          f"Claim-2 residuals {r_a:.1e}/{r_b:.1e}; L-BFGS argmin vs flip-flop AIRM distance {dist:.1e} (non-Kron C, 4×6)")

    Pa, Pb = spd_pow(Ka, -0.5), spd_pow(Kb, -0.5)
    EYY = Pa @ mode_grams(C, torch.eye(m), Pb @ Pb, m, n)[0] @ Pa
    EYtY = Pb @ mode_grams(C, Pa @ Pa, torch.eye(n), m, n)[1] @ Pb
    ra = torch.linalg.norm(EYY / n - torch.eye(m))
    rb = torch.linalg.norm(EYtY / m - torch.eye(n))
    full = torch.linalg.norm(kron(Pb, Pa) @ C @ kron(Pb, Pa) - torch.eye(m * n)) / math.sqrt(m * n)
    check("D2 forward-KL point = psgd.py mode-whitening fixed point (any C)", ra < 1e-10 and rb < 1e-10,
          f"‖E[YYᵀ]/n−I‖={ra:.1e}, ‖E[YᵀY]/m−I‖={rb:.1e}; full residual ‖PCP−I‖/√N={full:.3f} (≠0: C not Kron)")

    La, Lb, _ = fit_kron(DIV_BY_NAME["li_q1"], C, m, n)
    Qa, Qb = spd_pow(La, -0.5), spd_pow(Lb, -0.5)
    lhs = Qa @ mode_grams(C, torch.eye(m), Qb, m, n)[0] @ Qa
    rhs = torch.trace(torch.linalg.inv(Qb)) * torch.eye(m)
    st = torch.linalg.norm(lhs - rhs) / torch.linalg.norm(rhs)
    # the audit's own example size: 3×4, rank-one perturbation
    gaps = []
    for s in range(20):
        C3, _ = perturbed(3, 4, seed=100 + s, eps=1.0, kind="spike")
        f3 = flip_flop(C3, 3, 4)
        l3 = fit_kron(DIV_BY_NAME["li_q1"], C3, 3, 4)[:2]
        gaps.append(rel_frob_P(f3, l3))
    gapK = rel_frob_P((Ka, Kb), (La, Lb))
    li_at_kl = float(DIV_BY_NAME["li_q1"].fn(C, Pa, Pb, ctx))
    li_at_li = float(DIV_BY_NAME["li_q1"].fn(C, Qa, Qb, ctx))
    c_best = min(float(DIV_BY_NAME["li_q1"].fn(C, s * Pa, Pb, ctx)) for s in np.geomspace(0.2, 5, 400))
    check("D3 Li's Kron argmin: stationarity P_a E[G P_b Gᵀ]P_a = tr(P_b⁻¹)I, ≠ forward-KL point",
          st < 1e-6 and gapK > 1e-2,
          f"stationarity residual {st:.1e}; rel. Frobenius gap to forward-KL point {gapK:.1%} (4×6); "
          f"3×4 rank-one perturbations, 20 draws: median {np.median(gaps):.1%}, max {np.max(gaps):.1%}; "
          f"Li excess at own argmin {li_at_li:.4f} vs at KL point (best scale) {c_best:.4f}")
    RESULTS["D3_gaps_3x4"] = gaps


# ---------------------------------------------------------------- D4: shipped psgd.py, stochastic
def d4():
    import psgd as li
    m, n = 3, 4
    C, _ = perturbed(m, n, seed=7, eps=1.0, kind="spike")
    Ch = spd_pow(C, 0.5)
    tgt_kl = flip_flop(C, m, n)
    tgt_li = fit_kron(DIV_BY_NAME["li_q1"], C, m, n)[:2]
    sep = rel_frob_P(tgt_kl, tgt_li)
    rows = {}
    upd = {"QEQ": li.update_precond_kron_whiten_qeq, "QUAD": li.update_precond_kron_whiten_quad,
           "Q0.5EQ1.5": li.update_precond_kron_whiten_q0p5eq1p5, "QEP": li.update_precond_kron_whiten_qep,
           "EQ": li.update_precond_kron_whiten_eq}
    T = 60000
    for name, fn in upd.items():
        dists_kl, dists_li = [], []
        for seed in range(3):
            torch.manual_seed(seed)
            QL, ex = li.init_kron(torch.zeros(m, n), 1.0, float("inf"), float("inf"), name)
            gen = torch.Generator().manual_seed(seed)
            # Polyak-average the induced covariance factors over the last third to remove the stochastic floor
            acc_a, acc_b, cnt = torch.zeros(m, m), torch.zeros(n, n), 0
            for t in range(T):
                g = Ch @ torch.randn(m * n, generator=gen)
                G = g.reshape(n, m).T.contiguous()
                fn(QL, ex, G, lr=0.3 / (1 + t / 2000) ** 0.6, betaL=0.9, damping=0.0)
                if t > 2 * T // 3 and t % 10 == 0:
                    Q = QL[0]
                    if name == "EQ":
                        Pa, Pb = Q[0].T @ Q[0], Q[1].T @ Q[1]
                    else:
                        Pa, Pb = Q[0].T @ Q[0], Q[1].T @ Q[1]
                    Pa, Pb = Pa / torch.linalg.det(Pa) ** (1 / m), Pb / torch.linalg.det(Pb) ** (1 / n)
                    acc_a += torch.linalg.inv(Pa @ Pa)
                    acc_b += torch.linalg.inv(Pb @ Pb)
                    cnt += 1
            K = core.balance(acc_a / cnt, acc_b / cnt)
            dists_kl.append(rel_frob_P(K, tgt_kl))
            dists_li.append(rel_frob_P(K, tgt_li))
        rows[name] = (float(np.mean(dists_kl)), float(np.mean(dists_li)))
    ok = all(rows[k][0] < rows[k][1] / 3 for k in ("QEQ", "QUAD", "Q0.5EQ1.5", "QEP")) and rows["EQ"][1] < rows["EQ"][0] / 3
    msg = f"targets {sep:.1%} apart; " + "; ".join(f"{k}: to KL {a:.1%}, to Li {b:.1%}" for k, (a, b) in rows.items())
    check("D4 shipped psgd.py: QEQ-family → forward-KL point, EQ → Li's point", ok, msg)
    RESULTS["D4_rows"] = rows


# ---------------------------------------------------------------- D5: invariance classification
def d5():
    m, n = 3, 4
    N = m * n
    rng = np.random.default_rng(11)
    C = tt(core.departure(core.kron_population(rng, m, n), 0.4, "wishart", rng))
    Kr = (tt(core.random_spd(rng, m, 10.0)), tt(core.random_spd(rng, n, 10.0)))
    table = {}
    Xgl = tt(rng.standard_normal((N, N)) + 2 * np.eye(N))
    Xo = tt(core.random_orth(rng, N))
    Xa, Xb = tt(rng.standard_normal((m, m)) + 1.5 * np.eye(m)), tt(rng.standard_normal((n, n)) + 1.5 * np.eye(n))
    Oa, Ob = tt(core.random_orth(rng, m)), tt(core.random_orth(rng, n))

    def full_value(div, Cm, Km):
        """evaluate a divergence at a generic (non-Kron) K by treating it as a 1×N 'Kron' model."""
        ctx = context(Cm)
        one = torch.ones(1, 1)
        if div.param == "P":
            P = spd_pow(Km, -0.5)
            return float(div.fn(Cm, P, one, ctx))
        return float(div.fn(Cm, Km, one, ctx))

    K = kron(Kr[1], Kr[0])
    for div in DIVERGENCES:
        v0 = full_value(div, C, K)
        vs = full_value(div, 3.7 * C, 3.7 * K)
        vo = full_value(div, Xo @ C @ Xo.T, Xo @ K @ Xo.T)
        vg = full_value(div, Xgl @ C @ Xgl.T, Xgl @ K @ Xgl.T)
        # argmin equivariance under Kron congruence
        Fa, Fb, _ = fit_kron(div, C, m, n)
        Cg = kron(Xb, Xa) @ C @ kron(Xb, Xa).T
        Ga, Gb, _ = fit_kron(div, Cg, m, n)
        eq_gl = kron_distance((Ga, Gb), (Xa @ Fa @ Xa.T, Xb @ Fb @ Xb.T))
        Co = kron(Ob, Oa) @ C @ kron(Ob, Oa).T
        Ha, Hb, _ = fit_kron(div, Co, m, n)
        eq_o = kron_distance((Ha, Hb), (Oa @ Fa @ Oa.T, Ob @ Fb @ Ob.T))
        Cs = 3.7 * C
        Sa, Sb, _ = fit_kron(div, Cs, m, n)
        eq_s = kron_distance((Sa, Sb), (Fa, Fb)) + abs(math.log(float(torch.linalg.det(kron(Sb, Sa)) / torch.linalg.det(3.7 * kron(Fb, Fa)))) / N)
        rel = lambda a, b: abs(a - b) / max(abs(b), 1e-12)  # noqa: E731
        table[div.name] = {"value_scale_inv": rel(vs, v0) < 1e-8, "value_scale_ratio": vs / v0,
                           "value_orth_inv": rel(vo, v0) < 1e-8, "value_gl_inv": rel(vg, v0) < 1e-8,
                           "argmin_scale_equiv": eq_s < 1e-5, "argmin_O_equiv": eq_o < 1e-5, "argmin_GL_equiv": eq_gl < 1e-5,
                           "eq_err": [eq_s, eq_o, eq_gl]}
        t = table[div.name]
        print(f"   {div.name:11s} value: scale {'inv' if t['value_scale_inv'] else f'×{vs / v0:.3g}'}"
              f"  O {'inv' if t['value_orth_inv'] else 'no'}  GL {'inv' if t['value_gl_inv'] else 'no'}"
              f" | argmin equiv: scale {eq_s:.0e} O⊗O {eq_o:.0e} GL⊗GL {eq_gl:.0e}")
    spectral_ok = all(table[d.name]["value_gl_inv"] and table[d.name]["argmin_GL_equiv"] for d in DIVERGENCES if d.spectral)
    li = table["li_q1"]
    ok = spectral_ok and li["value_orth_inv"] and not li["value_gl_inv"] and li["argmin_O_equiv"] and not li["argmin_GL_equiv"] \
        and table["log_euclid"]["value_scale_inv"] and not table["log_euclid"]["value_gl_inv"]
    check("D5 invariance classification", ok,
          "spectral family: GL-invariant value and GL⊗GL-equivariant Kron argmin; Li/power/log-Euclid/Frobenius: O only; "
          "log-Euclid scale-invariant but not GL (the two properties are distinct)")
    RESULTS["D5_table"] = table


# ---------------------------------------------------------------- D6: linearity in C
def d6():
    m, n = 3, 4
    rng = np.random.default_rng(5)
    C1 = tt(core.departure(core.kron_population(rng, m, n), 0.5, "wishart", rng))
    C2 = tt(core.departure(core.kron_population(rng, m, n), 0.5, "wishart", rng))
    K1 = (tt(core.random_spd(rng, m, 5.0)), tt(core.random_spd(rng, n, 5.0)))
    K2 = (tt(core.random_spd(rng, m, 5.0)), tt(core.random_spd(rng, n, 5.0)))
    lin = {}
    for div in DIVERGENCES:
        def delta(C):
            ctx = context(C)
            f = lambda K: float(div.fn(C, *( (spd_pow(K[0], -0.5), spd_pow(K[1], -0.5)) if div.param == "P" else K), ctx))  # noqa: E731
            return f(K1) - f(K2)
        mid = delta((C1 + C2) / 2)
        avg = (delta(C1) + delta(C2)) / 2
        lin[div.name] = abs(mid - avg) / (abs(avg) + 1e-12)
    linear = sorted(k for k, v in lin.items() if v < 1e-9)
    ok = set(linear) == {"fwd_kl", "li_q1", "power_q3", "frobenius", "beta_1_vonneumann", "beta_0.5"}
    check("D6 linear in C (single-sample unbiased gradient): forward KL is the only spectral one; Li power family and the matrix β-divergences (β≠0) are the non-GL ones", ok,
          "affine-in-C: " + ", ".join(linear) + "; others' midpoint defects: "
          + ", ".join(f"{k} {v:.1e}" for k, v in lin.items() if k not in linear))
    RESULTS["D6_defects"] = lin


# ---------------------------------------------------------------- D7: Li = matrix Pearson χ²
def d7():
    rng = np.random.default_rng(2)
    C = tt(core.random_spd(rng, 9, 1e3))
    P = tt(core.random_spd(rng, 9, 50.0))
    S, M = spd_pow(C, 0.5), torch.linalg.inv(P)
    lhs = torch.trace(P @ C) + torch.trace(torch.linalg.inv(P)) - 2 * torch.trace(S)
    rhs = torch.trace(torch.linalg.solve(M, (S - M) @ (S - M)))
    check("D7 Li's excess = tr(M⁻¹(S−M)²) (matrix Pearson χ² between C^{1/2} and P⁻¹)",
          abs(float(lhs - rhs)) / float(lhs) < 1e-12, f"{float(lhs):.6f} vs {float(rhs):.6f}")


# ---------------------------------------------------------------- D8: scale-invariant Bregman
def d8():
    def beta_div(x, y, b):
        if b == 0:
            return x / y - np.log(x / y) - 1
        if b == 1:
            return x * np.log(x / y) - x + y
        return (x ** b + (b - 1) * y ** b - b * x * y ** (b - 1)) / (b * (b - 1))
    xs, ys = np.array([0.3, 1.7, 5.0]), np.array([1.1, 0.4, 2.5])
    rows = {}
    for b in (-1.0, 0.0, 0.5, 1.0, 2.0):
        rows[b] = float(np.max(np.abs(beta_div(4.2 * xs, 4.2 * ys, b) / beta_div(xs, ys, b) - 1)))
    inv = [b for b, v in rows.items() if v < 1e-12]
    # the Bregman generator: scale invariance D(cx,cy)=D(x,y) ⇒ c²φ''(cx) = φ''(x) ⇒ φ'' = k/x²;
    # finite-difference check that the β-generator's x²φ''(x) is constant only at β = 0
    def phi(x, b):
        if b == 0:
            return -np.log(x)
        if b == 1:
            return x * np.log(x)
        return x ** b / (b * (b - 1))
    h = 1e-4
    x2phi = {b: [x * x * (phi(x + h, b) - 2 * phi(x, b) + phi(x - h, b)) / h ** 2 for x in (0.5, 1.0, 3.0)] for b in rows}
    const = [b for b, v in x2phi.items() if np.ptp(v) < 1e-5]
    check("D8 only the Burg/Itakura–Saito (β=0) Bregman divergence is scale-invariant", inv == [0.0] and const == [0.0],
          f"β with D(cx,cy)=D(x,y): {inv}; β with x²φ''(x) constant: {const}")


# ---------------------------------------------------------------- D9: elliptical M-estimators
def gamma_shape(t: torch.Tensor) -> float:
    """Gamma MLE shape for samples t > 0 (Minka's closed-form start; one Newton step on log α − ψ(α) = s)."""
    s = float(torch.log(t.mean()) - torch.log(t).mean())
    a = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    for _ in range(3):
        a -= (math.log(a) - float(torch.special.digamma(torch.tensor(a))) - s) / (1 / a - float(torch.special.polygamma(1, torch.tensor(a))))
    return a


def _m_weight(weight: str, t: torch.Tensor, N: int, nu: float) -> torch.Tensor:
    if weight == "gauss":
        return torch.ones_like(t)
    if weight == "tyler":
        return N / t
    if weight == "student":
        return (N + nu) / (nu + t)
    # "gamma": magnitude t = gᵀK⁻¹g ~ Gamma(α, β), direction angular-central-Gaussian(K)  (a Kotz-type law).
    # −log p = ½ log|K| − (α − N/2) log t + β t  ⇒  K = E[(2β − (2α − N)/t) g gᵀ]; β = α/t̄ at the MLE.
    a = gamma_shape(t)
    return (2 * a / t.mean() - (2 * a - N) / t).clamp_min(0.0)


def kron_m_estimator(Gs: torch.Tensor, weight: str, nu: float = 4.0, iters: int = 500):
    """Fixed-point Kronecker M-estimator of scatter: K_a = (1/(n T)) Σ u(t) G B⁻¹ Gᵀ, t = gᵀK⁻¹g.
    u ≡ 1: Gaussian (flip-flop / forward KL); u = N/t: Tyler (angular central Gaussian);
    u = (N+ν)/(ν+t): Student-t; "gamma": Gamma magnitude × angular direction with the shape α fitted
    jointly (α = N/2 recovers the Gaussian, α → 0 Tyler)."""
    T, m, n = Gs.shape
    N = m * n
    Ka, Kb = torch.eye(m), torch.eye(n)
    for _ in range(iters):
        Ai, Bi = torch.linalg.inv(Ka), torch.linalg.inv(Kb)
        t = torch.einsum("tij,ik,tkl,lj->t", Gs, Ai, Gs, Bi)
        u = _m_weight(weight, t, N, nu)
        Ka_new = torch.einsum("t,tik,kl,tjl->ij", u, Gs, Bi, Gs) / (n * T)
        Ai = torch.linalg.inv(Ka_new)
        t = torch.einsum("tij,ik,tkl,lj->t", Gs, Ai, Gs, Bi)
        u = _m_weight(weight, t, N, nu)
        Kb_new = torch.einsum("t,tki,kl,tlj->ij", u, Gs, Ai, Gs) / (m * T)
        Ka, Kb = Ka_new, Kb_new
        if weight == "tyler":
            Ka, Kb = core.balance(Ka / torch.linalg.det(Ka) ** (1 / m), Kb / torch.linalg.det(Kb) ** (1 / n))
    return core.balance(Ka, Kb)


def d9():
    m, n, T = 3, 4, 4000
    rng = np.random.default_rng(9)
    C = tt(core.departure(core.kron_population(rng, m, n), 0.6, "wishart", rng))
    gen = torch.Generator().manual_seed(0)
    Z = torch.randn(T, m * n, generator=gen) @ spd_pow(C, 0.5)
    Gs = Z.reshape(T, n, m).transpose(1, 2).contiguous()
    X, Y = tt(rng.standard_normal((m, m)) + 1.5 * np.eye(m)), tt(rng.standard_normal((n, n)) + 1.5 * np.eye(n))
    s = torch.exp(torch.randn(T, generator=gen) * 1.5)       # per-sample gradient-norm spikes
    out = {}
    for w in ("gauss", "tyler", "student"):
        Ka, Kb = kron_m_estimator(Gs, w)
        Ga, Gb = kron_m_estimator(X @ Gs @ Y.T, w)
        eq = kron_distance((Ga, Gb), (X @ Ka @ X.T, Y @ Kb @ Y.T))
        Sa, Sb = kron_m_estimator(s[:, None, None] * Gs, w)
        sc = kron_distance((Sa, Sb), (Ka, Kb))
        out[w] = {"gl_equiv_err": eq, "per_sample_scale_shift": sc, "K": (Ka, Kb)}
    ff = flip_flop(C, m, n)
    gap_t = kron_distance(out["tyler"]["K"], ff)
    gap_g = kron_distance(out["gauss"]["K"], ff)
    ok = all(out[w]["gl_equiv_err"] < 1e-6 for w in out) and out["tyler"]["per_sample_scale_shift"] < 1e-6 \
        and out["gauss"]["per_sample_scale_shift"] > 1e-2
    check("D9 elliptical Kron M-estimators: GL⊗GL-equivariant; Tyler also per-sample-scale invariant", ok,
          "; ".join(f"{w}: GL err {out[w]['gl_equiv_err']:.0e}, shift under random per-sample norms {out[w]['per_sample_scale_shift']:.3f}" for w in out)
          + f"; Gaussian-sample gap to population fwd-KL point: Gauss {gap_g:.3f}, Tyler {gap_t:.3f}")
    RESULTS["D9"] = {w: {k: v for k, v in out[w].items() if k != "K"} for w in out}


# ---------------------------------------------------------------- D10: unified spectral stationarity
H_OF = {"fwd_kl": lambda z: z - 1, "rev_kl": lambda z: 1 - 1 / z, "jeffreys": lambda z: (z - 1 / z) / 2,
        "alpha_+0.5": lambda z: 2 * (z - 1) / (0.5 * z + 1.5), "stein": lambda z: 2 * (z - 1) / (z + 1),
        "alpha_-0.5": lambda z: 2 * (z - 1) / (1.5 * z + 0.5), "airm": lambda z: 2 * torch.log(z)}


def d10():
    """Kron stationarity of D = Σ f(λ(K⁻¹C)):  Tr_b h(Z) = 0 and Tr_a h(Z) = 0, Z = PCP, h(z) = z f'(z)."""
    m, n = 3, 4
    C, _ = perturbed(m, n, seed=21, eps=0.6, kind="wishart")
    worst = {}
    for name, h in H_OF.items():
        Ka, Kb, _ = fit_kron(DIV_BY_NAME[name], C, m, n)
        P = kron(spd_pow(Kb, -0.5), spd_pow(Ka, -0.5))
        Z = sym(P @ C @ P)
        HZ = core.spd_fn(Z, h)
        Z4 = HZ.reshape(n, m, n, m)
        tb = torch.einsum("kikj->ij", Z4)       # partial trace over the column (b) index: m×m
        ta = torch.einsum("kili->kl", Z4)       # over the row (a) index: n×n
        worst[name] = float(max(tb.abs().max(), ta.abs().max()) / HZ.abs().max())
    check("D10 spectral family stationarity: partial traces of h(PCP) vanish, h(z)=z f'(z)",
          max(worst.values()) < 1e-5, ", ".join(f"{k} {v:.0e}" for k, v in worst.items()))


# ---------------------------------------------------------------- D11: Gamma magnitude × angular direction
def d11():
    """The Gamma-radial (Kotz-type) Kron M-estimator interpolates forward KL ↔ Tyler by its fitted shape α."""
    m, n, T = 3, 4, 4000
    N = m * n
    rng = np.random.default_rng(11)
    C = tt(core.departure(core.kron_population(rng, m, n), 0.6, "wishart", rng))
    gen = torch.Generator().manual_seed(1)
    Z = torch.randn(T, N, generator=gen) @ spd_pow(C, 0.5)
    Gs = Z.reshape(T, n, m).transpose(1, 2).contiguous()
    X, Y = tt(rng.standard_normal((m, m)) + 1.5 * np.eye(m)), tt(rng.standard_normal((n, n)) + 1.5 * np.eye(n))
    streams = {"gaussian": Gs,
               "student_t2.5": Gs / torch.sqrt(torch.distributions.Chi2(2.5).sample((T,)) / 2.5)[:, None, None],
               "lognormal_norms": Gs * torch.exp(torch.randn(T, generator=gen) * 1.5)[:, None, None]}
    out = {}
    for name, S in streams.items():
        Kg = kron_m_estimator(S, "gamma", iters=200)
        Ka, Kb = Kg
        t = torch.einsum("tij,ik,tkl,lj->t", S, torch.linalg.inv(Ka), S, torch.linalg.inv(Kb))
        G2 = kron_m_estimator(X @ S @ Y.T, "gamma", iters=200)
        out[name] = {"alpha": gamma_shape(t), "alpha_gauss": N / 2,
                     "d_to_gauss": kron_distance(Kg, kron_m_estimator(S, "gauss", iters=200)),
                     "d_to_tyler": kron_distance(Kg, kron_m_estimator(S, "tyler", iters=200)),
                     "gl_equiv_err": kron_distance(G2, (X @ Ka @ X.T, Y @ Kb @ Y.T)),
                     "d_to_population": kron_distance(Kg, flip_flop(C, m, n))}
    # Under a non-Kronecker C the Gaussian magnitude is t = Σ λ_i χ²₁ with λ = λ(K⁻¹C) unequal, whose
    # moment-matched Gamma shape is (Σλ)²/(2Σλ²) < N/2: α̂ < N/2 measures the Kronecker misfit.
    Kf = flip_flop(C, m, n)
    lam = torch.linalg.eigvalsh(torch.linalg.solve(kron(Kf[1], Kf[0]), C))
    a_eff = float(lam.sum() ** 2 / (2 * (lam ** 2).sum()))
    out["gaussian"]["alpha_misfit_prediction"] = a_eff
    g, h = out["gaussian"], out["lognormal_norms"]
    ok = abs(g["alpha"] / a_eff - 1) < 0.1 and g["d_to_gauss"] < 0.02 and h["alpha"] < 1.5 \
        and h["d_to_tyler"] < h["d_to_gauss"] and all(o["gl_equiv_err"] < 1e-6 for o in out.values())
    check("D11 Gamma-magnitude × angular Kron estimator: Gaussian ⇒ α̂ = misfit shape (Σλ)²/2Σλ² and K ≈ Gaussian, heavy norms ⇒ α̂ small ⇒ Tyler; GL-equivariant", ok,
          "; ".join(f"{k}: α̂ {o['alpha']:.2f} (N/2={N / 2:.0f}), d→gauss {o['d_to_gauss']:.3f}, d→tyler {o['d_to_tyler']:.3f}, "
                    f"d→population {o['d_to_population']:.3f}, GL err {o['gl_equiv_err']:.0e}" for k, o in out.items())
          + f"; predicted Gaussian α from Kron misfit {a_eff:.2f}")
    RESULTS["D11"] = out


if __name__ == "__main__":
    which = sys.argv[1:] or ["d1_d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11"]
    for w in which:
        globals()[w]()
    print(f"\n{NPASS[0]}/{NPASS[1]} checks passed")
    path = os.path.join(OUT, "divergence_family_theory.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(json.loads(json.dumps(RESULTS, default=float)))
    json.dump(old, open(path, "w"), indent=1)
    print("saved", path)
