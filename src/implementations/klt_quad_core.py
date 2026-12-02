"""Reference implementation of Kronecker KLT-QUAD gradient whitening.

VENDORED for the HessianFree post "The KLT Objective Is Whitening Reweighted" from the
companion bundle of O. Pooladzandi's technical report "Kronecker KLT-QUAD Preconditioning"
(August 2026), file klt_quad_core.py, unchanged except for this header.  It is imported
by verify_klt_quad_identities.py and exp_klt_quad_figures.py to cross-check the
report's exact factorwise KLT error against this post's closed forms.


The fitted objective is the Appendix-H.3 online PCA/KLT criterion

    J(Q) = E[||Q^H Q g||_2^2] - 4 log |det Q|,

with a Kronecker factorization Q = kron(Q_d, ..., Q_1).  Every dense
factor Q_i is kept Hermitian positive definite with a congruence update.
The update uses ordinary gradients or momentum only; it does not require
Hessian-vector products.

This module is intentionally independent of the rest of psgd.py so that the
math can be unit-tested in isolation.  The companion patch adds the same core
routine to lixilinx/psgd_torch.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

Tensor = torch.Tensor


def _apply_factor_along_dim(x: Tensor, factor: Tensor, dim: int) -> Tensor:
    """Apply a diagonal vector or dense matrix along one tensor mode."""
    if x.ndim == 0:
        return factor * x

    if factor.ndim < 2:
        shape = [1] * x.ndim
        shape[dim] = factor.numel()
        return x * factor.reshape(shape)

    # y[out_i, ...] = sum_{in_i} factor[out_i, in_i] x[in_i, ...]
    y = torch.tensordot(factor, x, dims=([1], [dim]))
    return y.movedim(0, dim)


def apply_kron_preconditioner(q_factors: Sequence[Tensor], g: Tensor) -> Tensor:
    """Apply ``P = Q^H Q`` with ``Q = kron_i Q_i`` to ``g``.

    Dense QUAD factors are maintained Hermitian, so applying ``Q_i`` twice is
    algebraically the same as applying ``Q_i^H Q_i``.  We deliberately avoid
    materializing ``Q_i^H Q_i``: that would add an unnecessary O(n_i^3)
    matrix multiplication for every dense factor update.
    """
    if g.ndim == 0:
        if len(q_factors) != 1:
            raise ValueError("A scalar tensor must have exactly one factor.")
        q = q_factors[0]
        return q.conj() * q * g

    if len(q_factors) != g.ndim:
        raise ValueError(
            f"Expected one factor per tensor mode; got {len(q_factors)} "
            f"factors for a rank-{g.ndim} tensor."
        )

    x = g
    for dim, q in enumerate(q_factors):
        x = _apply_factor_along_dim(x, q, dim)
        x = _apply_factor_along_dim(x, q.H if q.ndim == 2 else q.conj(), dim)
    return x


def klt_objective(q_factors: Sequence[Tensor], g: Tensor) -> Tensor:
    """Evaluate the one-sample Kronecker KLT objective.

    ``J(Q; g) = ||Q^H Q g||^2 - 4 log |det Q|``.
    """
    x = apply_kron_preconditioner(q_factors, g)
    data_term = torch.real(torch.sum(x.conj() * x))

    if g.ndim == 0:
        q = q_factors[0]
        return data_term - 4 * torch.log(torch.abs(q))

    total_numel = g.numel()
    logdet_q = torch.zeros((), dtype=g.real.dtype, device=g.device)
    for dim, q in enumerate(q_factors):
        multiplicity = total_numel // g.shape[dim]
        if q.ndim < 2:
            logdet_q = logdet_q + multiplicity * torch.log(torch.abs(q)).sum()
        else:
            # Q_i is maintained HPD by a congruence update.
            sign, logabsdet = torch.linalg.slogdet(q)
            if torch.any(torch.real(sign) <= 0):
                raise ValueError("KLT-QUAD requires positive-determinant factors.")
            logdet_q = logdet_q + multiplicity * torch.real(logabsdet)

    return data_term - 4 * logdet_q


def _mode_cross(left: Tensor, right: Tensor, dim: int) -> Tensor:
    """Contract all modes except ``dim`` in ``left * right^H``.

    For a dense mode this is the matrix gradient of ``Y = Q X`` with
    respect to ``Q``.  Diagonal factors use ``_mode_diag_cross`` instead.
    """
    if left.ndim == 0:
        return left * right.conj()

    n_i = left.shape[dim]
    left_mat = left.movedim(dim, 0).reshape(n_i, -1)
    right_mat = right.movedim(dim, 0).reshape(n_i, -1)
    return left_mat @ right_mat.H


def _mode_diag_cross(left: Tensor, right: Tensor, dim: int) -> Tensor:
    """Diagonal of the mode cross-covariance without forming an n_i x n_i matrix."""
    product = left * right.conj()
    reduce_dims = tuple(axis for axis in range(left.ndim) if axis != dim)
    return product.sum(dim=reduce_dims) if reduce_dims else product


def klt_quad_local_errors(q_factors: Sequence[Tensor], g: Tensor) -> list[Tensor]:
    r"""Return the exact KLT gradients in factorwise QUAD coordinates.

    The fitted one-sample objective is

    ``J({Q_i}; g) = ||(kron_i Q_i)^H (kron_i Q_i) g||^2
                     - 4 sum_i (N / n_i) log det(Q_i)``.

    For factor ``Q_i``, use the HPD-preserving local perturbation

    ``Q_i(eps) = (I + eps S_i) Q_i (I + eps S_i)``, ``S_i = S_i^H``.

    This function returns ``E_i`` such that

    ``d J / d eps |_{0} = 8 Re <E_i, S_i>_F``.

    Dense factors are handled without forming ``P_i = Q_i^H Q_i``.  For each
    mode we recompute the tensor transformed by all *other* Kronecker factors,
    then reverse through the two occurrences of ``Q_i``.  This low-memory form
    keeps only O(1) gradient-sized temporaries.  For the matrix parameters that
    dominate transformer training (two Kronecker factors), it has the same
    number of mode products as the activation-caching reverse pass.

    In the diagonal or commuting case, ``E_i`` reduces to the residual used by
    the existing criterion-3 QUAD update.  Dense noncommuting factors receive
    the additional terms required by the Appendix-H.3 KLT objective.
    """
    if g.ndim == 0:
        if len(q_factors) != 1:
            raise ValueError("A scalar tensor must have exactly one factor.")
        q = q_factors[0]
        return [torch.real((q.conj() * q).square() * (g.conj() * g) - 1)]

    if len(q_factors) != g.ndim:
        raise ValueError(
            f"Expected one factor per tensor mode; got {len(q_factors)} "
            f"factors for a rank-{g.ndim} tensor."
        )

    # X = P G is shared by every factor gradient.
    x = apply_kron_preconditioner(q_factors, g)
    errors: list[Tensor] = []
    total_numel = g.numel()

    for dim, q in enumerate(q_factors):
        n_i = g.shape[dim]
        multiplicity = total_numel // n_i

        # Z_i applies every P_j except P_i.  Mode products commute, so we may
        # move the two Q_i applications to the end without changing X.
        z = g
        for other_dim, other_q in enumerate(q_factors):
            if other_dim == dim:
                continue
            z = _apply_factor_along_dim(z, other_q, other_dim)
            z = _apply_factor_along_dim(
                z, other_q.H if other_q.ndim == 2 else other_q.conj(), other_dim
            )

        middle = _apply_factor_along_dim(z, q, dim)

        # Reverse through X = Q_i (Q_i Z_i).  The two uses of Q_i contribute
        # separately to its Euclidean data-term gradient.
        adjoint_middle = 2 * _apply_factor_along_dim(
            x, q.H if q.ndim == 2 else q.conj(), dim
        )

        if q.ndim < 2:
            grad_second = 2 * _mode_diag_cross(x, middle, dim)
            grad_first = _mode_diag_cross(adjoint_middle, z, dim)
            grad_q = torch.real(grad_first + grad_second)
            errors.append(torch.real(q) * grad_q / 4 - multiplicity)
        else:
            grad_second = 2 * _mode_cross(x, middle, dim)
            grad_first = _mode_cross(adjoint_middle, z, dim)
            grad_q = grad_first + grad_second
            grad_q = 0.5 * (grad_q + grad_q.H)
            data_part = (q @ grad_q + grad_q @ q) / 8
            data_part = 0.5 * (data_part + data_part.H)
            eye = torch.eye(n_i, dtype=q.dtype, device=q.device)
            errors.append(data_part - multiplicity * eye)

    return errors

def _safe_local_scale(error: Tensor, multiplicity: int) -> Tensor:
    """Conservative O(n^2) upper bound for the local gradient norm."""
    if error.ndim < 2:
        data_part = error + multiplicity
        return torch.amax(torch.abs(data_part)) + multiplicity

    eye = torch.eye(error.shape[0], dtype=error.dtype, device=error.device)
    data_part = error + multiplicity * eye
    # For Hermitian A, ||A||_2 <= ||A||_infinity = max row absolute sum.
    return torch.amax(torch.sum(torch.abs(data_part), dim=1)) + multiplicity


@torch.no_grad()
def update_kron_klt_quad(
    q_factors: Sequence[Tensor],
    lipschitz: Sequence[Tensor],
    g: Tensor,
    *,
    lr: float = 0.1,
    beta_l: float = 0.9,
    damping: float = 1e-9,
    balance: bool = True,
) -> None:
    """In-place stochastic KLT-QUAD update for Kronecker factors.

    This API mirrors the core state update in ``psgd.py``.  ``lipschitz`` is a
    sequence of scalar tensors, one per factor.
    """
    if len(q_factors) != len(lipschitz):
        raise ValueError("q_factors and lipschitz must have the same length.")

    eps = torch.finfo(g.dtype).eps
    damping_tensor = damping + eps * g.abs()
    noisy_g = g + damping_tensor * torch.randn_like(g)
    errors = klt_quad_local_errors(q_factors, noisy_g)

    total_numel = g.numel()
    for dim, (q, l_est, error) in enumerate(zip(q_factors, lipschitz, errors)):
        n_i = 1 if g.ndim == 0 else g.shape[dim]
        multiplicity = total_numel // n_i
        ell = _safe_local_scale(error, multiplicity).to(l_est.dtype)
        updated_l = torch.maximum(beta_l * l_est + (1 - beta_l) * ell, ell)
        l_est.copy_(updated_l)

        alpha = lr / (2 * l_est)
        if q.ndim < 2:
            gain = 1 - alpha.to(error.dtype) * error
            q.mul_(gain * gain)
        else:
            eye = torch.eye(q.shape[0], dtype=q.dtype, device=q.device)
            a = eye - alpha.to(error.dtype) * error
            q_new = a @ q @ a
            q.copy_(0.5 * (q_new + q_new.H))

    if balance and len(q_factors) > 1:
        norms = [torch.max(torch.abs(q)) for q in q_factors]
        geometric_mean = torch.prod(torch.stack(norms)).pow(1 / len(norms))
        for q, norm in zip(q_factors, norms):
            q.mul_(geometric_mean / norm)


def current_quad_local_errors(q_factors: Sequence[Tensor], g: Tensor) -> list[Tensor]:
    """Reference residual used by the existing criterion-3 QUAD code."""
    x = apply_kron_preconditioner(q_factors, g)
    if g.ndim == 0:
        return [torch.real(x.conj() * x - 1)]

    errors: list[Tensor] = []
    total_numel = g.numel()
    for dim, q in enumerate(q_factors):
        n_i = g.shape[dim]
        multiplicity = total_numel // n_i
        x_mat = x.movedim(dim, 0).reshape(n_i, -1)
        gram = x_mat @ x_mat.H
        if q.ndim < 2:
            errors.append(torch.real(torch.diagonal(gram)) - multiplicity)
        else:
            eye = torch.eye(n_i, dtype=q.dtype, device=q.device)
            errors.append(gram - multiplicity * eye)
    return errors
