import math
import numpy as np
import scipy
from scipy.stats import ksone, ks_1samp, norm
from scipy.special import betaincinv
from scipy.optimize import bisect
import pandas as pd
from dataclasses import asdict, dataclass
from torch.utils.data import TensorDataset
import crossprob
import torch
from bisect import bisect_left
import argparse
from argparse import Namespace
import os
import pickle as pkl
from var_control.utils import *
from typing import Callable
import numpy.typing as npt
from typing import Callable, Optional, Iterable, List, Tuple, Dict, Any
import time

from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import norm
SCIPY_AVAILABLE = True


def mean_quantile_weight(p):
    return 1.0

def cvar_quantile_weight(p, beta_min):
    if p >= beta_min:
        return 1.0 / (1.0 - beta_min)
    else:
        return 0.0
    
def interval_quantile_weight(p, beta_min, beta_max):
    if beta_min <= p and p <= beta_max:
        return 1.0 / (beta_max - beta_min)
    else:
        return 0.0
    
def integrate_quantiles_orign(X, b, beta_min=0.0, beta_max=1.0):
    dist_max = 1.0
    X_sorted = np.sort(X, axis=-1)

    b_lower = np.concatenate([np.zeros(1), b], -1)
    b_upper = np.concatenate([b, np.ones(1)], -1)
    
    b_lower = np.maximum(b_lower, beta_min)
    b_upper = np.maximum(b_upper, b_lower)
    
    b_upper = np.minimum(b_upper, beta_max)
    b_lower = np.minimum(b_upper, b_lower)

    heights = b_upper - b_lower

    widths = np.concatenate([X_sorted, np.full((X_sorted.shape[0], 1), dist_max)], -1)

    return np.sum(heights * widths, -1) / (beta_max - beta_min)


def integrate_quantiles(
    a_values,
    phi
) -> np.ndarray:
    a_values = np.asarray(a_values, dtype=float)
    _, m = a_values.shape

    rank_weights = integral_phi_on_grid(phi, m)
    rank_weights = np.asarray(rank_weights, dtype=float)

    a_sort = np.sort(a_values, axis=1)

    output = rank_weights @ a_sort.T

    return output


def ks_bound(n, delta):
    i = np.arange(1, n + 1)
    c = scipy.stats.ksone.isf(delta, n=n)
    return np.clip(i / n - c, 0.0, 1.0)


def ecdf(xs, data):
    return np.mean(np.expand_dims(data, -1) <= xs, -2)


@dataclass(frozen=True)
class OrderStatsBound:
    q: npt.ArrayLike
    delta: float
        
    @property
    def n(self) -> int:
        return self.q.shape[0]
        
    def __post_init__(self):
        assert self.q.ndim == 1, "q must be 1d"
        assert (0 <= np.min(self.q)) and (np.max(self.q) <= 1.0), "elements of q must be in [0, 1]"
        assert np.all((self.q[1:] - self.q[:-1]) >= 0.0), "elements of q must be monotone nondecreasing"
        assert 0 <= self.delta <= 1, "delta must be in [0, 1]"


def bisect_proposal(proposal : Callable, delta : float):
    def f(c):
        return crossprob.ecdf1_new_b(proposal(c)) - (1 - delta)
    
    c_opt = scipy.optimize.bisect(f, 0.0, 1.0)
    
    return OrderStatsBound(proposal(c_opt), delta)


def sequential_proposal(proposal: Callable, delta: float, step: float = 1e-3):
    def f(c):
        return crossprob.ecdf1_new_b(proposal(c)) - (1 - delta)

    c = 0.0
    while c <= 1.0:
        if f(c) >= 0:
            return OrderStatsBound(proposal(c), delta)
        c += step

    raise ValueError("No c satisfying the conditions was found in the interval [0, 1]. Please check step or proposal.")


def berk_jones(n : int, delta : float) -> OrderStatsBound:
    def proposal(c : float):
        i = np.arange(1, n + 1)
        return scipy.special.betaincinv(i, n - i + 1, c)
    
    return bisect_proposal(proposal, delta).q

def berk_jones_trunc(n : int, delta : float, k : int) -> OrderStatsBound:
    def proposal(c : float):
        i = np.arange(1, n + 1)
        b = scipy.special.betaincinv(i, n - i + 1, c)
        b[:k] = 0.0
        return b
    
    return bisect_proposal(proposal, delta)

def berk_jones_trunc2(n : int, delta : float, k_min : int, k_max : int) -> OrderStatsBound:
    assert k_max > k_min, "k_max must be greater than k_min. got {:f}, {:f}".format(k_min, k_max)
    def proposal(c : float):
        i = np.arange(1, n + 1)
        b = scipy.special.betaincinv(i, n - i + 1, c)
        b[:k_min] = 0.0
        b[k_max:] = b[k_max-1]
        return b
    
    return bisect_proposal(proposal, delta)    

def berk_jones_one_sided(n : int, delta : float, q_min : float) -> OrderStatsBound:
    def get_bound(k):
        return berk_jones_trunc(n, delta, k)
    
    k_opt = bisect_left(
        np.arange(n).tolist(),
        q_min,
        key=lambda k: get_bound(k).q[k]
    )
    
    return get_bound(k_opt).q

def berk_jones_two_sided(n : int, delta : float, q_min : float, q_max : float) -> OrderStatsBound:
    def get_bound(k):
        return berk_jones_trunc(n, delta, k)
    
    k_min_opt = bisect_left(
        np.arange(n).tolist(),
        q_min,
        key=lambda k: get_bound(k).q[k]
    )
    
    def get_bound2(k_max):
        return berk_jones_trunc2(n, delta, k_min_opt, k_max)
        
    def key_fun(k):
        k_clip = max(k_min_opt+1, k)
        return get_bound2(k_clip).q[k_clip]
        
    k_max_opt = bisect_left(
        np.arange(n).tolist(),
        q_max,
        key=key_fun
    )
    
    return get_bound2(k_max_opt).q

def integral_phi_on_grid(
    phi: Callable[[float], float],
    m: int,
) -> np.ndarray:
    weights = np.empty(m, dtype=float)

    for j in range(1, m + 1):
        a = (j - 1) / m
        b = j / m
        weights[j - 1] = quad(phi, a, b, limit=200)[0]
    return weights


def check_phi(phi: Callable[[float], float], tol: float = 1e-8):
    xs = np.linspace(0.0, 1.0, 1001)
    ys = np.array([phi(x) for x in xs], dtype=float)

    if np.any(ys < -tol):
        raise ValueError("phi(p) must satisfy phi(p) >= 0.")

    if SCIPY_AVAILABLE:
        total = quad(phi, 0.0, 1.0, limit=200)[0]
    else:
        total = np.trapz(ys, xs)

    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"phi must satisfy ∫_0^1 phi(p)dp = 1; the current integral value is {total:.10f}")


def sort_values_and_alpha(
    a_values: np.ndarray,
    alpha: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.argsort(a_values)
    return a_values[idx], alpha[idx]


def risk_from_counts_matrix_multi(
    counts: np.ndarray,
    a_values: np.ndarray,
    rank_weights: np.ndarray
) -> np.ndarray:
    counts = np.asarray(counts, dtype=int)
    a_values = np.asarray(a_values, dtype=float)
    rank_weights = np.asarray(rank_weights, dtype=float)
    N, H = a_values.shape

    m = rank_weights.shape[0]

    prefix = np.empty(m + 1, dtype=float)
    prefix[0] = 0.0
    prefix[1:] = np.cumsum(rank_weights)

    ends = np.cumsum(counts, axis=1)
    starts = ends - counts

    block_weights = prefix[ends] - prefix[starts]

    risks = block_weights @ a_values.T

    return risks


def multinomial_rowwise_numpy(
    rng: np.random.Generator,
    n: int,
    p: np.ndarray
) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 2:
        raise ValueError("p must be a two-dimensional array with shape (S, N).")

    S, N = p.shape
    counts = np.zeros((S, N), dtype=int)

    remaining_n = np.full(S, n, dtype=int)
    remaining_p = np.ones(S, dtype=float)

    for j in range(N - 1):
        prob_j = np.divide(
            p[:, j],
            remaining_p,
            out=np.zeros_like(p[:, j]),
            where=remaining_p > 0
        )
        prob_j = np.clip(prob_j, 0.0, 1.0)

        draw_j = rng.binomial(remaining_n, prob_j)
        counts[:, j] = draw_j

        remaining_n = remaining_n - draw_j
        remaining_p = remaining_p - p[:, j]

    counts[:, -1] = remaining_n
    return counts


def polya_urn_risk_samples_mc_numpy(
    m: int,
    a_values: List[float],
    phi: Callable[[float], float],
    n_sim: int = 1000,
    seed: Optional[int] = None,
) -> np.ndarray:
    a_values = np.asarray(a_values, dtype=float)
    H, N = a_values.shape

    alpha = np.ones(N, dtype=float)

    rank_weights = integral_phi_on_grid(phi, m)

    rng = np.random.default_rng(seed)

    theta = rng.dirichlet(alpha, size=n_sim)

    counts = rng.multinomial(m, theta)

    risks = risk_from_counts_matrix_multi(counts, a_values, rank_weights)
    return risks


def polya_urn_result_mc_numpy(
    m: int,
    a_values,
    phi: Callable[[float], float],
    n_sim: int = 10000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    a_values = np.asarray(a_values, dtype=float)

    risks = polya_urn_risk_samples_mc_numpy(
        m=m,
        a_values=a_values,
        phi=phi,
        n_sim=n_sim,
        seed=seed,
    )

    estimate = risks.mean(axis=0)

    return estimate


def polya_urn_risk_quantile_mc_numpy(
    m: int,
    a_values: List[float],
    phi: Callable[[float], float],
    delta: float,
    n_sim: int = 10000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    level = 1.0 - delta
    risks = polya_urn_risk_samples_mc_numpy(
        m=m,
        a_values=a_values,
        phi=phi,
        n_sim=n_sim,
        seed=seed,
    )

    q = np.quantile(risks, level, axis=0, method="higher")

    return q


def distortion_risk_control(X_sort, beta_lo, delta):
    X_sort = np.asarray(X_sort, dtype=float)
    var_r_lambda = np.percentile(X_sort, beta_lo * 100, axis=1)
    var_expanded = var_r_lambda[:, None]
    empirical_risk = integrate_quantiles(
        torch.Tensor(X_sort),
        phi_es(beta_lo, 1)
    )

    max_values = np.maximum(X_sort, var_expanded)
    sigma_lambda = np.std(max_values, axis=1) / (1 - beta_lo)

    risks = empirical_risk + norm.ppf(1-delta) * sigma_lambda / np.sqrt(X_sort.shape[1])
    return risks


def distortion_risk_control_var(X_sort, beta_lo, beta_hi, delta):
    X_sort = np.asarray(X_sort, dtype=float)
    empirical_risk = integrate_quantiles(
        torch.Tensor(X_sort),
        phi_es(beta_lo, beta_hi)
    )
    
    def bootstrap_percentile(data, percent, B=100, random_state=None):
        data = np.asarray(data)
        n_rows, n_cols = data.shape
        rng = np.random.default_rng(random_state)
        stats = np.empty((B, n_rows), dtype=float)
        row_idx = np.arange(n_rows)[:, None]
        for b in range(B):
            col_idx = rng.integers(0, n_cols, size=(n_rows, n_cols))
            sample = data[row_idx, col_idx]
            stats[b] = np.percentile(sample, percent, axis=1)

        return np.var(stats, axis=0, ddof=1)

    sigma_lambda = bootstrap_percentile(X_sort, beta_lo * 100, B=1000)

    risks = empirical_risk + norm.ppf(1-delta) * np.sqrt(sigma_lambda) / np.sqrt(X_sort.shape[1])
    return risks


def invert_lcb(t, lcb, beta_vals):
    inds = np.apply_along_axis(np.searchsorted, 1, lcb, beta_vals)
    t_len = t.shape[0]

    return np.where(inds == t_len, np.inf, t[np.minimum(t_len - 1, inds)])


class Bound:
    def __init__(self, name, bound_fn, p_ignore=None):
        self.name = name
        self.bound_fn = bound_fn
        self.p_ignore = p_ignore
        self.b = None


def phi_es(beta_lo: float, beta_hi : float) -> Callable[[float], float]:
    def _phi(p: float) -> float:
        return 1.0 / (beta_hi - beta_lo) if beta_lo <= p <= beta_hi else 0.0

    return _phi


def test_probability(test_batch_loss, alpha, n_test_datapoints, beta_lo, beta_hi, test_time=100):
    test_batch_loss_sorted, _ = torch.sort(test_batch_loss)
    test_pro = 0
    rand_idx = torch.stack([
        torch.randperm(test_batch_loss_sorted.size(0), device=test_batch_loss_sorted.device)[:n_test_datapoints].sort().values
        for _ in range(test_time)
    ])
    loss_sampled = test_batch_loss_sorted[rand_idx]
    output = integrate_quantiles(
        torch.Tensor(loss_sampled),
        phi_es(beta_lo, beta_hi)
    )
    test_pro = np.sum(output <= alpha)

    return test_pro / test_time
