"""Greedy Equivalence Search (Chickering, 2002) with the BIC score of a linear Gaussian model.

GES searches over Markov equivalence classes (CPDAGs) instead of DAGs. Start with the empty graph.
Forward phase: repeatedly apply the best score-improving Insert(X, Y, T): add the edge X -> Y (X, Y not adjacent) and orient the
edges T - Y into Y (T a set of undirected neighbours of Y not adjacent to X), if the operator is valid. Backward phase: the same
with Delete(X, Y, H): remove the edge between X and Y and orient the edges Y - h, X - h (h in H) away from Y and X.
After each operator the PDAG is converted to the CPDAG of its class. Validity conditions and score differences are those of
Chickering's Theorems 15 and 17; the score is decomposable, so only the local score of Y changes.
"""
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from causalspyne.algorithms.pdag import (parents, neighbours, adjacent, pdag_to_cpdag, cpdag_to_string)


def bic_local_score(cov, n, y, pa, penalty=1.0):
    """Gaussian BIC (higher is better) of node y with parent set pa: -n/2 log(residual variance) - penalty * |pa|/2 log n.
    Terms that do not depend on pa are dropped; it is score equivalent. cov: sample covariance of the data."""
    pa = sorted(pa)
    if pa:
        beta = np.linalg.solve(cov[np.ix_(pa, pa)], cov[pa, y])
        resid = cov[y, y] - cov[pa, y] @ beta
    else:
        resid = cov[y, y]
    return -0.5 * n * np.log(max(resid, 1e-12)) - penalty * 0.5 * len(pa) * np.log(n)


def make_bge_local_score(cov, n, mean=None, alpha_mu=1.0, alpha_w=None):
    """Bayesian Gaussian equivalent (BGe, Geiger and Heckerman 2002) local score, in the form of Kuipers, Moffa and Heckerman (2014):
    the log marginal likelihood of node y given parents pa, with a normal-Wishart prior (mean 0, T0 = t I,
    t = alpha_mu (alpha_w - d - 1) / (alpha_mu + 1)). Terms that do not depend on pa are dropped. It is score equivalent and, with a
    uniform graph prior, the log posterior up to a constant, so differences of scores are log posterior odds of the two graphs.
    cov: sample covariance (divisor n); mean: sample mean (default zero, i.e. centred data)."""
    d = len(cov)
    alpha_w = d + 2.0 if alpha_w is None else alpha_w
    mean = np.zeros(d) if mean is None else np.asarray(mean, dtype=float)
    t = alpha_mu * (alpha_w - d - 1.0) / (alpha_mu + 1.0)
    R = t * np.eye(d) + n * cov + (alpha_mu * n / (alpha_mu + n)) * np.outer(mean, mean)

    def log_c(l, a):
        i = np.arange(1, l + 1)
        return -0.5 * a * l * np.log(2.0) - 0.25 * l * (l - 1) * np.log(np.pi) - gammaln(0.5 * (a + 1 - i)).sum()

    def subset_score(Z):
        Z, l = sorted(Z), len(Z)
        if l == 0:
            return 0.0
        TZ, RZ = t * np.eye(l), R[np.ix_(Z, Z)]
        return (0.5 * l * np.log(alpha_mu / (alpha_mu + n)) + log_c(l, alpha_w) - log_c(l, alpha_w + n)
                + 0.5 * (alpha_w - d + l) * np.linalg.slogdet(TZ)[1] - 0.5 * (alpha_w + n - d + l) * np.linalg.slogdet(RZ)[1])

    def local(cov_, n_, y, pa, penalty=1.0):
        pa = sorted(pa)
        return subset_score(pa + [y]) - subset_score(pa)
    return local


@dataclass
class GESStep:
    phase: str          # 'forward' or 'backward'
    operator: str       # e.g. 'Insert(x0, x1, T={x2})'
    delta: float        # score improvement
    cpdag: np.ndarray   # CPDAG after the step


def _semi_directed_reachable(A, source, target, blocked):
    """Is there a semi-directed path source ~> target (every edge directed forward or undirected) that avoids `blocked`?"""
    seen, stack = {source}, [source]
    while stack:
        u = stack.pop()
        for v in range(len(A)):
            if A[u, v] and v not in seen and v not in blocked:     # u -> v or u - v
                if v == target:
                    return True
                seen.add(v)
                stack.append(v)
    return False


def _is_clique(A, nodes):
    return all(adjacent(A, a, b) for a, b in itertools.combinations(sorted(nodes), 2))


def _subsets(s):
    s = sorted(s)
    for k in range(len(s) + 1):
        yield from (set(c) for c in itertools.combinations(s, k))


def _insert(A, x, y, T):
    B = A.copy()
    B[x, y], B[y, x] = True, False
    for t in T:
        B[t, y], B[y, t] = True, False
    return B


def _delete(A, x, y, H):
    B = A.copy()
    B[x, y] = B[y, x] = False
    for h in H:
        B[y, h], B[h, y] = True, False                             # y -> h
        if B[x, h] and B[h, x]:
            B[x, h], B[h, x] = True, False                         # x -> h
    return B


def insert_candidates(A, score, names):
    """All valid Insert operators on the CPDAG A as (delta, label, PDAG); delta may be negative."""
    d, out = len(A), []
    for x in range(d):
        for y in range(d):
            if x == y or adjacent(A, x, y):
                continue
            nb_y = neighbours(A, y)
            na = {z for z in nb_y if adjacent(A, z, x)}
            pa_y = parents(A, y)
            for T in _subsets(nb_y - na):
                S = na | T
                if not _is_clique(A, S) or _semi_directed_reachable(A, y, x, S):
                    continue
                delta = score(y, S | pa_y | {x}) - score(y, S | pa_y)
                out.append((delta, f"Insert({names[x]}, {names[y]}, T={{{', '.join(names[t] for t in sorted(T))}}})", _insert(A, x, y, T)))
    return out


def delete_candidates(A, score, names):
    """All valid Delete operators on the CPDAG A as (delta, label, PDAG)."""
    d, out = len(A), []
    for x in range(d):
        for y in range(d):
            if x == y or not A[x, y]:                              # x -> y or x - y
                continue
            nb_y = neighbours(A, y)
            na = {z for z in nb_y if adjacent(A, z, x)}
            pa_y = parents(A, y)
            for H in _subsets(na):
                S = na - H
                if not _is_clique(A, S):
                    continue
                delta = score(y, S | (pa_y - {x})) - score(y, S | pa_y | {x})
                out.append((delta, f"Delete({names[x]}, {names[y]}, H={{{', '.join(names[h] for h in sorted(H))}}})", _delete(A, x, y, H)))
    return out


def _best(candidates):
    positive = [c for c in candidates if c[0] > 0]
    return max(positive, key=lambda c: c[0]) if positive else None


def ges(data=None, cov=None, n=None, penalty=1.0, names=None, verbose=False, score_name="bic", mean=None):
    """Run GES on data [n, d] (or a covariance matrix `cov` and the sample size `n`). score_name: "bic" or "bge" (Bayesian score, see make_bge_local_score). Returns (cpdag, steps): the CPDAG of the
    final equivalence class (bool matrix, convention of pdag.py) and the list of GESStep records (one per applied operator)."""
    if cov is None:
        data = np.asarray(data, dtype=float)
        n, cov, mean = len(data), np.cov(data, rowvar=False, bias=True), data.mean(0)
    local_score = bic_local_score if score_name == "bic" else make_bge_local_score(cov, n, mean)
    d = len(cov)
    names = names or [f"x{i}" for i in range(d)]
    cache = {}

    def score(y, pa):
        key = (y, frozenset(pa))
        if key not in cache:
            cache[key] = local_score(cov, n, y, pa, penalty)
        return cache[key]

    A, steps = np.zeros((d, d), dtype=bool), []
    for phase, candidates in (("forward", insert_candidates), ("backward", delete_candidates)):
        while True:
            move = _best(candidates(A, score, names))
            if move is None:
                break
            delta, label, P = move
            A = pdag_to_cpdag(P)
            steps.append(GESStep(phase, label, float(delta), A.copy()))
            if verbose:
                print(f"{phase:8s} {label:28s} +{delta:9.2f}  ->  {cpdag_to_string(A, names)}")
    return A, steps
