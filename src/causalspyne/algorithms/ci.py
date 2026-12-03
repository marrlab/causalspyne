"""Conditional-independence tests used by PC and FCI.

A test is a callable `test(x, y, S) -> bool` that returns True when x and y are judged independent given the set S.
  FisherZ(data, alpha)  the partial-correlation test for jointly Gaussian data (the test of the tutorial)
  DSeparationOracle(D)  the true answer for a DAG D: x _||_ y | S  iff  S d-separates x and y (used to check the algorithms)
"""
import numpy as np
from scipy.stats import norm


class FisherZ:
    """H0: partial correlation rho(x, y | S) = 0. r is read off the inverse of the sample covariance of (x, y, S); then
    z = (1/2) log((1 + r) / (1 - r)) * sqrt(n - |S| - 3) is approximately N(0, 1) under H0 and the p-value is 2 (1 - Phi(|z|)).
    Independent if p > alpha."""

    def __init__(self, data, alpha=0.05):
        data = np.asarray(data, dtype=float)
        self.n, self.cov, self.alpha, self.calls = len(data), np.corrcoef(data, rowvar=False), alpha, 0

    def pvalue(self, x, y, S=()):
        idx = [x, y] + sorted(S)
        P = np.linalg.pinv(self.cov[np.ix_(idx, idx)])
        r = float(np.clip(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), -0.999999, 0.999999))
        z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(max(self.n - len(S) - 3, 1))
        return 2 * (1 - norm.cdf(abs(z)))

    def __call__(self, x, y, S=()):
        self.calls += 1
        return self.pvalue(x, y, S) > self.alpha


class DSeparationOracle:
    """x _||_ y | S in the DAG D (bool matrix, D[i, j] = i -> j; latent nodes are simply not asked about): S d-separates x and y iff
    x and y are disconnected in the moral graph of the subgraph induced by the ancestors of {x, y} U S after removing S."""

    def __init__(self, D):
        self.D = np.asarray(D, dtype=bool)
        self.calls = 0

    def _ancestors(self, nodes):
        seen, stack = set(nodes), list(nodes)
        while stack:
            v = stack.pop()
            for u in np.flatnonzero(self.D[:, v]):
                if int(u) not in seen:
                    seen.add(int(u))
                    stack.append(int(u))
        return seen

    def __call__(self, x, y, S=()):
        self.calls += 1
        S = set(S)
        keep = sorted(self._ancestors({x, y} | S))
        moral = {v: set() for v in keep}
        for v in keep:
            pa = [int(u) for u in np.flatnonzero(self.D[:, v]) if int(u) in moral]
            for u in pa:
                moral[u].add(v); moral[v].add(u)
            for a in pa:
                for b in pa:
                    if a != b:
                        moral[a].add(b)
        seen, stack = {x}, [x]                              # search from x without entering S
        while stack:
            v = stack.pop()
            for u in moral[v]:
                if u not in seen and u not in S:
                    seen.add(u); stack.append(u)
        return y not in seen
