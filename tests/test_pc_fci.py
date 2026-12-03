import numpy as np

from causalspyne.algorithms import (pc, fci, FisherZ, DSeparationOracle, dag_to_cpdag, pag_to_string)
from causalspyne.algorithms.pag import ARROW, TAIL


def _random_dag(seed, lo=3, hi=8, p=0.4):
    r = np.random.default_rng(seed)
    d = int(r.integers(lo, hi))
    D = np.triu(r.random((d, d)) < p, 1)
    perm = r.permutation(d)
    return D[np.ix_(perm, perm)]


def _simulate(D, n, rng):
    d = len(D)
    W = D * rng.uniform(0.6, 1.2, (d, d)) * rng.choice([-1, 1], (d, d))
    X, done = np.zeros((n, d)), []
    while len(done) < d:
        for j in range(d):
            if j not in done and all(i in done for i in np.flatnonzero(D[:, j])):
                X[:, j] = X @ W[:, j] + rng.standard_normal(n)
                done.append(j)
    return X


def test_d_separation_oracle_on_chain_and_collider():
    chain = np.zeros((3, 3), bool)
    chain[0, 1] = chain[1, 2] = True
    o = DSeparationOracle(chain)
    assert not o(0, 2, ()) and o(0, 2, (1,))
    collider = np.zeros((3, 3), bool)
    collider[0, 1] = collider[2, 1] = True
    o = DSeparationOracle(collider)
    assert o(0, 2, ()) and not o(0, 2, (1,))


def test_fisher_z_detects_dependence_and_conditional_independence():
    rng = np.random.default_rng(0)
    chain = np.zeros((3, 3), bool)
    chain[0, 1] = chain[1, 2] = True
    t = FisherZ(_simulate(chain, 3000, rng), alpha=0.01)
    assert not t(0, 2, ()) and t(0, 2, (1,)) and not t(0, 1, (2,))


def test_pc_with_oracle_recovers_the_cpdag_exactly():
    for seed in range(80):
        D = _random_dag(seed)
        assert (pc(DSeparationOracle(D), len(D)).cpdag == dag_to_cpdag(D)).all()


def test_pc_on_data_three_nodes():
    rng = np.random.default_rng(1)
    collider = np.zeros((3, 3), bool)
    collider[0, 1] = collider[2, 1] = True
    res = pc(FisherZ(_simulate(collider, 3000, rng), alpha=0.01), 3)
    assert (res.cpdag == dag_to_cpdag(collider)).all() and res.sepsets[(0, 2)] == set()


def test_fci_collider_and_chain_without_latents():
    collider = np.zeros((3, 3), bool)
    collider[0, 1] = collider[2, 1] = True
    M, _, _ = fci(DSeparationOracle(collider), 3)
    assert pag_to_string(M) == "x0 o-> x1, x1 <-o x2"
    chain = np.zeros((3, 3), bool)
    chain[0, 1] = chain[1, 2] = True
    M, _, _ = fci(DSeparationOracle(chain), 3)
    assert pag_to_string(M) == "x0 o-o x1, x1 o-o x2"


def test_fci_orients_the_edge_after_a_collider_by_rule_r1():
    D = np.zeros((4, 4), bool)
    D[0, 1] = D[2, 1] = D[1, 3] = True                           # x0 -> x1 <- x2, x1 -> x3
    M, _, _ = fci(DSeparationOracle(D), 4)
    assert pag_to_string(M) == "x0 o-> x1, x1 <-o x2, x1 --> x3"


def test_fci_marks_are_sound_with_latent_variables():
    """Every arrowhead a *-> b means b is not an ancestor of a, every tail a --* b means a is an ancestor of b, in the true DAG."""
    for seed in range(60):
        r = np.random.default_rng(1000 + seed)
        D = _random_dag(1000 + seed, 5, 9, 0.35)
        d = len(D)
        latent = set(int(v) for v in r.choice(d, int(r.integers(0, 3)), replace=False))
        obs = [v for v in range(d) if v not in latent]
        R = np.eye(d, dtype=bool) | D
        for _ in range(d):
            R = R | (R.astype(int) @ R.astype(int) > 0)         # R[i, j]: i is an ancestor of j or i = j
        oracle = DSeparationOracle(D)
        M, _, _ = fci(lambda x, y, S: oracle(obs[x], obs[y], [obs[i] for i in S]), len(obs))
        for a in range(len(obs)):
            for b in range(len(obs)):
                if a == b or not M[a, b]:
                    continue
                if M[a, b] == ARROW:
                    assert not R[obs[b], obs[a]]
                if M[a, b] == TAIL:
                    assert R[obs[b], obs[a]]
