"""GES with the BIC score versus GES with the Bayesian (BGe) score on random linear Gaussian DAGs.
Metric: structural Hamming distance between the learned CPDAG and the true CPDAG (a pair of nodes counts 1 if its state
none / i->j / j->i / i-j differs). Usage: python examples/ges_bic_vs_bge.py [graphs]"""
import sys
import numpy as np
from causalspyne.algorithms import ges, dag_to_cpdag


def sim(W, n, rng):
    d, X, done = len(W), np.zeros((n, len(W))), []
    while len(done) < d:
        for j in range(d):
            if j not in done and all(i in done for i in np.flatnonzero(W[:, j])):
                X[:, j] = X @ W[:, j] + rng.standard_normal(n)
                done.append(j)
    return X


def cpdag_shd(A, B):
    d, k = len(A), 0
    for i in range(d):
        for j in range(i + 1, d):
            k += (A[i, j], A[j, i]) != (B[i, j], B[j, i])
    return k


def random_dag(d, edges, rng):
    order = rng.permutation(d)
    W = np.zeros((d, d))
    pairs = [(a, b) for a in range(d) for b in range(a + 1, d)]
    for t in rng.choice(len(pairs), edges, replace=False):
        a, b = pairs[t]
        W[order[a], order[b]] = rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
    return W


if __name__ == "__main__":
    graphs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    d, edges = 8, 8
    print(f"d={d}, {edges} edges, {graphs} random graphs; mean CPDAG-SHD to the true CPDAG (and standard error)")
    for n in (30, 100, 300, 1000):
        res = {"bic": [], "bge": []}
        for g in range(graphs):
            rng = np.random.default_rng(1000 * n + g)
            W = random_dag(d, edges, rng)
            X = sim(W, n, rng)
            truth = dag_to_cpdag(W != 0)
            for name in res:
                res[name].append(cpdag_shd(ges(X, score_name=name)[0], truth))
        print(f"n={n:5d}  " + "  ".join(f"{k}: {np.mean(v):5.2f} ± {np.std(v, ddof=1) / np.sqrt(graphs):.2f}" for k, v in res.items()), flush=True)
