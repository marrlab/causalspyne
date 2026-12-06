import numpy as np

from causalspyne.algorithms import ges, dag_to_cpdag, pdag_to_dag
from causalspyne.algorithms.pdag import cpdag_to_string


def _sim(W, n, rng):
    d, X, done = len(W), np.zeros((n, len(W))), []
    while len(done) < d:
        for j in range(d):
            if j not in done and all(i in done for i in np.flatnonzero(W[:, j])):
                X[:, j] = X @ W[:, j] + rng.standard_normal(n)
                done.append(j)
    return X


def test_cpdag_of_chain_and_collider():
    chain = np.zeros((3, 3), bool)
    chain[0, 1] = chain[1, 2] = True
    assert cpdag_to_string(dag_to_cpdag(chain)) == "x0 - x1, x1 - x2"
    reverse = chain.T
    assert (dag_to_cpdag(reverse) == dag_to_cpdag(chain)).all()                  # Markov equivalent
    collider = np.zeros((3, 3), bool)
    collider[0, 1] = collider[2, 1] = True
    assert cpdag_to_string(dag_to_cpdag(collider)) == "x0 -> x1, x2 -> x1"


def test_pdag_to_dag_is_a_consistent_extension():
    P = dag_to_cpdag(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], bool))
    D = pdag_to_dag(P)
    assert D is not None and (dag_to_cpdag(D) == P).all()
    bad = np.zeros((4, 4), bool)                                                  # undirected 4-cycle has no extension
    for i in range(4):
        bad[i, (i + 1) % 4] = bad[(i + 1) % 4, i] = True
    assert pdag_to_dag(bad) is None


def test_ges_recovers_three_node_classes():
    rng = np.random.default_rng(0)
    for edges in (((0, 1, .8), (1, 2, .7)), ((0, 1, .8), (2, 1, .9)), ((0, 1, .8), (1, 2, .7), (0, 2, .6))):
        W = np.zeros((3, 3))
        for i, j, w in edges:
            W[i, j] = w
        A, steps = ges(_sim(W, 5000, rng))
        assert (A == dag_to_cpdag(W != 0)).all()
        assert steps and all(s.delta > 0 for s in steps)


def test_ges_empty_graph_for_independent_data():
    A, steps = ges(np.random.default_rng(1).standard_normal((2000, 4)))
    assert not A.any() and steps == []


def test_bge_recovers_collider_and_chain():
    rng = np.random.default_rng(0)
    W = np.zeros((3, 3)); W[0, 1] = W[2, 1] = 0.9
    A, _ = ges(_sim(W, 500, rng), score_name="bge")
    assert (A == dag_to_cpdag(W != 0)).all()
    W = np.zeros((3, 3)); W[0, 1] = W[1, 2] = 0.9
    A, _ = ges(_sim(W, 500, rng), score_name="bge")
    assert (A == dag_to_cpdag(W != 0)).all()
