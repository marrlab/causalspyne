"""Partially directed graphs (PDAGs) and CPDAGs as numpy matrices.

Convention: A[i, j] = 1 and A[j, i] = 0 is the directed edge i -> j; A[i, j] = A[j, i] = 1 is the undirected edge i - j.
A CPDAG is the PDAG that represents a Markov equivalence class of DAGs: it has an undirected edge exactly where the class
contains DAGs with both orientations, and a directed edge where all DAGs agree.
"""
import itertools

import numpy as np


def parents(A, y):
    return {int(i) for i in np.flatnonzero(A[:, y]) if not A[y, i]}


def neighbours(A, y):
    """Undirected neighbours of y."""
    return {int(i) for i in np.flatnonzero(A[:, y]) if A[y, i]}


def adjacent(A, x, y):
    return bool(A[x, y] or A[y, x])


def dag_to_cpdag(D):
    """CPDAG of the Markov equivalence class of the DAG D: keep the skeleton, orient the v-structures a -> c <- b
    (a, b not adjacent), then close under Meek's rules R1-R3."""
    D = np.asarray(D).astype(bool)
    d = len(D)
    skeleton = D | D.T
    A = skeleton.copy()
    for c in range(d):
        for a, b in itertools.combinations(np.flatnonzero(D[:, c]), 2):
            if not skeleton[a, b]:
                A[c, a] = A[c, b] = False                     # a -> c <- b
    return meek(A)


def meek(A):
    """Orient undirected edges by Meek's rules R1-R3 until nothing changes."""
    A = np.asarray(A).astype(bool).copy()
    d = len(A)
    changed = True
    while changed:
        changed = False
        for b in range(d):
            for c in range(d):
                if not (A[b, c] and A[c, b]):
                    continue                                   # only undirected b - c can be oriented to b -> c
                directed_into_b = [a for a in range(d) if A[a, b] and not A[b, a]]
                # R1: a -> b - c and a, c not adjacent  =>  b -> c
                r1 = any(a != c and not (A[a, c] or A[c, a]) for a in directed_into_b)
                # R2: b -> k -> c and b - c  =>  b -> c
                r2 = any(A[b, k] and not A[k, b] and A[k, c] and not A[c, k] for k in range(d))
                # R3: b - k1 -> c, b - k2 -> c, k1, k2 not adjacent, b - c  =>  b -> c
                ks = [k for k in range(d) if A[b, k] and A[k, b] and A[k, c] and not A[c, k]]
                r3 = any(not (A[k1, k2] or A[k2, k1]) for k1, k2 in itertools.combinations(ks, 2))
                if r1 or r2 or r3:
                    A[c, b] = False                            # b -> c
                    changed = True
    return A


def pdag_to_dag(P):
    """A DAG that is a consistent extension of the PDAG P (same skeleton, same v-structures, same directed edges), by the
    algorithm of Dor and Tarsi: repeatedly pick a node x that is a sink (no outgoing directed edge) whose undirected neighbours
    are adjacent to all other nodes adjacent to x, orient its undirected edges into x, and remove x. Returns None if P has no extension."""
    P = np.asarray(P).astype(bool).copy()
    d = len(P)
    D = np.zeros((d, d), dtype=bool)
    alive = set(range(d))
    while alive:
        for x in sorted(alive):
            if any(P[x, y] and not P[y, x] for y in alive):    # x has an outgoing directed edge
                continue
            nb = [y for y in alive if P[x, y] and P[y, x]]
            adj = [y for y in alive if y != x and (P[x, y] or P[y, x])]
            if all(P[z, y] or P[y, z] for y in nb for z in adj if z != y):
                for y in adj:
                    D[y, x] = True                             # y -> x (directed or oriented undirected)
                alive.remove(x)
                break
        else:
            return None
    return D


def pdag_to_cpdag(P):
    D = pdag_to_dag(P)
    if D is None:
        raise ValueError("the PDAG has no consistent DAG extension")
    return dag_to_cpdag(D)


def cpdag_to_string(A, names=None):
    """Edges of a PDAG as text, e.g. 'x0 -> x1, x1 - x2'."""
    A = np.asarray(A).astype(bool)
    names = names or [f"x{i}" for i in range(len(A))]
    out = []
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            if A[i, j] and A[j, i]:
                out.append(f"{names[i]} - {names[j]}")
            elif A[i, j]:
                out.append(f"{names[i]} -> {names[j]}")
            elif A[j, i]:
                out.append(f"{names[j]} -> {names[i]}")
    return ", ".join(out) if out else "(no edges)"
