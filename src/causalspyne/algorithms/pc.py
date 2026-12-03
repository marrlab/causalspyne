"""The PC algorithm (Spirtes, Glymour, Scheines) in its order-independent form ("PC-stable", Colombo and Maathuis 2014).

Input: a conditional-independence test (ci.py) and the number of nodes. Output: the CPDAG (conventions of pdag.py), the separating
sets and a trace of the steps. Phases:
 1. Skeleton. Start with the complete undirected graph. For l = 0, 1, 2, ...: for every adjacent pair (x, y) and every set S of l nodes
    from adj(x)\\{y} (and from adj(y)\\{x}): if x _||_ y | S remove the edge x - y and record sepset(x, y) = S. Adjacencies are frozen at the
    start of each level l, which makes the result independent of the order of the nodes. Stop when no node has more than l neighbours.
 2. V-structures. For every unshielded triple x - z - y (x, y not adjacent): if z is not in sepset(x, y) orient x -> z <- y.
 3. Meek's rules R1-R3 orient as many remaining edges as possible without creating new v-structures or cycles.
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from causalspyne.algorithms.pdag import meek


@dataclass
class PCResult:
    cpdag: np.ndarray
    sepsets: dict
    skeleton: np.ndarray
    log: list = field(default_factory=list)       # (phase, text) records


def skeleton_search(test, d, names=None, max_order=None):
    """Phase 1. Returns (skeleton [d, d] bool, sepsets {(x, y): S} for x < y, log)."""
    names = names or [f"x{i}" for i in range(d)]
    adj = ~np.eye(d, dtype=bool)
    sepsets, log, level = {}, [], 0
    while (max_order is None or level <= max_order) and (adj.sum(1) - 1 >= level).any():
        frozen = adj.copy()
        for x, y in itertools.combinations(range(d), 2):
            if not adj[x, y]:
                continue
            for a, b in ((x, y), (y, x)):
                pool = [int(v) for v in np.flatnonzero(frozen[a]) if v != b]
                for S in itertools.combinations(pool, level):
                    if test(x, y, S):
                        adj[x, y] = adj[y, x] = False
                        sepsets[(x, y)] = set(S)
                        log.append(("skeleton", f"l={level}: {names[x]} _||_ {names[y]} | {{{', '.join(names[s] for s in S)}}}: remove {names[x]} - {names[y]}"))
                        break
                if not adj[x, y]:
                    break
        level += 1
    return adj, sepsets, log


def orient_v_structures(skeleton, sepsets, names=None):
    """Phase 2. Returns the PDAG with the v-structures oriented (conflicting orientations are left undirected) and a log."""
    d = len(skeleton)
    names = names or [f"x{i}" for i in range(d)]
    A, log = skeleton.copy(), []
    into = {}
    for z in range(d):
        for x, y in itertools.combinations(np.flatnonzero(skeleton[z]), 2):
            if skeleton[x, y]:
                continue                                                # shielded triple
            if z not in sepsets[(min(x, y), max(x, y))]:
                for v in (x, y):
                    into.setdefault((int(v), z), 0)
                log.append(("v-structure", f"{names[x]} - {names[z]} - {names[y]} unshielded, {names[z]} not in sepset: {names[x]} -> {names[z]} <- {names[y]}"))
    for (a, z) in into:
        if not into.get((z, a)):                                         # skip edges oriented both ways (conflict)
            A[z, a] = False                                              # a -> z
    return A, log


def pc(test, d, names=None, max_order=None):
    skeleton, sepsets, log1 = skeleton_search(test, d, names, max_order)
    A, log2 = orient_v_structures(skeleton, sepsets, names)
    return PCResult(meek(A), sepsets, skeleton, log1 + log2)
