"""The FCI algorithm (Spirtes, Meek, Richardson 1999; completeness: Zhang 2008) for data with possible latent confounders,
without selection bias. Output: a PAG (pag.py) that represents the Markov equivalence class of maximal ancestral graphs.

Steps (names as in the tutorial docs/pc_fci_tutorial.tex):
 1. Adjacency search as in PC (pc.skeleton_search): adjacencies and sepsets.
 2. Orient with rule R0 (unshielded colliders) on the graph of circle edges.
 3. For every pair of adjacent nodes (x, y) test conditional independence given subsets of Possible-D-Sep(x) and Possible-D-Sep(y)
    (nodes that can be reached on a path whose inner nodes are colliders or lie on a triangle). Remove edges and update sepsets.
    This step is needed because with latent confounders the true separating set need not lie among the neighbours.
 4. Reset all marks to circles on the final skeleton, re-apply R0 with the new sepsets, then apply the rules R1-R4 and R8-R10 until
    nothing changes. (R5-R7 only matter with selection bias and are not implemented.)
"""
import itertools

import numpy as np

from causalspyne.algorithms.pag import (NONE, CIRCLE, ARROW, TAIL, adjacent, complete_circle_graph, skeleton_to_pag, pag_to_string)
from causalspyne.algorithms.pc import skeleton_search


def orient_r0(M, sepsets):
    """Rule R0: for an unshielded triple a *-* c *-* b (a, b not adjacent) with c not in sepset(a, b): a *-> c <-* b."""
    d, changed = len(M), False
    for c in range(d):
        for a, b in itertools.combinations([v for v in range(d) if adjacent(M, v, c)], 2):
            if not adjacent(M, a, b) and c not in sepsets[(min(a, b), max(a, b))]:
                for v in (a, b):
                    if M[v, c] != ARROW:
                        M[v, c], changed = ARROW, True
    return changed


def possible_d_sep(M, x):
    """Possible-D-Sep(x): v != x such that some path x = v0, v1, ..., vk = v has, for every inner node vi, either a collider
    v(i-1) *-> vi <-* v(i+1) or a triangle (v(i-1) and v(i+1) adjacent)."""
    d, found = len(M), set()
    seen = set()
    stack = [(x, v) for v in range(d) if adjacent(M, x, v)]
    while stack:
        prev, cur = stack.pop()
        if (prev, cur) in seen:
            continue
        seen.add((prev, cur))
        found.add(cur)
        for nxt in range(d):
            if nxt in (prev, cur) or not adjacent(M, cur, nxt):
                continue
            if (M[prev, cur] == ARROW and M[nxt, cur] == ARROW) or adjacent(M, prev, nxt):
                stack.append((cur, nxt))
    found.discard(x)
    return found


def _pd_edge(M, a, b):
    """a -> b, a o-> b or a o-o b: potentially directed from a to b."""
    return adjacent(M, a, b) and M[b, a] != ARROW and M[a, b] != TAIL


def _uncovered_pd_paths(M, start, end, first_not_adjacent_to=None):
    """All uncovered potentially directed paths start = v0, v1, ..., vk = end (every triple v(i-1), vi, v(i+1) has v(i-1), v(i+1) nonadjacent)."""
    out = []

    def extend(path):
        u = path[-1]
        for v in range(len(M)):
            if v in path or not _pd_edge(M, u, v):
                continue
            if len(path) >= 2 and adjacent(M, path[-2], v):
                continue
            if v == end:
                out.append(path + [v])
            else:
                extend(path + [v])
    extend([start])
    return out


def _discriminating_paths(M, beta, gamma):
    """Discriminating paths <theta, ..., alpha, beta, gamma> for beta: theta not adjacent to gamma, every node strictly between theta and
    beta is a collider on the path and a parent of gamma. Yields (path as a list from theta to gamma)."""
    results = []

    def extend(path):                                   # path = [..., a, beta, gamma] growing to the left
        a = path[0]
        nxt = path[1]
        for t in range(len(M)):
            if t in path or not adjacent(M, t, a) or M[t, a] != ARROW or M[nxt, a] != ARROW:
                continue                                # need t *-> a <-* nxt, a collider on the path
            if not adjacent(M, t, gamma):
                results.append([t] + path)
            elif M[t, gamma] == ARROW and M[gamma, t] == TAIL:
                extend([t] + path)                      # t is a parent of gamma: keep going

    for a in range(len(M)):
        if a not in (beta, gamma) and adjacent(M, a, beta) and M[beta, a] == ARROW and M[a, gamma] == ARROW and M[gamma, a] == TAIL:
            extend([a, beta, gamma])
    return results


def apply_rules(M, sepsets, log=None, names=None):
    """Apply R1-R4 and R8-R10 until no mark changes. Returns M (modified in place)."""
    d = len(M)
    names = names or [f"x{i}" for i in range(d)]

    def mark(a, b, value, rule, quiet=False):
        M[a, b] = value
        if log is not None and not quiet:
            log.append((rule, f"now {pag_to_string(M, names)}"))

    changed = True
    while changed:
        changed = False
        for b in range(d):
            for c in range(d):
                if b == c or not adjacent(M, b, c):
                    continue
                # R1: a *-> b o-* c, a and c not adjacent  =>  b -> c
                if M[c, b] == CIRCLE and any(a not in (b, c) and adjacent(M, a, b) and M[a, b] == ARROW and not adjacent(M, a, c) for a in range(d)):
                    mark(c, b, TAIL, "R1", True); mark(b, c, ARROW, "R1"); changed = True
        # R2: (a -> b *-> c  or  a *-> b -> c) and a *-o c  =>  a *-> c
        for a in range(d):
            for c in range(d):
                if a == c or not adjacent(M, a, c) or M[a, c] != CIRCLE:
                    continue
                for b in range(d):
                    if b in (a, c) or not adjacent(M, a, b) or not adjacent(M, b, c):
                        continue
                    chain1 = M[b, a] == TAIL and M[a, b] == ARROW and M[b, c] == ARROW
                    chain2 = M[a, b] == ARROW and M[b, c] == ARROW and M[c, b] == TAIL
                    if chain1 or chain2:
                        mark(a, c, ARROW, "R2"); changed = True
                        break
        # R3: a *-> b <-* c, a *-o t o-* c, a and c not adjacent, t *-o b  =>  t *-> b
        for b in range(d):
            for t in range(d):
                if t == b or not adjacent(M, t, b) or M[t, b] != CIRCLE:
                    continue
                for a, c in itertools.combinations([v for v in range(d) if v not in (b, t)], 2):
                    if (adjacent(M, a, b) and adjacent(M, c, b) and M[a, b] == ARROW and M[c, b] == ARROW and not adjacent(M, a, c)
                            and adjacent(M, a, t) and adjacent(M, c, t) and M[a, t] == CIRCLE and M[c, t] == CIRCLE):
                        mark(t, b, ARROW, "R3"); changed = True
                        break
        # R4: discriminating path <theta, ..., a, b, c> for b with b o-* c
        for b in range(d):
            for c in range(d):
                if b == c or not adjacent(M, b, c) or M[c, b] != CIRCLE:
                    continue
                for path in _discriminating_paths(M, b, c):
                    theta, a = path[0], path[-3]
                    if b in sepsets[(min(theta, c), max(theta, c))]:
                        mark(c, b, TAIL, "R4", True); mark(b, c, ARROW, "R4")                   # b -> c
                    else:
                        for u, v, last in ((a, b, False), (b, c, True)):
                            mark(u, v, ARROW, "R4", True); mark(v, u, ARROW, "R4", not last)   # a <-> b <-> c
                    changed = True
                    break
        # R8: (a -> b -> c  or  a -o b -> c) and a o-> c  =>  a -> c
        for a in range(d):
            for c in range(d):
                if a == c or not adjacent(M, a, c) or not (M[a, c] == ARROW and M[c, a] == CIRCLE):
                    continue
                for b in range(d):
                    if b in (a, c) or not adjacent(M, a, b) or not adjacent(M, b, c):
                        continue
                    if M[b, a] == TAIL and M[a, b] in (ARROW, CIRCLE) and M[b, c] == ARROW and M[c, b] == TAIL:
                        mark(c, a, TAIL, "R8"); changed = True
                        break
        # R9: a o-> c and an uncovered potentially directed path a, b, t, ..., c with b and c not adjacent  =>  a -> c
        for a in range(d):
            for c in range(d):
                if a == c or not adjacent(M, a, c) or not (M[a, c] == ARROW and M[c, a] == CIRCLE):
                    continue
                if any(len(p) >= 4 and not adjacent(M, p[1], c) for p in _uncovered_pd_paths(M, a, c)):
                    mark(c, a, TAIL, "R9"); changed = True
        # R10: a o-> c, b -> c <- t, uncovered p.d. paths from a to b and from a to t whose first nodes are distinct and not adjacent  =>  a -> c
        for a in range(d):
            for c in range(d):
                if a == c or not adjacent(M, a, c) or not (M[a, c] == ARROW and M[c, a] == CIRCLE):
                    continue
                parents = [v for v in range(d) if v not in (a, c) and adjacent(M, v, c) and M[v, c] == ARROW and M[c, v] == TAIL]
                done = False
                for b, t in itertools.combinations(parents, 2):
                    for p1 in _uncovered_pd_paths(M, a, b):
                        for p2 in _uncovered_pd_paths(M, a, t):
                            mu, om = p1[1], p2[1]
                            if mu != om and not adjacent(M, mu, om):
                                mark(c, a, TAIL, "R10"); changed = done = True
                                break
                        if done:
                            break
                    if done:
                        break
    return M


def fci(test, d, names=None, max_pds=None):
    """Run FCI with the conditional-independence test `test(x, y, S)`. Returns (PAG matrix, sepsets, log).
    max_pds limits the size of the sets S tried in the Possible-D-Sep step (None: all subsets)."""
    names = names or [f"x{i}" for i in range(d)]
    skeleton, sepsets, log = skeleton_search(test, d, names)
    M = skeleton_to_pag(skeleton)
    orient_r0(M, sepsets)
    log.append(("R0", f"first orientation: {pag_to_string(M, names)}"))
    pds = {x: possible_d_sep(M, x) for x in range(d)}
    removed = False
    for x, y in itertools.combinations(range(d), 2):
        if not M[x, y]:
            continue
        for a, b in ((x, y), (y, x)):
            pool = sorted(pds[a] - {b})
            for k in range(0, (len(pool) if max_pds is None else min(max_pds, len(pool))) + 1):
                found = False
                for S in itertools.combinations(pool, k):
                    if test(x, y, S):
                        M[x, y] = M[y, x] = NONE
                        sepsets[(x, y)] = set(S)
                        log.append(("possible-d-sep", f"{names[x]} _||_ {names[y]} | {{{', '.join(names[s] for s in S)}}}: remove {names[x]} *-* {names[y]}"))
                        removed = found = True
                        break
                if found:
                    break
            if not M[x, y]:
                break
    M = skeleton_to_pag(M != NONE)                      # forget the orientations of step 2
    orient_r0(M, sepsets)
    log.append(("R0", f"after the possible-d-sep step: {pag_to_string(M, names)}"))
    apply_rules(M, sepsets, log, names)
    return M, sepsets, log
