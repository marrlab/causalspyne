"""Partial ancestral graphs (PAGs): graphs with the three edge marks tail (-), arrowhead (>) and circle (o).

Encoding: M[a, b] is the mark AT b of the edge between a and b, with 0 = no edge, CIRCLE = 1, ARROW = 2, TAIL = 3. Hence
  a --> b : M[a, b] = ARROW, M[b, a] = TAIL        a <-> b : both ARROW (a latent common cause)
  a o-> b : M[a, b] = ARROW, M[b, a] = CIRCLE      a o-o b : both CIRCLE
An edge exists iff M[a, b] != 0 (then M[b, a] != 0 too).
"""
import numpy as np

NONE, CIRCLE, ARROW, TAIL = 0, 1, 2, 3


def adjacent(M, a, b):
    return M[a, b] != NONE


def is_collider(M, a, b, c):
    """a *-> b <-* c"""
    return M[a, b] == ARROW and M[c, b] == ARROW


def edge_to_string(M, a, b, names):
    left = {CIRCLE: "o", ARROW: "<", TAIL: "-"}[M[b, a]]        # mark at a
    right = {CIRCLE: "o", ARROW: ">", TAIL: "-"}[M[a, b]]       # mark at b
    return f"{names[a]} {left}-{right} {names[b]}"


def pag_to_string(M, names=None):
    names = names or [f"x{i}" for i in range(len(M))]
    out = [edge_to_string(M, a, b, names) for a in range(len(M)) for b in range(a + 1, len(M)) if M[a, b]]
    return ", ".join(out) if out else "(no edges)"


def complete_circle_graph(d):
    return np.where(np.eye(d, dtype=bool), NONE, CIRCLE).astype(int)


def skeleton_to_pag(skeleton):
    return np.where(np.asarray(skeleton, dtype=bool), CIRCLE, NONE).astype(int)
