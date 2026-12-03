"""Greedy equivalence search on three nodes, step by step. Writes docs/ges_three_nodes_trace.tex (the numbers of the tutorial docs/ges_tutorial.tex).
Data: linear Gaussian, unit noise, n = 5000, seed 0. Usage: python examples/ges_three_nodes.py"""
import os

import numpy as np

from causalspyne.algorithms import ges, dag_to_cpdag, bic_local_score, insert_candidates, delete_candidates
from causalspyne.algorithms.pdag import cpdag_to_string, pdag_to_cpdag

HERE = os.path.dirname(os.path.abspath(__file__))
N, NAMES = 5000, ["x0", "x1", "x2"]
CASES = {"chain": ("x_0\\to x_1\\to x_2", ((0, 1, .8), (1, 2, .7))),
         "collider": ("x_0\\to x_1\\leftarrow x_2", ((0, 1, .8), (2, 1, .9)))}


def simulate(edges, rng):
    W = np.zeros((3, 3))
    for i, j, w in edges:
        W[i, j] = w
    X, done = np.zeros((N, 3)), []
    while len(done) < 3:
        for j in range(3):
            if j not in done and all(i in done for i in np.flatnonzero(W[:, j])):
                X[:, j] = X @ W[:, j] + rng.standard_normal(N)
                done.append(j)
    return X, W


def esc(s):
    return s.replace("{", r"\{").replace("}", r"\}")


def row(label, delta):
    op, rest = label.split("(", 1)
    args = rest[:-1]
    return f"\\texttt{{{esc(op + '(' + args + ')')}}} & {delta:.1f}\\\\"


def main():
    out = []
    for name, (shown, edges) in CASES.items():
        X, W = simulate(edges, np.random.default_rng(0))
        cov = np.cov(X, rowvar=False, bias=True)
        score = lambda y, pa: bic_local_score(cov, N, y, pa)
        out.append(f"\\subsection*{{Example: ${shown}$}}")
        out.append("Truth: CPDAG \\texttt{" + cpdag_to_string(dag_to_cpdag(W != 0), NAMES).replace("->", "->") + "}.\n")
        A, steps = ges(X, names=NAMES)
        P = np.zeros((3, 3), bool)
        for k, st in enumerate(steps, 1):
            if st.phase == "forward":
                cands = sorted(insert_candidates(P, score, NAMES), key=lambda c: -c[0])
                out.append(f"\\paragraph{{Forward step {k}.}} Current CPDAG: \\texttt{{{cpdag_to_string(P, NAMES)}}}. Valid Insert operators and their score gain:")
                out.append("\\begin{center}\\small\\begin{tabular}{lr}\\toprule operator & score gain\\\\\\midrule")
                out += [row(c[1], c[0]) for c in cands[:6]]
                out.append("\\bottomrule\\end{tabular}\\end{center}")
            out.append(f"Applied \\texttt{{{esc(st.operator)}}} (gain {st.delta:.1f}); new CPDAG: \\texttt{{{cpdag_to_string(st.cpdag, NAMES)}}}.\n")
            P = st.cpdag
        cands = delete_candidates(P, score, NAMES)
        best = max([c[0] for c in cands], default=None)
        out.append(f"\\paragraph{{Backward phase.}} Best Delete gain: {'none (no edge to remove)' if best is None else f'{best:.1f}'}"
                   f"{'' if best is None or best > 0 else ' (not positive), so no edge is removed'}. Result: \\texttt{{{cpdag_to_string(A, NAMES)}}}.\n")
    path = os.path.join(HERE, "..", "docs", "ges_three_nodes_trace.tex")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
