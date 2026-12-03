"""PC and FCI on small examples with Fisher-z tests; writes docs/pc_fci_trace.tex (the numbers of docs/pc_fci_tutorial.tex).
Data: linear Gaussian, unit noise, edge weights +-(0.6..1.2), n = 4000, alpha = 0.01. Usage: python examples/pc_fci_examples.py"""
import os

import numpy as np

from causalspyne.algorithms import pc, fci, FisherZ, dag_to_cpdag
from causalspyne.algorithms.pdag import cpdag_to_string
from causalspyne.algorithms.pag import pag_to_string

HERE = os.path.dirname(os.path.abspath(__file__))
N, ALPHA = 4000, 0.01


def simulate(edges, d, rng):
    W = np.zeros((d, d))
    for i, j, w in edges:
        W[i, j] = w
    X, done = np.zeros((N, d)), []
    while len(done) < d:
        for j in range(d):
            if j not in done and all(i in done for i in np.flatnonzero(W[:, j])):
                X[:, j] = X @ W[:, j] + rng.standard_normal(N)
                done.append(j)
    return X, W != 0


def esc(s):
    return s.replace("{", r"\{").replace("}", r"\}").replace("_||_", r"$\perp\!\!\!\perp$").replace("_", r"\_").replace("*", r"$*$")


def partial_corr(t, x, y, S):
    idx = [x, y] + sorted(S)
    P = np.linalg.inv(t.cov[np.ix_(idx, idx)])
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])


def test_table(t, tests, names):
    rows = ["\\begin{center}\\small\\begin{tabular}{lrrl}\\toprule test & $\\hat\\rho$ & $p$-value & decision at $\\alpha=0.01$\\\\\\midrule"]
    for x, y, S in tests:
        label = f"{names[x]} $\\perp\\!\\!\\!\\perp$ {names[y]} $\\mid$ " + ("$\\{" + ", ".join(names[s] for s in S) + "\\}$" if S else "$\\emptyset$")
        p = t.pvalue(x, y, S)
        rows.append(f"{label} & {partial_corr(t, x, y, S):.3f} & {(f'{p:.3g}' if p > 1e-10 else '$<10^{-10}$')} & {'independent' if p > ALPHA else 'dependent'}\\\\")
    return "\n".join(rows + ["\\bottomrule\\end{tabular}\\end{center}"])


def log_items(log):
    return "\\begin{enumerate}[leftmargin=*]\n" + "\n".join(f"\\item \\textbf{{{ph}}}: {esc(txt)}" for ph, txt in log) + "\n\\end{enumerate}"


def main():
    out = []
    names3, names4 = ["x0", "x1", "x2"], ["x0", "x1", "x2", "x3"]
    rng = np.random.default_rng(0)

    X, D = simulate(((0, 1, .8), (2, 1, .9)), 3, rng)
    t = FisherZ(X, ALPHA)
    out += ["\\subsection*{Example PC-1: the collider $x_0\\to x_1\\leftarrow x_2$}",
            test_table(t, [(0, 1, ()), (1, 2, ()), (0, 2, ()), (0, 2, (1,)), (0, 1, (2,)), (1, 2, (0,))], names3)]
    res = pc(t, 3)
    out += [log_items(res.log), f"Result: \\texttt{{{cpdag_to_string(res.cpdag)}}}; true CPDAG: \\texttt{{{cpdag_to_string(dag_to_cpdag(D))}}}.\n"]

    X, D = simulate(((0, 1, .8), (2, 1, .9), (1, 3, .7)), 4, rng)
    t = FisherZ(X, ALPHA)
    res = pc(t, 4)
    out += ["\\subsection*{Example PC-2: the collider with a child, $x_0\\to x_1\\leftarrow x_2,\\ x_1\\to x_3$}", log_items(res.log),
            f"Result after Meek's rules: \\texttt{{{cpdag_to_string(res.cpdag)}}}; true CPDAG: \\texttt{{{cpdag_to_string(dag_to_cpdag(D))}}}. "
            "The edge $x_1 - x_3$ was oriented by rule R1 (it would otherwise create the new v-structure $x_0\\to x_1\\leftarrow x_3$).\n"]
    M, _, log = fci(t, 4)
    out += ["\\subsection*{Example FCI-1: the same data, no latent variable}", log_items(log),
            f"PAG: \\texttt{{{esc(pag_to_string(M))}}}.\n"]

    X, _ = simulate(((0, 1, .8), (4, 1, .9), (4, 2, .8)), 5, rng)
    X = X[:, :3]                                                  # x4 = L is latent, observed: x0, x1, x2
    t = FisherZ(X, ALPHA)
    M, _, log = fci(t, 3)
    out += ["\\subsection*{Example FCI-2: a latent confounder, $x_0\\to x_1\\leftarrow L\\to x_2$ with $L$ not observed}",
            test_table(t, [(0, 1, ()), (1, 2, ()), (0, 2, ()), (0, 2, (1,))], names3), log_items(log),
            f"PAG: \\texttt{{{esc(pag_to_string(M))}}}. The circle at $x_2$ on the edge $x_1 \\leftarrow\\!\\!\\circ\\, x_2$ stays: the data cannot "
            "say whether $x_2\\to x_1$ or $x_2\\leftrightarrow x_1$ (a latent common cause); here the truth is the second.\n"]
    path = os.path.join(HERE, "..", "docs", "pc_fci_trace.tex")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
