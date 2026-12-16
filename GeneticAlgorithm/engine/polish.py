"""Local polish: refine one design with Nelder-Mead after a global search.

Works after any algorithm (``--polish_evals N`` in main.py). Integer genes are
kept fixed at the design's values; the continuous genes are scaled to [0, 1] so
every gene gets the same initial step. Evaluations run one at a time, because
Nelder-Mead decides each next point from the previous one.
"""

import numpy as np
from scipy.optimize import minimize


def polish(design, evaluator, variable_bounds, integer_genes, max_evals, step=0.05):
    """Return (best_design, best_fitness, best_metrics, all_results).

    ``all_results`` lists every evaluation as (design, fitness, metrics), for
    logging.
    """
    names = [k for k in variable_bounds if k not in integer_genes]
    lb = np.array([variable_bounds[k][0] for k in names], float)
    ub = np.array([variable_bounds[k][1] for k in names], float)
    fixed = {k: design[k] for k in integer_genes if k in design}

    def to_design(z):
        x = lb + np.clip(z, 0.0, 1.0) * (ub - lb)
        return {**{k: float(v) for k, v in zip(names, x)}, **fixed}

    all_results = []

    def objective(z):
        result = evaluator.evaluate_single(to_design(z))
        all_results.append(result)
        return -result[1]

    z0 = np.clip((np.array([design[k] for k in names], float) - lb) / (ub - lb), 0, 1)
    # Initial simplex: one step of `step` (fraction of the range) per gene,
    # pointing inward when the start is close to the upper bound.
    simplex = [z0]
    for i in range(len(names)):
        z = z0.copy()
        z[i] = z[i] + step if z[i] + step <= 1.0 else z[i] - step
        simplex.append(z)

    minimize(
        objective,
        z0,
        method="Nelder-Mead",
        bounds=[(0.0, 1.0)] * len(names),
        options={
            "maxfev": max_evals,
            "initial_simplex": np.array(simplex),
            "xatol": 1e-4,
            "fatol": 1e-3,
        },
    )

    best = max(all_results, key=lambda r: r[1])
    return best[0], best[1], best[2], all_results
