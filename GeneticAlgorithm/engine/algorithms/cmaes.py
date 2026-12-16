"""CMA-ES (Covariance Matrix Adaptation Evolution Strategy) with IPOP restarts.

Each generation samples ``popsize`` designs from a multivariate Gaussian, ranks
them by fitness and moves the Gaussian (mean, step size and covariance) toward
the best ones. The covariance learns which genes should change together, which
suits this problem: fin span, sweep and fin count all trade off against the
static margin.

Only the ranking of fitness values is used, so the hyperbolic fitness scale and
the tiny "invalid design" scores do not distort the search.

When a run converges or stalls, it restarts from a random point with twice the
population (IPOP-CMA-ES), which helps when there are several good design
families (e.g. 3 large fins vs. 6 small ones).

Uses pycma (``pip install cma``).
"""

import numpy as np
import cma
from optimizer import OptimizerBase


class Algorithm(OptimizerBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.names = list(self.variable_bounds.keys())
        self.lb = np.array([self.variable_bounds[k][0] for k in self.names], float)
        self.ub = np.array([self.variable_bounds[k][1] for k in self.names], float)
        self.int_idx = [i for i, k in enumerate(self.names) if k in self.integer_genes]
        self.base_popsize = self.args.iter_per_gen
        self.sigma0 = getattr(self.args, "sigma0", 0.1)
        self.rng = np.random.default_rng(getattr(self.args, "opt_seed", 42))
        self.restarts = 0
        self.es = self._new_es(x0=(self.lb + self.ub) / 2, popsize=self.base_popsize)

    def _new_es(self, x0, popsize):
        opts = {
            "bounds": [self.lb.tolist(), self.ub.tolist()],
            # sigma0 is a fraction of each gene's range.
            "CMA_stds": (self.ub - self.lb).tolist(),
            "integer_variables": self.int_idx,
            "popsize": popsize,
            "seed": int(self.rng.integers(1, 2**31 - 1)),
            "verbose": -9,
        }
        return cma.CMAEvolutionStrategy(list(x0), self.sigma0, opts)

    def _to_design(self, x):
        x = np.clip(x, self.lb, self.ub)
        d = {}
        for i, k in enumerate(self.names):
            d[k] = int(round(x[i])) if i in self.int_idx else float(x[i])
        return d

    def run_generation(self, evaluator):
        if self.es.stop():
            # IPOP restart: random start, doubled population.
            self.restarts += 1
            popsize = self.base_popsize * 2**self.restarts
            x0 = self.rng.uniform(self.lb, self.ub)
            print(
                f"CMA-ES converged ({', '.join(self.es.stop())}); "
                f"restart {self.restarts} with population {popsize}"
            )
            self.es = self._new_es(x0, popsize)

        X = self.es.ask()
        designs = [self._to_design(x) for x in X]
        results = evaluator.evaluate_batch(designs)
        # pycma minimizes, our fitness is maximized.
        self.es.tell(X, [-fit for (_, fit, _) in results])
        return results
