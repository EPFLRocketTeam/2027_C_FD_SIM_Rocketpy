import copy
import random
import numpy as np
from optimizer import OptimizerBase


class Algorithm(OptimizerBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pop_size = self.args.iter_per_gen
        self.local_search_prob = self.args.local_search_prob
        self.local_search_evals = self.args.local_search_evals
        self.selection_method = self.args.selection_method
        self.sp = self.args.sp
        self.generation = 1
        self.population = []
        self.fitnesses = []
        self.results = []
        self.rng = random.Random(getattr(self.args, "opt_seed", 42))

    def _random_design(self):
        d = {}
        for key, (lo, hi) in self.variable_bounds.items():
            val = self.rng.uniform(lo, hi)
            if key in self.integer_genes:
                val = int(round(val))
            d[key] = val
        return d

    def _crossover(self, p1, p2):
        child = {}
        for key in p1:
            if self.rng.random() < 0.5:
                alpha = self.rng.random()
                val = alpha * p1[key] + (1 - alpha) * p2[key]
            else:
                val = self.rng.choice([p1[key], p2[key]])
            if key in self.integer_genes:
                val = int(round(val))
            child[key] = val
        return child

    def _mutate(self, design, mutation_rate, mutation_strength):
        for key, (lo, hi) in self.variable_bounds.items():
            if self.rng.random() < mutation_rate:
                if key in self.integer_genes:
                    shift = self.rng.choice([-1, 1])
                    design[key] = int(np.clip(design[key] + shift, lo, hi))
                else:
                    noise = self.rng.gauss(0, mutation_strength * (hi - lo))
                    design[key] = np.clip(design[key] + noise, lo, hi)

    def _select_parent(self):
        n = len(self.population)
        if n == 0:
            return self._random_design()
        if self.selection_method == "rank":
            if n == 1:
                return self.population[0]
            # Linear ranking: rank 0 = worst, rank n-1 = best. The weight must be
            # stored at the individual's own index, not at its position in the
            # sorted order, or selection ignores fitness.
            order = sorted(range(n), key=lambda i: self.fitnesses[i])
            weights = [0.0] * n
            for rank, idx in enumerate(order):
                weights[idx] = (2 - self.sp) / n + (2 * rank * (self.sp - 1)) / (
                    n * (n - 1)
                )
            chosen = self.rng.choices(range(n), weights=weights, k=1)[0]
            return self.population[chosen]
        elif self.selection_method == "boltzmann":
            t0 = 5.0
            decay = 0.95
            temperature = t0 * (decay ** (self.generation - 1))
            max_fit = max(self.fitnesses) if self.fitnesses else 1.0
            norm_fit = (
                np.array(self.fitnesses) / max_fit if max_fit > 0 else np.zeros(n)
            )
            exp_fit = np.exp(norm_fit / max(temperature, 1e-6))
            probs = exp_fit / (np.sum(exp_fit) + 1e-12)
            chosen = self.rng.choices(range(n), weights=probs, k=1)[0]
            return self.population[chosen]
        else:
            tournament = self.rng.sample(range(n), min(3, n))
            best = max(tournament, key=lambda i: self.fitnesses[i])
            return self.population[best]

    def _local_search(self, design, evaluator):
        """Local optimization, returns new design, fitness, metrics."""
        best_design = copy.deepcopy(design)
        _, best_fit, best_metrics = evaluator.evaluate_single(best_design)

        if best_fit <= 0.01:
            return best_design, best_fit, best_metrics

        step_factor = 0.05
        for _ in range(self.local_search_evals):
            new_design = copy.deepcopy(best_design)
            for key, (lo, hi) in self.variable_bounds.items():
                if key in self.integer_genes:
                    if self.rng.random() < step_factor * 5:
                        shift = self.rng.choice([-1, 1])
                        new_design[key] = int(np.clip(new_design[key] + shift, lo, hi))
                else:
                    noise = self.rng.gauss(0, step_factor * (hi - lo))
                    new_design[key] = np.clip(new_design[key] + noise, lo, hi)
            _, fit, metrics = evaluator.evaluate_single(new_design)
            if fit > best_fit:
                best_fit = fit
                best_design = new_design
                best_metrics = metrics
                step_factor = min(0.2, step_factor * 1.5)
            else:
                step_factor = max(0.001, step_factor * 0.8)
        return best_design, best_fit, best_metrics

    def run_generation(self, evaluator):
        if self.generation == 1:
            self.population = [self._random_design() for _ in range(self.pop_size)]
            results = evaluator.evaluate_batch(self.population)
        else:
            # Elitism: carry the best design over with its known result.
            elite_result = self.results[int(np.argmax(self.fitnesses))]
            # Children improved by local search already have a result; only the
            # others still need simulating. Each slot holds a result or None.
            slots = [elite_result]
            to_evaluate = []
            while len(slots) < self.pop_size:
                p1 = self._select_parent()
                p2 = self._select_parent()
                child = self._crossover(p1, p2)
                mutation_strength = max(0.02, 0.25 / np.sqrt(self.generation))
                mutation_rate = max(0.05, 0.25 * (0.9 ** (self.generation - 1)))
                self._mutate(child, mutation_rate, mutation_strength)

                if self.rng.random() < self.local_search_prob:
                    slots.append(self._local_search(child, evaluator))
                else:
                    slots.append(None)
                    to_evaluate.append(child)

            evaluated = iter(evaluator.evaluate_batch(to_evaluate))
            results = [r if r is not None else next(evaluated) for r in slots]
            self.population = [design for (design, _, _) in results]

        self.results = results
        self.fitnesses = [fit for (_, fit, _) in results]

        self.generation += 1
        return results
