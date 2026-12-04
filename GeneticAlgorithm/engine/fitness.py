import numpy as np


class FitnessFunction:
    """Scores a design. Higher is better.

    The static margin is a hard constraint: designs outside ``sm_range`` are not
    flown and get an "invalid" score that is always lower than any flown design
    and gets closer to the flown scores the nearer the margin is to the range.
    Optimizers that compare designs by rank (rank selection, tournament, CMA-ES)
    therefore treat it as: feasible beats infeasible, and among infeasible
    designs, the smaller violation wins.
    """

    def __init__(
        self, target_apogee=3000.0, height_tolerance=200.0, sm_range=(1.5, 2.0)
    ):
        self.target_apogee = target_apogee
        self.height_tolerance = height_tolerance
        self.sm_min, self.sm_max = sm_range

    def sm_violation(self, sm):
        """Distance (in calibers) from the static margin to the allowed range."""
        return max(self.sm_min - sm, sm - self.sm_max, 0.0)

    def is_valid(self, sm):
        return self.sm_violation(sm) == 0.0

    def evaluate(self, rocket, flight):
        sm = float(rocket.static_margin(0))
        apogee = flight.apogee
        t_ap = flight.apogee_time
        drift = np.sqrt(flight.x(t_ap) ** 2 + flight.y(t_ap) ** 2)

        z_error = abs(apogee - self.target_apogee)
        fitness = 10000.0 / (1.0 + z_error + drift * 0.1)
        if z_error <= self.height_tolerance:
            fitness *= 2

        metrics = {"apogee": apogee, "drift": drift, "sm": sm}
        return fitness, metrics

    def invalid_design_fitness(self, sm):
        return 1e-3 / (1.0 + self.sm_violation(sm))
