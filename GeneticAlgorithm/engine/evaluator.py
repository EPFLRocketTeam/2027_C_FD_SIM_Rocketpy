# evaluator.py
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from rocketpy import Flight
from rocket_builder import RocketBuilder
from fitness import FitnessFunction
from environment_settings import build_environment

FIXED_GENES = {"motor_type": "liquid"}

_worker_env = None
_worker_fitness_fn = None


def _silence_warnings():
    warnings.filterwarnings(
        "ignore", category=UserWarning, module="rocketpy.motors.motor"
    )
    warnings.filterwarnings(
        "ignore", message=".*Exact chosen launch time is not available.*"
    )


def _init_worker(target_apogee, height_tolerance, sm_range, env_params):
    """Initialise each worker with its own environment, identical to the main one."""
    _silence_warnings()
    global _worker_env, _worker_fitness_fn
    _worker_env = build_environment(env_params)
    _worker_fitness_fn = FitnessFunction(target_apogee, height_tolerance, sm_range)


def simulate_design(design_dict, env, fitness_fn):
    """Build and fly one design. Returns (design_dict, fitness, metrics)."""
    full = {**FIXED_GENES, **design_dict}
    try:
        builder = RocketBuilder(full)
        rocket = builder.build()
        sm = float(rocket.static_margin(0))

        if not fitness_fn.is_valid(sm):
            fit = fitness_fn.invalid_design_fitness(sm)
            return design_dict, fit, {"apogee": 0.0, "drift": 0.0, "sm": sm}

        flight = Flight(
            rocket=rocket,
            environment=env,
            rail_length=11.65,
            inclination=85,
            heading=144,
            terminate_on_apogee=True,
        )
        fit, metrics = fitness_fn.evaluate(rocket, flight)
        return design_dict, fit, metrics

    except Exception:
        return (
            design_dict,
            1e-5 / (1 + random.random()),
            {"apogee": 0.0, "drift": 0.0, "sm": 0.0},
        )


def _simulate_single(design_dict):
    """Worker entry point: run one simulation using the worker's environment."""
    return simulate_design(design_dict, _worker_env, _worker_fitness_fn)


class Evaluator:
    """Evaluates designs, in parallel or one at a time.

    The worker pool is created on first use and kept for the whole run, so the
    workers and their environments are built once instead of every generation.
    Call close() at the end (or use the evaluator as a context manager).
    """

    def __init__(self, env_params, target_apogee, height_tolerance, sm_range):
        self.env_params = env_params
        self.env = build_environment(env_params)  # for single-thread evaluations
        self.fitness_fn = FitnessFunction(target_apogee, height_tolerance, sm_range)
        self.target_apogee = target_apogee
        self.height_tolerance = height_tolerance
        self.sm_range = sm_range
        self._executor = None
        _silence_warnings()

    def _pool(self):
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                initializer=_init_worker,
                initargs=(
                    self.target_apogee,
                    self.height_tolerance,
                    self.sm_range,
                    self.env_params,
                ),
            )
        return self._executor

    def evaluate_batch(self, designs):
        """Parallel evaluation of a list of design dicts."""
        if not designs:
            return []
        return list(self._pool().map(_simulate_single, designs))

    def evaluate_single(self, design_dict):
        """Sequential evaluation (used by local search and polishing)."""
        return simulate_design(design_dict, self.env, self.fitness_fn)

    def close(self):
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
