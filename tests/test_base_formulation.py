"""Initial formulation: vehicle-indexed MIP without the later reinforcements.

``solver.visit_delivery_bounds = false`` removes ``Q <= bound * visit``. The product
flow conservation already ties deliveries to visits, so the optimum is unchanged.
"""

import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from config.config import Config
from src.process.ExperimentRunner import experiment_fingerprint
from src.solvers.MultProductProdctionRoutingProblem import (
    MultProductProdctionRoutingProblem as MPPRP,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.json"
needs_cplex = pytest.mark.skipif(
    importlib.util.find_spec("cplex") is None, reason="CPLEX not installed"
)


def _config(bounds):
    solver = {
        "multiobjective": False,
        "method": "GUROBY",
        "aggregate_vehicles": False,
        "symmetric_routes": False,
        "first_need_setup_cuts": False,
        "strengthened_bounds": False,
        "visit_delivery_bounds": bounds,
    }
    return Config.normalize({"solver": solver, "relaxed_solution": {"use": False}})


def _data():
    coordinates = [(0, 0), (4, 0), (8, 0), (0, 4)]
    return {
        "file": "unit.dat",
        "num_products": 2,
        "num_customers": 3,
        "num_periods": 3,
        "num_vehicles": 2,
        "B": 100,
        "b_p": [1, 1],
        "c_p": [1, 2],
        "s_p": [10, 15],
        "M": 1000,
        "U_pi": [[500] * 4 for _ in range(2)],
        "I_pi0": [[0, 3, 0, 0], [0, 0, 0, 2]],
        "h_pi": [[0, 1, 1, 1] for _ in range(2)],
        "C": 12,
        "f": 20,
        "a_ik": [
            [abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in coordinates]
            for a in coordinates
        ],
        "d_pit": [
            [[0, 2, 2], [1, 0, 3], [4, 0, 1]],
            [[2, 2, 0], [0, 0, 4], [3, 1, 2]],
        ],
        "weight": [0.2] * 5,
        "alpha": 0.5,
        "strengthened_bounds": False,
    }


def _solve(monkeypatch, bounds):
    monkeypatch.setattr(Config, "_data", _config(bounds))
    solver = MPPRP(_data(), "/tmp", Mock(), {"start": False})
    try:
        solver.solver(timeLimit=60, numThreads=1)
        objective = float(solver.model.objective_value)
        names = [c.name for c in solver.model.iter_constraints() if c.name]
        return objective, names, dict(solver.applied_features)
    finally:
        solver.terminate()


@needs_cplex
def test_turning_the_bounds_off_removes_them_and_keeps_the_optimum(monkeypatch):
    with_bounds, names_on, features_on = _solve(monkeypatch, True)
    without_bounds, names_off, features_off = _solve(monkeypatch, False)

    assert any(name.startswith("VISIT_") for name in names_on)
    assert not any(name.startswith("VISIT_") for name in names_off)
    assert features_on["visit_delivery_bounds"] is True
    assert features_off["visit_delivery_bounds"] is False
    assert without_bounds == pytest.approx(with_bounds, rel=1e-6)


def test_the_default_keeps_the_bounds_and_the_fingerprint():
    configured = json.loads(CONFIG.read_text(encoding="utf-8"))
    configured.pop("experiments", None)
    configured = Config.normalize(configured)
    legacy = copy.deepcopy(configured)
    del legacy["solver"]["visit_delivery_bounds"]

    assert configured["solver"]["visit_delivery_bounds"] is True
    assert experiment_fingerprint(configured) == experiment_fingerprint(legacy)


def test_the_bounds_cannot_be_turned_off_with_undirected_routes():
    with pytest.raises(ValueError, match="visit_delivery_bounds"):
        Config.normalize(
            {
                "solver": {
                    "aggregate_vehicles": True,
                    "symmetric_routes": True,
                    "visit_delivery_bounds": False,
                }
            }
        )


@pytest.mark.parametrize(
    "solutions, status, bound, expected",
    [
        (0, "time limit exceeded", 0.5, 0.5),
        (0, "time limit exceeded", -1e75, None),  # root LP unfinished: no bound
        (1, "time limit exceeded", 0.5, False),
        (0, "out of memory", 0.5, False),
        (0, "integer infeasible", 0.5, False),
    ],
)
def test_only_a_time_limit_without_solution_is_recorded_as_a_result(
    solutions, status, bound, expected
):
    solver = MPPRP.__new__(MPPRP)
    solver.solCount, solver.objBound = solutions, bound
    solver.model = Mock()
    solver.model.solve_details.status = status

    record = solver.no_solution_record()

    if expected is False:
        assert record is None
    elif expected is None:
        assert record["best_bound"] != record["best_bound"]
    else:
        assert record == {"status": status, "best_bound": expected}
