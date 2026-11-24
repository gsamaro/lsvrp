"""Facility-location reformulation (``solver.facility_location``).

Every integer solution has an allocation of its production to the net requirements
(first-in first-out over the plant and customer stocks), so the constraints are valid
and the optimum is unchanged; they only cut fractional setups.
"""

import importlib.util
from unittest.mock import Mock

import numpy as np
import pytest

from config import Config
from src.process.ExperimentRunner import experiment_fingerprint
from src.solvers._solver_common import ProblemData, first_need_periods, net_requirements
from src.solvers.MultProductProdctionRoutingProblem import (
    MultProductProdctionRoutingProblem as MPPRP,
)

HAS_CPLEX = importlib.util.find_spec("cplex") is not None
needs_cplex = pytest.mark.skipif(not HAS_CPLEX, reason="CPLEX not installed")


def _data(demand, initial_customers=None, initial_plant=None, capacity=100, vehicle=50):
    products, customers, periods = len(demand), len(demand[0]), len(demand[0][0])
    nodes = customers + 1
    coordinates = [(0, 0), (4, 0), (8, 0), (0, 4)][:nodes]
    initial = [
        [(initial_plant or [0] * products)[p]]
        + list((initial_customers or [[0] * customers] * products)[p])
        for p in range(products)
    ]
    return {
        "file": "unit.dat",
        "num_products": products,
        "num_customers": customers,
        "num_periods": periods,
        "num_vehicles": 2,
        "B": capacity,
        "b_p": [1] * products,
        "c_p": [1] * products,
        "s_p": [10] * products,
        "M": 1000,
        "U_pi": [[500] * nodes for _ in range(products)],
        "I_pi0": initial,
        "h_pi": [[0] + [1] * customers for _ in range(products)],
        "C": vehicle,
        "f": 20,
        "a_ik": [
            [abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in coordinates]
            for a in coordinates
        ],
        "d_pit": demand,
        "weight": [0, 1, 0, 0, 0],
        "alpha": 0.5,
        "targets": [
            {f"f{j}_target": 10.0 * j for j in range(1, 6)} for _ in range(periods)
        ],
    }


def _configure(monkeypatch, mode="none", multiobjective=False, target=None):
    settings = {
        "multiobjective": multiobjective,
        "method": "GUROBY",
        "aggregate_vehicles": True,
        "symmetric_routes": True,
        "first_need_setup_cuts": False,
        "facility_location": mode,
    }
    value = {"solver": settings, "relaxed_solution": {"use": False}}
    if target is not None:
        value["postprocessing"] = {"build_target": True}
        value["relaxed_solution"] = {
            "use": False,
            "replace_model": True,
            "target_use_relaxation": target == "lp",
        }
    monkeypatch.setattr(Config, "_data", Config.normalize(value))


# ------------------------------------------------------------------ requirements


def test_requirements_follow_own_stock_and_the_plant_stock():
    #               customer 0      customer 1
    demand = [[[0, 2, 2, 0], [1, 0, 3, 0]]]
    problem = ProblemData.from_map(_data(demand, initial_customers=[[1, 0]], initial_plant=[2]))
    echelon, customer = net_requirements(problem)

    # Customer 0 uses its stock of 1 on period 1: it needs 1 in period 1 and 2 in period 2.
    assert customer[0, 0].tolist() == [0, 1, 2, 0]
    assert customer[0, 1].tolist() == [1, 0, 3, 0]
    # Accumulated need 1, 2, 7, 7 minus the plant stock of 2: 0, 0, 5, 5.
    assert echelon[0].tolist() == [0, 0, 5, 0]
    assert np.all(echelon >= 0) and np.all(customer >= 0)


def test_first_positive_echelon_requirement_is_the_first_need_period():
    demand = [[[0, 0, 2, 2], [0, 1, 0, 0]], [[0] * 4] * 2]
    problem = ProblemData.from_map(_data(demand))
    echelon, _ = net_requirements(problem)
    first = first_need_periods(problem)
    for p in range(2):
        positive = np.flatnonzero(echelon[p] > 0)
        assert (positive[0] if positive.size else -1) == first[p]


# ----------------------------------------------------------------------- model


def _build(monkeypatch, mode, demand=None, **kwargs):
    demand = demand or [[[0, 2, 2], [1, 0, 3]], [[2, 2, 0], [0, 0, 4]]]
    _configure(monkeypatch, mode=mode)
    solver = MPPRP(_data(demand, **kwargs), "/tmp", Mock(), {"start": False})
    solver.createDecisionVariables()
    return solver


def _names(solver, prefix):
    return [c.name for c in solver.model.iter_constraints() if c.name and c.name.startswith(prefix)]


def test_none_creates_nothing(monkeypatch):
    solver = _build(monkeypatch, "none")
    assert solver.createFacilityLocation() == "none"
    assert _names(solver, "FL_") == []
    solver.terminate()


def test_echelon_covers_each_period_with_requirement_and_links_the_setup(monkeypatch):
    solver = _build(monkeypatch, "echelon")
    assert solver.createFacilityLocation() == "echelon"
    echelon, _ = net_requirements(ProblemData.from_map(solver.data))
    covers = _names(solver, "FL_COVER_")
    assert len(covers) == int((echelon > 0).sum())
    # period s has s + 1 allocation variables, each tied to the setup of its production period
    linked = _names(solver, "FL_Y_")
    assert len(linked) == sum(s + 1 for p in range(solver.p) for s in range(solver.t) if echelon[p, s] > 0)
    assert len(_names(solver, "FL_X_")) == sum(
        1 for p in range(solver.p) for t in range(solver.t) if echelon[p, t:].sum() > 0
    )
    solver.terminate()


def test_customer_level_has_more_variables_than_echelon(monkeypatch):
    echelon = _build(monkeypatch, "echelon")
    echelon.createFacilityLocation()
    customer = _build(monkeypatch, "customer")
    customer.createFacilityLocation()
    assert customer.model.number_of_variables > echelon.model.number_of_variables
    assert len(_names(customer, "FL_COVER_")) >= len(_names(echelon, "FL_COVER_"))
    echelon.terminate()
    customer.terminate()


def test_plant_stock_is_shared_by_the_customer_level_allocation(monkeypatch):
    demand = [[[3, 1], [2, 2]]]
    _configure(monkeypatch, "customer")
    solver = MPPRP(_data(demand, initial_plant=[4]), "/tmp", Mock(), {"start": False})
    solver.createDecisionVariables()
    solver.createFacilityLocation()
    assert _names(solver, "FL_STOCK_p_0") == ["FL_STOCK_p_0"]
    solver.terminate()


def test_a_fixed_plan_skips_the_reformulation(monkeypatch):
    _configure(monkeypatch, "echelon")
    plan = {"X": np.zeros((1, 2)), "Y": np.zeros((1, 2)), "delivery_totals": np.zeros((1, 3, 2))}
    solver = MPPRP(_data([[[3, 1], [2, 2]]]), "/tmp", Mock(), {"start": False}, fixed_plan=plan)
    solver.createDecisionVariables()
    assert solver.createFacilityLocation() == "none"
    solver.terminate()


def test_the_restricted_stages_of_the_matheuristic_do_not_get_it(monkeypatch):
    _configure(monkeypatch, "echelon")
    ordered = MPPRP(_data([[[3, 1], [2, 2]]]), "/tmp", Mock(), {"start": False}, arc_order=[0, 1, 2, 0])
    ordered.createDecisionVariables()
    assert ordered.createFacilityLocation() == "none"
    assert _names(ordered, "FL_") == []
    ordered.terminate()

    profiled = MPPRP(
        _data([[[3, 1], [2, 2]]]), "/tmp", Mock(), {"start": False},
        routing_profile={"mode": "ordered", "order": [0, 1, 2, 0]},
    )
    profiled.createDecisionVariables()
    assert profiled.createFacilityLocation() == "none"
    profiled.terminate()


def test_the_data_map_takes_precedence_over_the_config(monkeypatch):
    _configure(monkeypatch, "none")
    solver = MPPRP({**_data([[[3, 1], [2, 2]]]), "facility_location": "echelon"}, "/tmp", Mock(), {"start": False})
    solver.createDecisionVariables()
    assert solver.createFacilityLocation() == "echelon"
    solver.terminate()


# ---------------------------------------------------------------------- config


def test_default_is_none_and_validated():
    assert Config.normalize({})["solver"]["facility_location"] == "none"
    for value in ("none", "echelon", "customer"):
        assert Config.normalize({"solver": {"facility_location": value}})["solver"]["facility_location"] == value
    with pytest.raises(ValueError, match="facility_location"):
        Config.normalize({"solver": {"facility_location": "sim"}})


def test_fingerprint_is_unchanged_while_the_option_is_off():
    base = Config.normalize({})
    legacy = {**base, "solver": {k: v for k, v in base["solver"].items() if k != "facility_location"}}
    assert experiment_fingerprint(base) == experiment_fingerprint(legacy)

    on = {**base, "solver": {**base["solver"], "facility_location": "echelon"}}
    assert experiment_fingerprint(on) != experiment_fingerprint(base)


# ------------------------------------------------------------ validity and effect

SHARED_CAPACITY = [
    [[3, 2], [2, 3]],
    [[3, 2], [2, 3]],
]


def _f2_only(monkeypatch, mode, lp):
    _configure(monkeypatch, mode=mode, target="lp" if lp else "mip")
    solver = MPPRP(_data(SHARED_CAPACITY, capacity=15), "/tmp", Mock(), {"start": False})
    solver.solver(timeLimit=30, numThreads=1)
    value = solver.relaxedModelObjVal if lp else solver.model.objective_value
    solver.terminate()
    return value


@needs_cplex
@pytest.mark.parametrize("mode", ["echelon", "customer"])
def test_the_optimum_is_unchanged_and_the_relaxation_does_not_fall(monkeypatch, mode):
    lp_base = _f2_only(monkeypatch, "none", lp=True)
    lp_fl = _f2_only(monkeypatch, mode, lp=True)
    mip_base = _f2_only(monkeypatch, "none", lp=False)
    mip_fl = _f2_only(monkeypatch, mode, lp=False)

    assert mip_fl == pytest.approx(mip_base)  # valid: no integer plan is cut off
    assert lp_fl >= lp_base - 1e-6  # the reinforcement can only raise the bound
    assert lp_fl <= mip_fl + 1e-6  # and it stays a valid bound


@needs_cplex
@pytest.mark.parametrize("mode", ["echelon", "customer"])
@pytest.mark.parametrize("multiobjective", [False, True])
def test_the_optimum_of_the_full_model_is_unchanged(monkeypatch, mode, multiobjective):
    demand = [
        [[3, 1, 2], [2, 2, 1], [1, 3, 2]],
        [[2, 2, 1], [1, 1, 3], [2, 0, 2]],
    ]
    data = _data(demand, initial_customers=[[0, 1, 0], [1, 0, 0]], initial_plant=[2, 0], capacity=14, vehicle=8)
    data["weight"] = [0.2] * 5
    values = []
    for used in ("none", mode):
        _configure(monkeypatch, mode=used, multiobjective=multiobjective)
        solver = MPPRP(dict(data), "/tmp", Mock(), {"start": False})
        solver.solver(timeLimit=30, numThreads=1)
        values.append(solver.model.objective_value)
        solver.terminate()
    assert values[1] == pytest.approx(values[0], rel=1e-6)
