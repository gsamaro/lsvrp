"""One total load per arc in the restricted stage (``solver.aggregated_flow``).

Along a fixed customer order the network is acyclic and the direction is known, so the
load on board (all products together) is enough for capacity and conservation; the
loads of each product are rebuilt from the routes and the deliveries.
"""

import importlib.util
from unittest.mock import Mock

import numpy as np
import pytest

from config import Config
from src.solvers._routing_common import ordered_arcs, validate_variables
from src.solvers._solver_common import ProblemData
from src.solvers.MultProductProdctionRoutingProblem import (
    MultProductProdctionRoutingProblem as MPPRP,
)

HAS_CPLEX = importlib.util.find_spec("cplex") is not None
needs_cplex = pytest.mark.skipif(not HAS_CPLEX, reason="CPLEX not installed")

ORDER = [0, 1, 2, 3, 0]
DEMAND = [
    [[3, 1, 2], [2, 2, 1], [1, 3, 2]],
    [[2, 2, 1], [1, 1, 3], [2, 0, 2]],
]


def _data(demand=DEMAND, capacity=14, vehicle=8):
    products, customers, periods = len(demand), len(demand[0]), len(demand[0][0])
    nodes = customers + 1
    coordinates = [(0, 0), (4, 0), (8, 0), (0, 4)][:nodes]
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
        "I_pi0": [[0] * nodes for _ in range(products)],
        "h_pi": [[0] + [1] * customers for _ in range(products)],
        "C": vehicle,
        "f": 20,
        "a_ik": [[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in coordinates] for a in coordinates],
        "d_pit": demand,
        "weight": [0.2] * 5,
        "alpha": 0.5,
        "targets": [{f"f{j}_target": 10.0 * j for j in range(1, 6)} for _ in range(periods)],
    }


def _configure(monkeypatch, aggregated, relaxed=False):
    settings = {
        "multiobjective": False,
        "method": "GUROBY",
        "aggregate_vehicles": True,
        "symmetric_routes": False,
        "first_need_setup_cuts": False,
        "aggregated_flow": aggregated,
    }
    value = {"solver": settings, "relaxed_solution": {"use": relaxed, "replace_model": False}}
    monkeypatch.setattr(Config, "_data", Config.normalize(value))


def _restricted(monkeypatch, aggregated, **kwargs):
    _configure(monkeypatch, aggregated, **kwargs)
    return MPPRP(_data(), "/tmp", Mock(), {"start": False}, arc_order=ORDER)


def _names(solver, prefix):
    return [c.name for c in solver.model.iter_constraints() if c.name and c.name.startswith(prefix)]


# ------------------------------------------------------------------ structure


def test_one_load_per_arc_replaces_the_load_per_product(monkeypatch):
    plain = _restricted(monkeypatch, False)
    plain.createDecisionVariables()
    flow = _restricted(monkeypatch, True)
    flow.createDecisionVariables()

    arcs = sum(len(a) for a in flow.arcs_by_period.values())
    assert flow.aggregated_flow and not plain.aggregated_flow
    assert len(flow.model.F_v_i_k_t) == arcs
    assert len(flow.model.R_p_v_i_k_t) == 0
    assert len(plain.model.R_p_v_i_k_t) == arcs * plain.p
    assert flow.model.number_of_variables == plain.model.number_of_variables - arcs * plain.p + arcs
    plain.terminate()
    flow.terminate()


def test_the_flow_constraints_are_the_sums_over_the_products(monkeypatch):
    flow = _restricted(monkeypatch, True)
    flow.createDecisionVariables()
    flow.createVehiclePreventTransshipmentIntermediateNodes()
    flow.createEliminationSubroutes()
    flow.createVehicleLoadCapacityDelimited()
    customers, periods = flow.i - 1, flow.t
    assert len(_names(flow, "EQ_7_F_")) == customers * periods
    assert len(_names(flow, "EQ_8_F_")) == periods
    assert len(_names(flow, "EQ_9_F_")) == sum(len(a) for a in flow.arcs_by_period.values())
    assert _names(flow, "EQ_7_p_") == [] and _names(flow, "EQ_8_p_") == []
    flow.terminate()


def test_only_the_restricted_directed_stage_uses_it(monkeypatch):
    _configure(monkeypatch, True)
    unrestricted = MPPRP(_data(), "/tmp", Mock(), {"start": False})
    assert unrestricted.aggregated_flow is False  # the full model has cycles to forbid
    plan = {"X": np.zeros((2, 3)), "Y": np.zeros((2, 3)), "delivery_totals": np.zeros((2, 4, 3))}
    fixed = MPPRP(_data(), "/tmp", Mock(), {"start": False}, arc_order=ORDER, fixed_plan=plan)
    assert fixed.aggregated_flow is False


def test_config_default_is_off_and_validated():
    assert Config.normalize({})["solver"]["aggregated_flow"] is False
    with pytest.raises(ValueError, match="aggregated_flow"):
        Config.normalize({"solver": {"aggregated_flow": "sim"}})


# ---------------------------------------------------------------- equivalence


def _lp(monkeypatch, aggregated):
    _configure(monkeypatch, aggregated, relaxed=True)
    solver = MPPRP(_data(), "/tmp", Mock(), {"start": False}, arc_order=ORDER)
    solver.solver(timeLimit=30, numThreads=1)  # builds the model, the solve is skipped
    solver.generteRelax(REPLACE_MODEL=False)
    value = solver.relaxedModelObjVal
    solver.terminate()
    return value


@needs_cplex
def test_the_linear_relaxation_is_the_same(monkeypatch):
    assert _lp(monkeypatch, True) == pytest.approx(_lp(monkeypatch, False), rel=1e-7)


def _solve(monkeypatch, aggregated):
    _configure(monkeypatch, aggregated)
    solver = MPPRP(_data(), "/tmp", Mock(), {"start": False}, arc_order=ORDER)
    solver.solver(timeLimit=30, numThreads=1)
    values = solver.get_snapshot()
    objective = solver.model.objective_value
    solver.terminate()
    return objective, values


@needs_cplex
def test_the_optimum_is_the_same_and_the_loads_by_product_are_rebuilt(monkeypatch):
    plain_objective, _ = _solve(monkeypatch, False)
    flow_objective, values = _solve(monkeypatch, True)

    assert flow_objective == pytest.approx(plain_objective, rel=1e-7)
    report = validate_variables(ProblemData.from_map(_data()), values, ordered_arcs(ORDER))
    assert report["feasible"], report["violations"]
    # the loads handed to the rest of the pipeline are per product again
    assert values["R"] and all(len(key) == 5 for key in values["R"])


@needs_cplex
def test_a_start_with_loads_by_product_is_accepted(monkeypatch):
    _, values = _solve(monkeypatch, True)
    _configure(monkeypatch, True)
    solver = MPPRP(_data(), "/tmp", Mock(), {"start": True, "variables": values}, arc_order=ORDER)
    solver.solver(timeLimit=30, numThreads=1)
    assert solver.solCount == 1
    solver.terminate()
