import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import constants
from config.config import Config


def _valid_config():
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def test_normalize_adds_relaxed_solution_use_default():
    configured = _valid_config()
    configured["relaxed_solution"].pop("use")

    normalized = Config.normalize(configured)

    assert normalized["relaxed_solution"]["use"] is False


def test_normalize_adds_target_use_relaxation_default():
    configured = _valid_config()
    configured["relaxed_solution"].pop("target_use_relaxation")

    normalized = Config.normalize(configured)

    assert normalized["relaxed_solution"]["target_use_relaxation"] is True


def test_normalize_adds_symmetry_breaking_default():
    configured = _valid_config()
    configured["solver"].pop("symmetry_breaking")

    normalized = Config.normalize(configured)

    assert normalized["solver"]["symmetry_breaking"]["hc1"] is False


def test_normalize_adds_coelho_inequalities_default():
    configured = _valid_config()
    configured["solver"].pop("coelho_inequalities")

    normalized = Config.normalize(configured)

    assert normalized["solver"]["coelho_inequalities"] is False


def test_normalize_adds_rounded_capacity_inequalities_defaults():
    configured = _valid_config()
    configured["solver"].pop("rounded_capacity_inequalities")

    normalized = Config.normalize(configured)

    assert normalized["solver"]["rounded_capacity_inequalities"] == {
        "enabled": False,
        "node_frequency": 50,
        "max_non_root_node": 200,
        "max_cuts_per_callback": 20,
        "max_cuts_per_non_root_callback": 3,
        "min_violation": 1e-6,
    }


def test_normalize_adds_positive_only_deviations_default():
    configured = _valid_config()
    configured["solver"].pop("goal_programming")

    normalized = Config.normalize(configured)

    assert normalized["solver"]["goal_programming"]["positive_only_deviations"] is True


def test_normalize_adds_objective_scale_default():
    configured = _valid_config()
    configured["solver"].pop("objective_scale", None)

    normalized = Config.normalize(configured)

    assert normalized["solver"]["objective_scale"] == 1.0


def test_normalize_keeps_objective_scale():
    configured = _valid_config()
    configured["solver"]["objective_scale"] = 10000

    normalized = Config.normalize(configured)

    assert normalized["solver"]["objective_scale"] == 10000.0


def test_normalize_adds_strengthened_bounds_default():
    configured = _valid_config()
    configured["solver"].pop("strengthened_bounds")

    normalized = Config.normalize(configured)

    assert normalized["solver"]["strengthened_bounds"] is True


def test_normalize_accepts_disabled_strengthened_bounds():
    configured = _valid_config()
    configured["solver"]["strengthened_bounds"] = False

    normalized = Config.normalize(configured)

    assert normalized["solver"]["strengthened_bounds"] is False


def test_normalize_accepts_current_config_file():
    normalized = Config.normalize(_valid_config())

    assert normalized["solver"]["timeLimit"] == 3600
    assert normalized["solver"]["method"] == "PSO"


def test_snapshot_returns_effective_config_as_an_isolated_copy():
    effective_config = Config.normalize(_valid_config())

    with patch.object(Config, "_data", effective_config):
        snapshot = Config.snapshot()
        snapshot["solver"]["symmetry_breaking"]["hc1"] = True

        next_snapshot = Config.snapshot()

    assert next_snapshot["relaxed_solution"]["use"] is False
    assert next_snapshot["solver"]["symmetry_breaking"]["hc1"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("solver", "timeLimit"), 0, "timeLimit"),
        (("solver", "method"), "invalid", "method"),
        (("solver", "threadsLimit"), 0, "threadsLimit"),
        (("workers", "num"), -1, "workers.num"),
        (("logging", "level"), "verbose", "logging.level"),
        (("solver", "multiobjective"), "true", "multiobjective"),
        (("solver", "objective_scale"), 0, "objective_scale"),
        (("solver", "objective_scale"), -1, "objective_scale"),
        (("solver", "objective_scale"), "1e4", "objective_scale"),
        (("solver", "objective_scale"), True, "objective_scale"),
        (("solver", "objective_scale"), float("inf"), "objective_scale"),
        (("solver", "strengthened_bounds"), "false", "strengthened_bounds"),
        (("solver", "symmetry_breaking", "hc1"), "false", "symmetry_breaking.hc1"),
        (("solver", "coelho_inequalities"), "false", "coelho_inequalities"),
        (
            ("solver", "rounded_capacity_inequalities", "enabled"),
            "false",
            "rounded_capacity_inequalities.enabled",
        ),
        (
            ("solver", "rounded_capacity_inequalities", "node_frequency"),
            0,
            "rounded_capacity_inequalities.node_frequency",
        ),
        (
            ("solver", "goal_programming", "positive_only_deviations"),
            "false",
            "goal_programming.positive_only_deviations",
        ),
        (
            ("relaxed_solution", "target_use_relaxation"),
            "false",
            "relaxed_solution.target_use_relaxation",
        ),
        (("instance", "dir"), "", "instance.dir"),
        (("instance", "files"), "DATA_PRP_20C", "instance.files"),
    ],
)
def test_normalize_rejects_invalid_runtime_controls(path, value, message):
    configured = copy.deepcopy(_valid_config())
    target = configured
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    with pytest.raises(ValueError, match=message):
        Config.normalize(configured)


# ------------------------------------------------------------------ experiments


def _with_experiments(experiments, **solver):
    configured = _valid_config()
    configured.pop("experiments", None)
    configured["solver"].update(solver)
    configured["instance"]["output"] = "./out/"
    configured["experiments"] = experiments
    return Config.normalize(configured)


def test_experiments_default_to_a_single_run_with_the_base_output(monkeypatch):
    configured = _valid_config()
    configured.pop("experiments", None)
    monkeypatch.setattr(Config, "_data", Config.normalize(configured))

    resolved = Config.experiments()

    assert [name for name, _ in resolved] == ["default"]
    assert resolved[0][1]["instance"]["output"] == configured["instance"]["output"]
    assert "experiments" not in resolved[0][1]


def test_experiments_merge_overrides_in_depth(monkeypatch):
    base = _with_experiments(
        [
            {
                "name": "mat",
                "overrides": {
                    "solver": {
                        "matheuristic": {
                            "enabled": True,
                            "restricted": {"time_limit": 3600},
                        },
                        "polishing": {"after_seconds": 3000},
                    }
                },
            },
            {"name": "plain"},
        ]
    )
    monkeypatch.setattr(Config, "_data", base)

    (mat_name, mat), (plain_name, plain) = Config.experiments()

    assert (mat_name, plain_name) == ("mat", "plain")
    assert mat["instance"]["output"] == "./out/mat/"
    assert plain["instance"]["output"] == "./out/plain/"
    assert mat["solver"]["matheuristic"]["enabled"] is True
    assert mat["solver"]["matheuristic"]["restricted"]["time_limit"] == 3600
    # sibling keys of the override survive and the other experiment is untouched
    assert mat["solver"]["matheuristic"]["tsp"] == base["solver"]["matheuristic"]["tsp"]
    assert mat["solver"]["polishing"]["after_seconds"] == 3000
    assert plain["solver"]["polishing"]["after_seconds"] is None
    assert plain["solver"]["matheuristic"] == base["solver"]["matheuristic"]
    assert mat["experiment"] == "mat" and plain["experiment"] == "plain"
    assert mat["solver"]["telemetry"]["experiment_id"] == "mat"
    assert "experiments" not in mat


@pytest.mark.parametrize(
    ("experiments", "message"),
    [
        ([{"name": "a"}, {"name": "a"}], "repetido"),
        ([{"name": "a b"}], "name"),
        ([{"name": ""}], "name"),
        ([{"overrides": {}}], "name"),
        ({"name": "a"}, "lista"),
        ([{"name": "a", "overrides": "x"}], "overrides"),
    ],
)
def test_invalid_experiment_lists_are_rejected(experiments, message):
    with pytest.raises(ValueError, match=message):
        _with_experiments(experiments)


@pytest.mark.parametrize(
    "overrides",
    [
        {"instance": {"output": "./other/"}},
        {"workers": {"num": 2}},
        {"experiments": []},
    ],
)
def test_forbidden_overrides_are_rejected(monkeypatch, overrides):
    monkeypatch.setattr(
        Config, "_data", _with_experiments([{"name": "a", "overrides": overrides}])
    )

    with pytest.raises(ValueError, match="não pode alterar"):
        Config.experiments()


def test_an_invalid_override_fails_before_anything_runs(monkeypatch):
    monkeypatch.setattr(
        Config,
        "_data",
        _with_experiments(
            [
                {"name": "ok"},
                {
                    "name": "bad",
                    "overrides": {"solver": {"polishing": {"after_seconds": -1}}},
                },
            ]
        ),
    )

    with pytest.raises(ValueError, match="experiments\\[bad\\].*polishing"):
        Config.experiments()


def test_experiment_output_cannot_collide_with_the_targets_folder(monkeypatch):
    configured = _with_experiments([{"name": "target"}])
    configured["postprocessing"]["output"] = "./out/target/"
    monkeypatch.setattr(Config, "_data", configured)

    with pytest.raises(ValueError, match="coincide"):
        Config.experiments()


def test_replace_installs_a_normalized_copy(monkeypatch):
    monkeypatch.setattr(Config, "_data", None)
    snapshot = {"solver": {"timeLimit": 77}}

    Config.replace(snapshot)
    snapshot["solver"]["timeLimit"] = 1

    assert Config.get_nested("solver", "timeLimit") == 77
    assert Config.get_nested("solver", "objective_scale") == 1.0


def test_production_config_declares_the_base_formulation_experiments():
    configured = Config.normalize(_valid_config())

    names = [item["name"] for item in configured["experiments"]]
    assert names == ["base_mip_5c", "base_mip_10c", "base_mip_20c_a001", "base_mip_20c_a099",
                     "pso_5c", "pso_10c", "pso_20c",
                     "pso_5c_a001", "pso_10c_a001", "pso_20c_a001",
                     "mip_agg_20c", "mip_sym_20c", "mip_fl_20c", "mip_fl_cuts_20c",
                     "pso_mip_20c", "matheuristic_mip_20c", "matheuristic_pure_20c",
                     "base_cuts_20c_a001", "base_cuts_20c_a099"]
    assert configured["solver"]["total_time_budget"] is True
    assert configured["solver"]["threadsLimit"] == 1
    assert configured["solver"]["goal_programming"]["optimize_f1"] is False


def test_the_pso_experiments_run_the_pso_alone(monkeypatch):
    """No matheuristic and no CPLEX call, neither as exact solver nor for bounds."""
    monkeypatch.setattr(Config, "_data", Config.normalize(_valid_config()))
    resolved = dict(Config.experiments())

    for size in (5, 10, 20):
        solver = resolved[f"pso_{size}c"]["solver"]
        assert resolved[f"pso_{size}c"]["instance"]["files"] == [f"DATA_PRP_{size}C"]
        assert solver["method"] == "PSO"
        assert solver["matheuristic"]["enabled"] is False
        assert solver["pso"]["return_heuristic_result_without_cplex"] is True
        assert solver["pso"]["use_as_mip_start"] is False
        assert solver["pso"]["lot_sizing_bounds"]["enabled"] is False
        assert solver["pso"]["time_limit"] == 3600
        assert solver["goal_programming"]["optimize_f1"] is False
        assert resolved[f"pso_{size}c"]["postprocessing"]["output"] == "./out/target/"


def test_the_pso_experiments_cover_both_alphas_once(monkeypatch):
    """Each size runs alpha 0.99 and 0.01, and the pair differs in nothing else."""
    monkeypatch.setattr(Config, "_data", Config.normalize(_valid_config()))
    resolved = dict(Config.experiments())

    for size in (5, 10, 20):
        first, second = resolved[f"pso_{size}c"], resolved[f"pso_{size}c_a001"]
        assert first["solver"]["alphas"] is None and constants.ALPHA == [0.99]
        assert second["solver"]["alphas"] == [0.01]
        telemetry = {**second["solver"]["telemetry"], "experiment_id": f"pso_{size}c"}
        assert {**second["solver"], "telemetry": telemetry, "alphas": None} == first["solver"]
        assert second["instance"]["files"] == first["instance"]["files"]


def _comparison(monkeypatch):
    monkeypatch.setattr(Config, "_data", Config.normalize(_valid_config()))
    resolved = dict(Config.experiments())
    names = ["mip_agg_20c", "mip_sym_20c", "mip_fl_20c", "mip_fl_cuts_20c",
             "pso_mip_20c", "matheuristic_mip_20c", "matheuristic_pure_20c"]
    for name in names:
        config, solver = resolved[name], resolved[name]["solver"]
        assert config["instance"]["files"] == ["DATA_PRP_20C"], name
        assert solver["alphas"] == [0.01, 0.99], name
        assert solver["timeLimit"] == 3600 and solver["total_time_budget"] is True, name
        assert solver["threadsLimit"] == 1 and solver["polishing"]["after_seconds"] is None, name
        assert solver["goal_programming"]["optimize_f1"] is False, name
        assert solver["coelho_inequalities"] is False and solver["aggregated_flow"] is False, name
    return {name: resolved[name]["solver"] for name in names}


def _formulation(solver):
    return tuple(solver[key] for key in ("aggregate_vehicles", "symmetric_routes", "facility_location",
                                         "strengthened_bounds", "first_need_setup_cuts"))


def test_the_mip_experiments_add_one_reformulation_at_a_time(monkeypatch):
    solvers = _comparison(monkeypatch)

    assert _formulation(solvers["mip_agg_20c"]) == (True, False, "none", False, False)
    assert solvers["mip_agg_20c"]["visit_delivery_bounds"] is False
    assert _formulation(solvers["mip_sym_20c"]) == (True, True, "none", False, False)
    assert _formulation(solvers["mip_fl_20c"]) == (True, True, "echelon", False, False)
    assert _formulation(solvers["mip_fl_cuts_20c"]) == (True, True, "echelon", True, True)
    for name in ("mip_agg_20c", "mip_sym_20c", "mip_fl_20c", "mip_fl_cuts_20c"):
        assert solvers[name]["method"] == "GUROBY" and solvers[name]["matheuristic"]["enabled"] is False


def test_the_hybrids_use_the_best_formulation(monkeypatch):
    solvers = _comparison(monkeypatch)
    best = _formulation(solvers["mip_fl_cuts_20c"])

    pso, mat = solvers["pso_mip_20c"], solvers["matheuristic_mip_20c"]
    assert _formulation(pso) == best and _formulation(mat) == best
    assert pso["method"] == "PSO" and pso["matheuristic"]["enabled"] is False
    assert pso["pso"]["use_as_mip_start"] is True
    assert pso["pso"]["return_heuristic_result_without_cplex"] is False
    assert mat["method"] == "GUROBY" and mat["matheuristic"]["use_as"] == "exact_start"


def test_the_matheuristic_has_no_start_and_improves_the_routes(monkeypatch):
    solvers = _comparison(monkeypatch)

    pure = solvers["matheuristic_pure_20c"]["matheuristic"]
    hybrid = solvers["matheuristic_mip_20c"]["matheuristic"]
    for settings in (pure, hybrid):
        assert settings["enabled"] is True and settings["start"] == "none"
        assert settings["route_improvement"] == {"enabled": True, "time_limit": 30}
    assert pure["use_as"] == "final"
    # The improvement has to fit in the total budget after the restricted stage.
    total = solvers["matheuristic_pure_20c"]["timeLimit"]
    assert pure["tsp"]["time_limit"] + pure["restricted"]["time_limit"] + 30 <= total


def test_the_base_model_with_cuts_changes_only_the_three_reinforcements(monkeypatch):
    monkeypatch.setattr(Config, "_data", Config.normalize(_valid_config()))
    resolved = dict(Config.experiments())
    options = ("strengthened_bounds", "first_need_setup_cuts", "visit_delivery_bounds")

    for tag in ("a001", "a099"):
        base, cuts = resolved[f"base_mip_20c_{tag}"], resolved[f"base_cuts_20c_{tag}"]
        assert all(cuts["solver"][key] is True and base["solver"][key] is False for key in options)
        telemetry = {**cuts["solver"]["telemetry"], "experiment_id": f"base_mip_20c_{tag}"}
        assert {**cuts["solver"], "telemetry": telemetry,
                **{key: False for key in options}} == base["solver"]
        assert cuts["instance"]["files"] == base["instance"]["files"]


def test_each_base_experiment_runs_the_initial_formulation(monkeypatch):
    """Vehicle-indexed MIP alone: no later reformulation, heuristic or polishing."""
    monkeypatch.setattr(Config, "_data", Config.normalize(_valid_config()))
    resolved = dict(Config.experiments())

    sizes = {"base_mip_5c": ("DATA_PRP_5C", [0.01, 0.99]),
             "base_mip_10c": ("DATA_PRP_10C", [0.01, 0.99]),
             "base_mip_20c_a001": ("DATA_PRP_20C", [0.01]),
             "base_mip_20c_a099": ("DATA_PRP_20C", [0.99])}
    for name, (folder, alphas) in sizes.items():
        config, solver = resolved[name], resolved[name]["solver"]
        assert config["instance"]["files"] == [folder]
        assert solver["alphas"] == alphas
        assert solver["method"] == "GUROBY" and solver["timeLimit"] == 3600
        for option in ("aggregate_vehicles", "symmetric_routes", "first_need_setup_cuts",
                       "strengthened_bounds", "visit_delivery_bounds", "coelho_inequalities",
                       "aggregated_flow"):
            assert solver[option] is False, (name, option)
        assert solver["facility_location"] == "none"
        assert solver["matheuristic"]["enabled"] is False
        assert solver["polishing"]["after_seconds"] is None
        assert solver["symmetry_breaking"]["hc1"] is False


def _generation(**changes):
    configured = Config.snapshot()
    block = configured["target_generation"]
    for path, value in changes.items():
        node = block
        keys = path.split(".")
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
    return configured


def test_target_generation_defaults_cover_the_requested_scope_and_method():
    block = Config.normalize({})["target_generation"]

    assert block["instance"]["files"] == ["DATA_PRP_5C", "DATA_PRP_10C", "DATA_PRP_20C"]
    assert block["formulation"]["symmetric_routes"] is True
    assert block["formulation"]["aggregate_vehicles"] is True
    assert block["factor"] == 0.3
    assert block["nadir"] == {"method": "face", "epsilon": 1e-6}
    assert block["lp"] == {"algorithm": "dual", "time_limit": 1800}
    assert block["weights"] == [[1 if j == k else 0 for j in range(5)] for k in range(5)]
    assert block["output"] == "./out/target/"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"instance.files": []}, "instance.files"),
        ({"formulation.symmetric_routes": True, "formulation.visit_delivery_bounds": True,
          "formulation.aggregate_vehicles": False}, "symmetric_routes exige"),
        ({"formulation.symmetric_routes": True, "formulation.visit_delivery_bounds": False},
         "visit_delivery_bounds=false só vale"),
        ({"formulation.coelho_inequalities": "sim"}, "booleano"),
        ({"relaxation.target_use_relaxation": False}, "target_use_relaxation"),
        ({"weights": [[1, 0, 0, 0, 0]] * 5}, "weights"),
        ({"weights": [[0.5, 0.5, 0, 0, 0]] + [[0, 1, 0, 0, 0]] * 4}, "weights"),
        ({"factor": 1.5}, "factor"),
        ({"nadir.method": "ideal"}, "nadir.method"),
        ({"nadir.epsilon": 0}, "nadir.epsilon"),
        ({"lp.algorithm": "barrier"}, "lp.algorithm"),
        ({"lp.time_limit": 0}, "lp.time_limit"),
        ({"lp.time_limit": -5}, "lp.time_limit"),
        ({"lp.time_limit": "30"}, "lp.time_limit"),
        ({"lp.time_limit": True}, "lp.time_limit"),
        ({"lp.time_limit": None}, "lp.time_limit"),
        ({"output": ""}, "output"),
    ],
)
def test_target_generation_rejects_invalid_settings(change, message):
    with pytest.raises(ValueError, match=message):
        Config.normalize(_generation(**change))


def test_target_generation_accepts_a_permutation_of_the_unit_weights():
    rows = [[0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]]
    assert Config.normalize(_generation(weights=rows))["target_generation"]["weights"] == rows
