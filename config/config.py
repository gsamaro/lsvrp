import copy
import json
import math
import os
import re
from pathlib import Path


class Config:
    _data = None
    _DEFAULTS = {
        "solver": {
            "matheuristic": {
                "enabled": False,
                "use_as": "final",
                "tsp": {"time_limit": 10},
                "restricted": {"time_limit": 60},
                "start": "decoder",
                "route_improvement": {"enabled": True, "time_limit": 30},
                "debug": {"enabled": False},
            },
            "pso": {
                "time_limit": None,
                "lot_sizing_bounds": {"integer_variables": False},
                "decoder": {
                    "setup_threshold": 0.5,
                    "routing": "savings_2opt",
                    "delivery": "lookahead",
                    "delivery_threshold": 0.5,
                    "max_cover": 2,
                    "fleet_utilization": 0.9,
                },
                "initial_bias": {"delivery": 3.0, "production": 1.0},
            },
            "threadsLimit": 1,
            "timeLimit": 3600,
            "method": "PSO",
            "multiobjective": True,
            "strengthened_bounds": True,
            "aggregate_vehicles": False,
            "symmetric_routes": False,
            "first_need_setup_cuts": True,
            "facility_location": "none",
            "aggregated_flow": False,
            "alphas": None,
            "visit_delivery_bounds": True,
            "objective_scale": 1.0,
            "total_time_budget": False,
            "polishing": {"after_seconds": None},
            "goal_programming": {
                "positive_only_deviations": True,
                "optimize_f1": True,
            },
            "symmetry_breaking": {"hc1": False},
            "coelho_inequalities": False,
            "rounded_capacity_inequalities": {
                "enabled": False,
                "node_frequency": 50,
                "max_non_root_node": 200,
                "max_cuts_per_callback": 20,
                "max_cuts_per_non_root_callback": 3,
                "min_violation": 1e-6,
            },
        },
        "workers": {"num": "auto"},
        "logging": {"level": "INFO"},
        "instance": {"dir": "./data/", "output": "./out/", "files": []},
        "relaxed_solution": {
            "replace_model": True,
            "use": False,
            "target_use_relaxation": True,
        },
        "postprocessing": {"build_target": False, "output": "./out/target/"},
        "target_generation": {
            "instance": {"files": ["DATA_PRP_5C", "DATA_PRP_10C", "DATA_PRP_20C"]},
            "formulation": {
                "aggregate_vehicles": True,
                "symmetric_routes": True,
                "strengthened_bounds": True,
                "coelho_inequalities": False,
                "symmetry_breaking_hc1": False,
                "first_need_setup_cuts": True,
            },
            "relaxation": {"target_use_relaxation": True},
            "weights": [
                [1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
            ],
            "factor": 0.3,
            "nadir": {"method": "face", "epsilon": 1e-6},
            "lp": {"algorithm": "dual", "time_limit": 1800},
            "output": "./out/target/",
        },
    }

    @classmethod
    def load(cls):
        if cls._data is None:
            config_path = Path(__file__).parent / "config.json"
            with open(config_path, "r", encoding="utf-8") as f:
                cls._data = cls.normalize(json.load(f))

    # Keys an experiment cannot override: the output folder is derived from the
    # experiment name, the worker pool is shared by every experiment of a job, and
    # the experiment list/name are managed by ``experiments``.
    _EXPERIMENT_FORBIDDEN = (
        ("instance", "output"),
        ("workers",),
        ("experiments",),
        ("experiment",),
    )
    _EXPERIMENT_NAME = re.compile(r"^[A-Za-z0-9_-]+$")

    @classmethod
    def replace(cls, snapshot):
        """Install a complete configuration (used per experiment and by workers)."""
        cls._data = cls.normalize(copy.deepcopy(snapshot))

    @classmethod
    def experiments(cls):
        """Resolve ``experiments`` into ``[(name, config)]``, validating all of them.

        Each experiment is the base configuration (without ``experiments``) with its
        ``overrides`` deep-merged on top, writing under ``<instance.output>/<name>/``.
        Without ``experiments`` a single ``default`` item keeps the base output.
        """
        cls.load()
        base = copy.deepcopy(cls._data)
        listed = base.pop("experiments", None)
        if not listed:
            base["experiment"] = "default"
            return [("default", base)]

        base_output = base["instance"]["output"].rstrip("/\\")
        resolved = []
        for item in listed:
            name = item["name"]
            overrides = item.get("overrides") or {}
            for path in cls._EXPERIMENT_FORBIDDEN:
                if cls._has_path(overrides, path):
                    raise ValueError(
                        f"config.experiments[{name}].overrides não pode alterar "
                        f"{'.'.join(path)}"
                    )
            merged = cls._merge_defaults(base, copy.deepcopy(overrides))
            merged["instance"]["output"] = f"{base_output}/{name}/"
            if os.path.normpath(merged["instance"]["output"]) == os.path.normpath(
                merged["postprocessing"]["output"]
            ):
                raise ValueError(
                    f"config.experiments[{name}]: a pasta do experimento coincide "
                    "com postprocessing.output"
                )
            merged["experiment"] = name
            telemetry = merged["solver"].setdefault("telemetry", {})
            if not overrides.get("solver", {}).get("telemetry", {}).get("experiment_id"):
                telemetry["experiment_id"] = name
            try:
                resolved.append((name, cls.normalize(merged)))
            except ValueError as error:
                raise ValueError(f"config.experiments[{name}]: {error}") from error
        return resolved

    @staticmethod
    def _has_path(data, path):
        for key in path:
            if not isinstance(data, dict) or key not in data:
                return False
            data = data[key]
        return True

    @classmethod
    def _validate_experiments(cls, listed):
        if listed is None:
            return
        if not isinstance(listed, list):
            raise ValueError("config.experiments deve ser uma lista")
        names = set()
        for position, item in enumerate(listed):
            if not isinstance(item, dict):
                raise ValueError(f"config.experiments[{position}] deve ser um objeto")
            name = item.get("name")
            if not isinstance(name, str) or not cls._EXPERIMENT_NAME.match(name):
                raise ValueError(
                    f"config.experiments[{position}].name deve usar apenas "
                    "letras, números, '_' e '-'"
                )
            if name in names:
                raise ValueError(f"config.experiments tem nome repetido: {name}")
            names.add(name)
            overrides = item.get("overrides", {})
            if overrides is not None and not isinstance(overrides, dict):
                raise ValueError(
                    f"config.experiments[{name}].overrides deve ser um objeto"
                )

    @classmethod
    def _merge_defaults(cls, defaults, configured):
        merged = {}
        configured = configured or {}
        for key, default in defaults.items():
            value = configured.get(key, default)
            if isinstance(default, dict):
                if value is not None and not isinstance(value, dict):
                    raise ValueError(f"config.{key} deve ser um objeto")
                merged[key] = cls._merge_defaults(default, value)
            else:
                merged[key] = value

        for key, value in configured.items():
            if key not in merged:
                merged[key] = value
        return merged

    @classmethod
    def normalize(cls, configured):
        if not isinstance(configured, dict):
            raise ValueError("config deve ser um objeto JSON")

        normalized = cls._merge_defaults(cls._DEFAULTS, configured)
        cls.validate(normalized)
        return normalized

    @classmethod
    def validate(cls, configured):
        solver = configured["solver"]
        time_limit = solver["timeLimit"]
        try:
            time_limit = int(time_limit)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "config.solver.timeLimit deve ser um inteiro positivo"
            ) from error
        if isinstance(solver["timeLimit"], bool) or time_limit <= 0:
            raise ValueError("config.solver.timeLimit deve ser um inteiro positivo")
        solver["timeLimit"] = time_limit

        method = str(solver["method"]).upper()
        if method not in {"GUROBY", "PSO"}:
            raise ValueError("config.solver.method deve ser GUROBY ou PSO")
        solver["method"] = method

        threads_limit = solver["threadsLimit"]
        if threads_limit is None or threads_limit == "None":
            solver["threadsLimit"] = None
        elif (
            isinstance(threads_limit, bool)
            or not isinstance(threads_limit, int)
            or threads_limit <= 0
        ):
            raise ValueError(
                "config.solver.threadsLimit deve ser um inteiro positivo ou None"
            )

        cls._validate_bool(solver["multiobjective"], "config.solver.multiobjective")
        cls._validate_bool(
            solver["strengthened_bounds"], "config.solver.strengthened_bounds"
        )
        cls._validate_bool(
            solver["aggregate_vehicles"], "config.solver.aggregate_vehicles"
        )
        cls._validate_bool(
            solver["symmetric_routes"], "config.solver.symmetric_routes"
        )
        cls._validate_bool(
            solver["first_need_setup_cuts"], "config.solver.first_need_setup_cuts"
        )
        cls._validate_bool(solver["aggregated_flow"], "config.solver.aggregated_flow")
        cls._validate_alphas(solver["alphas"])
        cls._validate_bool(
            solver["visit_delivery_bounds"], "config.solver.visit_delivery_bounds"
        )
        if solver["symmetric_routes"] and not solver["visit_delivery_bounds"]:
            raise ValueError(
                "config.solver.visit_delivery_bounds=false só vale com "
                "config.solver.symmetric_routes=false"
            )
        if solver["facility_location"] not in {"none", "echelon", "customer"}:
            raise ValueError(
                "config.solver.facility_location deve ser none, echelon ou customer"
            )
        if solver["symmetric_routes"] and not solver["aggregate_vehicles"]:
            raise ValueError(
                "config.solver.symmetric_routes exige config.solver.aggregate_vehicles"
            )
        objective_scale = solver["objective_scale"]
        if (
            isinstance(objective_scale, bool)
            or not isinstance(objective_scale, (int, float))
            or not math.isfinite(objective_scale)
            or objective_scale <= 0
        ):
            raise ValueError("config.solver.objective_scale deve ser um número positivo")
        solver["objective_scale"] = float(objective_scale)
        cls._validate_bool(
            solver["total_time_budget"], "config.solver.total_time_budget"
        )
        after_seconds = solver["polishing"]["after_seconds"]
        if after_seconds is not None and (
            isinstance(after_seconds, bool)
            or not isinstance(after_seconds, (int, float))
            or not math.isfinite(after_seconds)
            or after_seconds <= 0
        ):
            raise ValueError(
                "config.solver.polishing.after_seconds deve ser um número positivo ou null"
            )
        cls._validate_experiments(configured.get("experiments"))
        goal_programming = solver["goal_programming"]
        cls._validate_bool(
            goal_programming["positive_only_deviations"],
            "config.solver.goal_programming.positive_only_deviations",
        )
        cls._validate_bool(
            goal_programming["optimize_f1"],
            "config.solver.goal_programming.optimize_f1",
        )
        cls._validate_bool(
            solver["coelho_inequalities"], "config.solver.coelho_inequalities"
        )
        rounded_capacity = solver["rounded_capacity_inequalities"]
        cls._validate_bool(
            rounded_capacity["enabled"],
            "config.solver.rounded_capacity_inequalities.enabled",
        )
        for key in (
            "node_frequency",
            "max_non_root_node",
            "max_cuts_per_callback",
            "max_cuts_per_non_root_callback",
        ):
            value = rounded_capacity[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"config.solver.rounded_capacity_inequalities.{key} "
                    "deve ser um inteiro positivo"
                )
        min_violation = rounded_capacity["min_violation"]
        if (
            isinstance(min_violation, bool)
            or not isinstance(min_violation, (int, float))
            or min_violation < 0
        ):
            raise ValueError(
                "config.solver.rounded_capacity_inequalities.min_violation "
                "deve ser um numero nao negativo"
            )
        symmetry_breaking = solver["symmetry_breaking"]
        cls._validate_bool(
            symmetry_breaking["hc1"], "config.solver.symmetry_breaking.hc1"
        )
        mat = solver["matheuristic"]
        cls._validate_bool(mat["enabled"], "config.solver.matheuristic.enabled")
        cls._validate_bool(
            mat["debug"]["enabled"], "config.solver.matheuristic.debug.enabled"
        )
        cls._validate_bool(
            mat["route_improvement"]["enabled"],
            "config.solver.matheuristic.route_improvement.enabled",
        )
        if mat["start"] not in {"legacy", "decoder", "pso", "none"}:
            raise ValueError(
                "config.solver.matheuristic.start deve ser legacy, decoder, pso ou none"
            )
        if not isinstance(mat["use_as"], str) or mat["use_as"] not in {
            "final",
            "exact_start",
            "pso_start",
        }:
            raise ValueError("config.solver.matheuristic.use_as inválido")
        for stage in ("tsp", "restricted", "route_improvement"):
            value = mat[stage]["time_limit"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"config.solver.matheuristic.{stage}.time_limit deve ser positivo"
                )
        if mat["enabled"]:
            destination = {"exact_start": "GUROBY", "pso_start": "PSO"}.get(
                mat["use_as"]
            )
            if destination and solver["method"] != destination:
                raise ValueError(
                    "solver.method deve corresponder ao destino da matheurística"
                )
            if (
                configured["postprocessing"]["build_target"]
                or configured["relaxed_solution"]["use"]
            ):
                raise ValueError(
                    "Matheurística incompatível com build_target ou relaxed_solution.use"
                )
        limit = solver["pso"]["time_limit"]
        if limit is not None and (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit <= 0
        ):
            raise ValueError("config.solver.pso.time_limit deve ser positivo ou null")
        solver["pso"]["lot_sizing_bounds"]["integer_variables"] = False
        decoder = solver["pso"]["decoder"]
        threshold = decoder["setup_threshold"]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 <= threshold < 1
        ):
            raise ValueError(
                "config.solver.pso.decoder.setup_threshold deve estar em [0, 1)"
            )
        if decoder["routing"] not in {"nearest_neighbor", "savings_2opt"}:
            raise ValueError(
                "config.solver.pso.decoder.routing deve ser nearest_neighbor "
                "ou savings_2opt"
            )
        if decoder["delivery"] not in {"just_in_time", "lookahead"}:
            raise ValueError(
                "config.solver.pso.decoder.delivery deve ser just_in_time "
                "ou lookahead"
            )
        delivery_threshold = decoder["delivery_threshold"]
        if (
            isinstance(delivery_threshold, bool)
            or not isinstance(delivery_threshold, (int, float))
            or not 0 <= delivery_threshold < 1
        ):
            raise ValueError(
                "config.solver.pso.decoder.delivery_threshold deve estar em [0, 1)"
            )
        max_cover = decoder["max_cover"]
        if (
            isinstance(max_cover, bool)
            or not isinstance(max_cover, int)
            or max_cover < 1
        ):
            raise ValueError(
                "config.solver.pso.decoder.max_cover deve ser um inteiro positivo"
            )
        for key, value in solver["pso"]["initial_bias"].items():
            if (
                key not in {"delivery", "production"}
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(
                    "config.solver.pso.initial_bias aceita delivery e production "
                    "nao negativos"
                )
        utilization = decoder["fleet_utilization"]
        if (
            isinstance(utilization, bool)
            or not isinstance(utilization, (int, float))
            or not 0 < utilization <= 1
        ):
            raise ValueError(
                "config.solver.pso.decoder.fleet_utilization deve estar em (0, 1]"
            )
        cls._validate_workers(configured["workers"]["num"])

        level = configured["logging"]["level"]
        if not isinstance(level, str) or level.upper() not in {"DEBUG", "INFO", "OFF"}:
            raise ValueError("config.logging.level deve ser DEBUG, INFO ou OFF")
        configured["logging"]["level"] = level.upper()

        instance = configured["instance"]
        cls._validate_path(instance["dir"], "config.instance.dir")
        cls._validate_path(instance["output"], "config.instance.output")
        if not isinstance(instance["files"], list) or not all(
            isinstance(value, str) and value.strip() for value in instance["files"]
        ):
            raise ValueError(
                "config.instance.files deve ser uma lista de strings não vazias"
            )

        relaxed = configured["relaxed_solution"]
        cls._validate_bool(
            relaxed["replace_model"], "config.relaxed_solution.replace_model"
        )
        cls._validate_bool(relaxed["use"], "config.relaxed_solution.use")
        cls._validate_bool(
            relaxed["target_use_relaxation"],
            "config.relaxed_solution.target_use_relaxation",
        )

        postprocessing = configured["postprocessing"]
        cls._validate_bool(
            postprocessing["build_target"], "config.postprocessing.build_target"
        )
        cls._validate_path(postprocessing["output"], "config.postprocessing.output")
        cls._validate_target_generation(configured["target_generation"])

    @classmethod
    def _validate_target_generation(cls, generation):
        prefix = "config.target_generation"
        files = generation["instance"]["files"]
        if (
            not isinstance(files, list)
            or not files
            or not all(isinstance(value, str) and value.strip() for value in files)
        ):
            raise ValueError(
                f"{prefix}.instance.files deve ser uma lista não vazia de strings"
            )
        formulation = generation["formulation"]
        for key in (
            "aggregate_vehicles",
            "symmetric_routes",
            "strengthened_bounds",
            "coelho_inequalities",
            "symmetry_breaking_hc1",
            "first_need_setup_cuts",
        ):
            cls._validate_bool(formulation[key], f"{prefix}.formulation.{key}")
        # Optional and absent from the defaults, so the fingerprint of the targets
        # already generated does not change.
        visit_bounds = formulation.get("visit_delivery_bounds", True)
        cls._validate_bool(visit_bounds, f"{prefix}.formulation.visit_delivery_bounds")
        if formulation["symmetric_routes"] and not visit_bounds:
            raise ValueError(
                f"{prefix}.formulation.visit_delivery_bounds=false só vale com "
                f"{prefix}.formulation.symmetric_routes=false"
            )
        if formulation["symmetric_routes"] and not formulation["aggregate_vehicles"]:
            raise ValueError(
                f"{prefix}.formulation.symmetric_routes exige "
                f"{prefix}.formulation.aggregate_vehicles"
            )
        relaxation = generation["relaxation"]
        cls._validate_bool(
            relaxation["target_use_relaxation"],
            f"{prefix}.relaxation.target_use_relaxation",
        )
        if not relaxation["target_use_relaxation"]:
            raise ValueError(
                f"{prefix}.relaxation.target_use_relaxation deve ser true: o ideal e "
                "o nadir por face são calculados sobre o LP"
            )

        weights = generation["weights"]
        valid = (
            isinstance(weights, list)
            and len(weights) == 5
            and all(
                isinstance(row, list)
                and len(row) == 5
                and all(
                    not isinstance(v, bool) and isinstance(v, (int, float))
                    for v in row
                )
                and sorted(row) == [0, 0, 0, 0, 1]
                for row in weights
            )
        )
        if valid:
            valid = sorted(row.index(1) for row in weights) == [0, 1, 2, 3, 4]
        if not valid:
            raise ValueError(
                f"{prefix}.weights deve ter 5 linhas unitárias, uma para cada objetivo"
            )
        factor = generation["factor"]
        if (
            isinstance(factor, bool)
            or not isinstance(factor, (int, float))
            or not math.isfinite(factor)
            or not 0 <= factor <= 1
        ):
            raise ValueError(f"{prefix}.factor deve estar em [0, 1]")
        nadir = generation["nadir"]
        if nadir["method"] not in {"face", "runs_max"}:
            raise ValueError(f"{prefix}.nadir.method deve ser face ou runs_max")
        epsilon = nadir["epsilon"]
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or not 0 < epsilon < 1e-2
        ):
            raise ValueError(f"{prefix}.nadir.epsilon deve estar em (0, 0.01)")
        if generation["lp"]["algorithm"] not in {"dual", "primal"}:
            raise ValueError(f"{prefix}.lp.algorithm deve ser dual ou primal")
        limit = generation["lp"]["time_limit"]
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit <= 0
        ):
            raise ValueError(f"{prefix}.lp.time_limit deve ser um número positivo (segundos)")
        cls._validate_path(generation["output"], f"{prefix}.output")

    @staticmethod
    def _validate_alphas(value):
        """``None`` (use ``constants.ALPHA``) or distinct numbers in ``[0, 1]``."""
        if value is None:
            return
        if (
            not isinstance(value, list)
            or not value
            or any(
                isinstance(alpha, bool)
                or not isinstance(alpha, (int, float))
                or not 0 <= alpha <= 1
                for alpha in value
            )
            or len(set(value)) != len(value)
        ):
            raise ValueError(
                "config.solver.alphas deve ser null ou uma lista de valores distintos "
                "entre 0 e 1"
            )

    @staticmethod
    def _validate_bool(value, path):
        if not isinstance(value, bool):
            raise ValueError(f"{path} deve ser booleano")

    @staticmethod
    def _validate_path(value, path):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path} deve ser uma string não vazia")

    @staticmethod
    def _validate_workers(value):
        if isinstance(value, bool):
            raise ValueError(
                "config.workers.num deve ser auto, max, all, 0 ou inteiro positivo"
            )
        if value is None or value == 0 or value == "0":
            return
        if isinstance(value, str) and value.strip().lower() in {"auto", "max", "all"}:
            return
        if not isinstance(value, int) or value <= 0:
            raise ValueError(
                "config.workers.num deve ser auto, max, all, 0 ou inteiro positivo"
            )

    @classmethod
    def get(cls, key, default=None):
        cls.load()
        return cls._data.get(key, default)

    @classmethod
    def snapshot(cls):
        """Return an isolated copy of the effective, normalized configuration."""
        cls.load()
        return copy.deepcopy(cls._data)

    @classmethod
    def get_nested(cls, *keys, default=None):
        cls.load()
        data = cls._data
        for key in keys:
            if not isinstance(data, dict):
                return default
            data = data.get(key)
        return data if data is not None else default
