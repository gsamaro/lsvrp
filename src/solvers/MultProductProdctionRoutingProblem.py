#################################################################################################
# Multi Product Prodction Routing Problem
# Copyright 2024 Mateus Chacon

# Este programa é um software livre, você pode redistribuí-lo e/ou modificá-lo
# sob os termos da Licença Pública Geral GNU como publicada pela Fundação do Software Livre (FSF),
# na versão 3 da Licença, ou (a seu critério) qualquer versão posterior.

# Este programa é distribuído na esperança de que possa ser útil, mas SEM NENHUMA GARANTIA,
# e sem uma garantia implícita de ADEQUAÇÃO a qualquer MERCADO ou APLICAÇÃO EM PARTICULAR.

import time

import numpy as np

# Veja a Licença Pública Geral GNU para mais detalhes
#################################################################################################
from docplex.mp.model import Model
from docplex.mp.relax_linear import LinearRelaxer

from config import Config
from src.helpers import TimeBudget as time_budget
from src.helpers.SolverTelemetry import get_config
from src.log.Logger import Logger
from src.solvers._routing_common import (
    ZeroArcDict,
    aggregate_vehicle_axis,
    directed_routes,
    drop_disconnected_arcs,
    edge_walks,
    expand_aggregated_vehicles,
    ordered_arcs,
)
from src.solvers._solver_common import (
    ProblemData,
    adjusted_targets,
    build_results_from_variables,
    compute_delivery_upper_bounds,
    compute_inventory_upper_bounds,
    compute_production_upper_bounds,
    effective_goal_weights,
    evaluate_configured_objective,
    first_need_periods,
    net_requirements,
    goal_start_values,
    minimum_production_totals,
    optimize_f1_enabled,
    solution_components,
    trim_surplus,
)
from src.solvers.RoundedCapacitySeparation import (
    build_obligatory_demands,
    separate_cumulative_cuts,
)


class MultProductProdctionRoutingProblem:

    def __init__(
        self,
        map,
        dir,
        log: Logger,
        start,
        symmetry_breaking_hc1=None,
        coelho_inequalities=None,
        positive_only_deviations=None,
        routing_profile=None,
        fixed_plan=None,
        transport_objective=False,
        arc_order=None,
    ):
        self.data = map
        self.log: Logger = log
        self.log.debug(">> Iniciando MultProductProdctionRoutingProblem.")
        self.model = Model(name="Multi_Product_Prodction_Routing_Problem")
        self.log.debug(">> Iniciado model.")
        self.j = 5
        self.p = map["num_products"]  ##Products
        self.i = map["num_customers"] + 1  ##Customers
        self.k = map["num_customers"] + 1  ##Customers
        self.t = map["num_periods"]  ##Periods
        self.v = map["num_vehicles"]  ##Vehicles
        self.B = map["B"]  ##Production capacity;
        self.b_p = map["b_p"]  ##Time required to produce item 𝑝;
        self.c_p = map["c_p"]  ##Production cost of item 𝑝;
        self.s_p = map["s_p"]  ##Setup cost of item 𝑝;
        self.M = map["M"]  ##Big number
        self.U_p_i = map["U_pi"]  ##Maximum inventory upper bound of item 𝑝 at site i;
        self.I_p_i_0 = map["I_pi0"]  ##Initial Inventory of item 𝑝 at site 𝑖;
        self.h_p_i = map["h_pi"]  ##Inventory cost of item 𝑝 at site 𝑖;
        self.C = map["C"]  ##Vehicle capacity;
        self.f = map["f"]  ##Fixed transportation cost;
        self.a_i_k = map[
            "a_ik"
        ]  ##Transportation cost for traveling from node 𝑖 to node k;
        self.d_p_i_t = map["d_pit"]  ##Demand of item 𝑝 at customer 𝑖 in period 𝑡.
        self.weight = map["weight"]  ##Weight of the objective function.
        self.targets = map.get("targets")
        self.model.X_p_t = {}  ##Quantity of item 𝑝 produced in period 𝑡.
        self.model.Y_p_t = {}  ##1, if item 𝑝 is produced in period 𝑡; or 0, otherwise.
        self.model.I_p_i_t = {}  ##Inventory of item 𝑝 at site 𝑖 in the end of period 𝑡.
        self.model.Z_v_i_k_t = (
            {}
        )  ##1, if vehicle v travels along edge (i,k) in period t; or 0, atherwise.
        self.model.R_p_v_i_k_t = (
            {}
        )  ##Quantity of item 𝑝 transported by vehicle 𝑣 on edge (𝑖, 𝑘) in period 𝑡;
        self.model.Q_p_v_i_t = (
            {}
        )  ##Quantity of item 𝑝 delivered by vehicle 𝑣 to customer 𝑖 in period 𝑡.
        self.dir = dir
        self.time = 0
        self.solCount = 0
        self.relaxedModelObjVal = 0
        self.objBound = 0
        # Factor applied to the goal programming objective inside CPLEX only;
        # every objective value or bound read back is divided by it.
        self.objective_scale = 1.0
        self.nodeCount = 0
        self.nodesRemaining = 0
        # Arcs of cycles detached from the plant dropped from the extracted solution.
        self.disconnected_arcs_removed = 0
        self.start = start
        self.routing_profile = routing_profile
        self.fixed_plan = fixed_plan
        self.transport_objective = transport_objective
        # Binary routing restricted to the forward arcs of a common customer order.
        self.arc_order = arc_order
        self._relaxation_replaced = False
        self.symmetric_routes = self._resolve_symmetric_routes(map)
        self.aggregate_vehicles = self._resolve_aggregate_vehicles(map)
        if self.symmetric_routes and not self._relaxed_targets():
            self.aggregate_vehicles = True
        # Vehicle slots in the model: one fleet-wide slot when aggregated, in
        # which case the plant may be left up to ``self.v`` times per period.
        fleet_wide = self.aggregate_vehicles or self.symmetric_routes
        self.v_model = 1 if fleet_wide else self.v
        self.departure_limit = self.v if fleet_wide else 1
        self.optimize_f1 = self._resolve_optimize_f1()
        requested = map.get("first_need_setup_cuts")
        if requested is None:
            requested = Config.get_nested(
                "solver", "first_need_setup_cuts", default=True
            )
        self.first_need_setup_cuts = bool(requested)
        mode = map.get("facility_location")
        if mode is None:
            mode = Config.get_nested("solver", "facility_location", default="none")
        self.facility_location = str(mode)
        self.aggregated_flow = self._resolve_aggregated_flow(map)
        self.goal_weight = [
            float(w) for w in effective_goal_weights(self.weight, self.optimize_f1)
        ]
        all_arcs = tuple((i, k) for i in range(self.i) for k in range(self.k) if i != k)
        if routing_profile and routing_profile["mode"] == "ordered":
            base_arcs = ordered_arcs(routing_profile["order"])
        elif arc_order is not None:
            base_arcs = ordered_arcs(arc_order)
        else:
            base_arcs = all_arcs
        self.arcs_by_period = {}
        for t in range(self.t):
            active = set(range(self.i))
            if fixed_plan is not None:
                active = {
                    0,
                    *(
                        i
                        for i in range(1, self.i)
                        if fixed_plan["delivery_totals"][:, i, t].sum() > 0
                    ),
                }
            self.arcs_by_period[t] = tuple(
                (i, k) for i, k in base_arcs if i in active and k in active
            )
        self.outgoing, self.incoming = {}, {}
        for t, arcs in self.arcs_by_period.items():
            outgoing = {i: [] for i in range(self.i)}
            incoming = {i: [] for i in range(self.i)}
            for i, k in arcs:
                outgoing[i].append(k)
                incoming[k].append(i)
            self.outgoing[t] = {i: tuple(nodes) for i, nodes in outgoing.items()}
            self.incoming[t] = {i: tuple(nodes) for i, nodes in incoming.items()}
        self.symmetry_breaking_hc1 = symmetry_breaking_hc1
        self.coelho_inequalities = coelho_inequalities
        if positive_only_deviations is None:
            positive_only_deviations = Config.get_nested(
                "solver", "goal_programming", "positive_only_deviations", default=True
            )
        self.positive_only_deviations = bool(positive_only_deviations)
        self.strengthened_bounds = bool(map.get("strengthened_bounds", True))
        problem_data = ProblemData.from_map(map)
        if self.strengthened_bounds:
            self.production_upper_bounds = compute_production_upper_bounds(problem_data)
        else:
            self.production_upper_bounds = np.full(
                (self.p, self.t), float(self.M), dtype=float
            )
        self.delivery_upper_bounds = compute_delivery_upper_bounds(problem_data)
        if self.strengthened_bounds:
            self.inventory_upper_bounds = compute_inventory_upper_bounds(problem_data)
        else:
            self.inventory_upper_bounds = np.broadcast_to(
                np.asarray(self.U_p_i, dtype=float)[:, :, None],
                (self.p, self.i, self.t),
            ).copy()
        self.M_p = np.minimum(
            float(self.M),
            np.asarray(self.d_p_i_t, dtype=float).sum(axis=(1, 2)),
        )
        self.alpha = map["alpha"] if "alpha" in map else None
        self.telemetry_config = get_config(Config)
        self._telemetry_started_at = None
        self._telemetry_events = []
        self._last_bound_progress_seconds = None
        self._last_bound_progress_value = None
        self._first_feasible_seconds = None
        self._gap_target_seconds = None
        self.rounded_capacity_config = (
            Config.get_nested("solver", "rounded_capacity_inequalities", default={})
            or {}
        )
        self._rounded_capacity_z_indices = []
        self._rounded_capacity_cut_rows = {}
        self._rounded_capacity_obligatory_demands = None
        self._rounded_capacity_stats = {
            "callback_calls": 0,
            "separator_calls": 0,
            "candidate_evaluations": 0,
            "cuts_found": 0,
            "cuts_added": 0,
            "cuts_rejected": 0,
            "duplicate_cuts": 0,
            "callback_errors": 0,
            "separator_seconds": 0.0,
            "max_violation": 0.0,
        }
        self._rounded_capacity_callback_registered = False
        self.log.debug(">> Finalizado MultProductProdctionRoutingProblem.")

    def _resolve_aggregate_vehicles(self, map):
        """Decide whether the vehicle index is dropped from Z, R and Q.

        Valid because vehicles are identical and each customer is visited at
        most once per period. The explicit value in the data map takes
        precedence over ``solver.aggregate_vehicles``. The routing profiles keep
        per-vehicle assignment (their integrality argument is per vehicle), and
        target construction from the linear relaxation exports fractional arcs
        that cannot be split into routes. A fixed plan or an arc order with
        binary arcs can be aggregated.
        """
        requested = map.get("aggregate_vehicles")
        if requested is None:
            requested = Config.get_nested("solver", "aggregate_vehicles", default=False)
        if not requested:
            return False
        if self.routing_profile:
            self.log.debug(
                ">> aggregate_vehicles ignorado nas etapas da matheurística."
            )
            return False
        if self._relaxed_targets():
            self.log.debug(
                ">> aggregate_vehicles ignorado na construção relaxada de targets."
            )
            return False
        return True

    @staticmethod
    def _relaxed_targets():
        return bool(
            Config.get_nested("postprocessing", "build_target", default=False)
            and Config.get_nested(
                "relaxed_solution", "target_use_relaxation", default=True
            )
        )

    def _resolve_aggregated_flow(self, map):
        """Whether the directed restricted stage carries one total load per arc.

        With the arcs fixed forward along a common customer order the network has no
        cycle and the direction is known, so a single flow ``F`` (the load on board,
        all products together) replaces ``R`` per product: capacity only needs the
        sum, and a nonnegative flow on an acyclic network splits back into the
        products. ``R`` is rebuilt after solving, from the routes and deliveries.
        """
        requested = map.get("aggregated_flow")
        if requested is None:
            requested = Config.get_nested("solver", "aggregated_flow", default=False)
        return bool(
            requested
            and self.arc_order is not None
            and not self.symmetric_routes
            and self.fixed_plan is None
        )

    def _resolve_symmetric_routes(self, map):
        """Decide whether routes use undirected edges instead of directed arcs.

        The distances are symmetric, so a route and its reverse cost the same and
        one variable per edge replaces the two arcs. The load travels as a signed
        net flow per edge, bounded by half the vehicle capacity at each end of the
        route. Only the unrestricted model uses it: the matheuristic stages fix
        arcs, orders or plans and keep the directed formulation.
        """
        requested = map.get("symmetric_routes")
        if requested is None:
            requested = Config.get_nested("solver", "symmetric_routes", default=False)
        if not requested:
            return False
        if self.routing_profile or self.fixed_plan is not None or (
            self.arc_order is not None
        ):
            self.log.debug(
                ">> symmetric_routes ignorado nas etapas restritas da matheurística."
            )
            return False
        distances = np.asarray(map["a_ik"], dtype=float)
        if not np.array_equal(distances, distances.T):
            raise ValueError("symmetric_routes exige a matriz de distâncias simétrica")
        return True

    def _resolve_optimize_f1(self):
        """Whether f1 enters the goal criterion; off fixes the production total."""
        if not Config.get_nested("solver", "multiobjective", default=False):
            return True
        if Config.get_nested("postprocessing", "build_target", default=False):
            return True
        return bool(optimize_f1_enabled())

    def createDecisionVariables(self):
        self.model.X_p_t = self.model.continuous_var_dict(
            ((p, t) for p in range(self.p) for t in range(self.t)), lb=0, name="X"
        )
        self.model.Y_p_t = self.model.binary_var_dict(
            ((p, t) for p in range(self.p) for t in range(self.t)), name="Y"
        )
        self.model.I_p_i_t = self.model.continuous_var_dict(
            (
                (p, i, t)
                for p in range(self.p)
                for i in range(self.i)
                for t in range(self.t)
            ),
            lb=0,
            name="I",
        )
        self.model.Q_p_v_i_t = ZeroArcDict(
            self.model.continuous_var_dict(
                (
                    (p, v, i, t)
                    for p in range(self.p)
                    for v in range(self.v_model)
                    for i in range(1, self.i)
                    for t in range(self.t)
                ),
                lb=0,
                name="Q",
            )
        )
        if self.symmetric_routes:
            # Undirected edges, net flow and visits replace the arcs and the flows.
            self.model.R_p_v_i_k_t = ZeroArcDict()
            self.model.Z_v_i_k_t = ZeroArcDict()
            self._create_symmetric_variables()
        else:
            if self.aggregated_flow:
                self.model.R_p_v_i_k_t = ZeroArcDict()
                self.model.F_v_i_k_t = ZeroArcDict(
                    self.model.continuous_var_dict(
                        (
                            (v, i, k, t)
                            for v in range(self.v_model)
                            for t in range(self.t)
                            for i, k in self.arcs_by_period[t]
                        ),
                        lb=0,
                        name="F",
                    )
                )
            else:
                self.model.R_p_v_i_k_t = ZeroArcDict(
                    self.model.continuous_var_dict(
                        (
                            (p, v, i, k, t)
                            for p in range(self.p)
                            for v in range(self.v_model)
                            for t in range(self.t)
                            for i, k in self.arcs_by_period[t]
                        ),
                        lb=0,
                        name="R",
                    )
                )
            keys = [
                (v, i, k, t)
                for v in range(self.v_model)
                for t in range(self.t)
                for i, k in self.arcs_by_period[t]
            ]
            if self.routing_profile and self.routing_profile["mode"] == "ordered":
                z = self.model.continuous_var_dict(keys, lb=0, ub=1, name="Z")
            else:
                z = self.model.binary_var_dict(keys, name="Z")
            self.model.Z_v_i_k_t = ZeroArcDict(z)
        self.eta = (
            self.model.binary_var_dict(
                (
                    (v, i, t)
                    for v in range(self.v)
                    for i in range(self.i)
                    for t in range(self.t)
                ),
                name="eta",
            )
            if self.routing_profile
            else {}
        )
        self.positive = self.model.continuous_var_dict(
            ((j, t) for j in range(self.j) for t in range(self.t)), name="p"
        )
        self.negative = (
            None
            if self.positive_only_deviations
            else self.model.continuous_var_dict(
                ((j, t) for j in range(self.j) for t in range(self.t)), name="n"
            )
        )
        self.lambda_ = self.model.continuous_var(name="lambda")

    def _create_symmetric_variables(self):
        """Edge, net-flow and visit variables of the undirected route formulation.

        ``Xe[i,k,t]`` (``i < k``) counts how many times a route crosses the edge:
        plant edges reach 2 for a route with a single customer. ``Ue`` is the net
        load flow from the lower to the higher node, at most half the capacity per
        crossing, and ``Ye`` marks the visited customers.
        """
        self.edges = tuple(
            (i, k) for i in range(self.i) for k in range(i + 1, self.k)
        )
        depot = self.model.integer_var_dict(
            ((0, k, t) for k in range(1, self.k) for t in range(self.t)),
            lb=0,
            ub=2,
            name="Xe",
        )
        inner = self.model.binary_var_dict(
            ((i, k, t) for i, k in self.edges if i > 0 for t in range(self.t)),
            name="Xe",
        )
        self.model.Xe_i_k_t = {**depot, **inner}
        self.model.Ue_i_k_t = self.model.continuous_var_dict(
            ((i, k, t) for i, k in self.edges for t in range(self.t)),
            lb=-self.C,
            ub=self.C,
            name="Ue",
        )
        self.model.Ye_i_t = self.model.binary_var_dict(
            ((i, t) for i in range(1, self.i) for t in range(self.t)), name="Ye"
        )

    def _route_count(self, t):
        """Routes leaving the plant in period ``t`` (symmetric formulation)."""
        return (
            self.model.sum(self.model.Xe_i_k_t[0, k, t] for k in range(1, self.k)) / 2
        )

    def createSymmetricRouting(self):
        """Degree, load-flow and capacity constraints over the undirected edges.

        Customer ``k`` has two incident crossings when visited. The net flow from
        the lower to the higher node delivers ``sum_p Q`` to every customer and is
        bounded by ``C/2`` per crossing, which allows the two ends of a route to
        carry at most ``C`` together: the load of a route never exceeds ``C``.
        """
        half = self.C / 2
        for t in range(self.t):
            self.model.add_constraint(
                self.model.sum(self.model.Xe_i_k_t[0, k, t] for k in range(1, self.k))
                <= 2 * self.departure_limit,
                ctname=f"SYM_DEPARTURES_t_{t}",
            )
            for k in range(1, self.k):
                incident = self.model.sum(
                    self.model.Xe_i_k_t[min(i, k), max(i, k), t]
                    for i in range(self.i)
                    if i != k
                )
                self.model.add_constraint(
                    incident == 2 * self.model.Ye_i_t[k, t],
                    ctname=f"SYM_DEGREE_k_{k}_t_{t}",
                )
                net_inflow = self.model.sum(
                    self.model.Ue_i_k_t[j, k, t] for j in range(k)
                ) - self.model.sum(
                    self.model.Ue_i_k_t[k, j, t] for j in range(k + 1, self.i)
                )
                self.model.add_constraint(
                    net_inflow
                    == self.model.sum(
                        self.model.Q_p_v_i_t[p, 0, k, t] for p in range(self.p)
                    ),
                    ctname=f"SYM_FLOW_k_{k}_t_{t}",
                )
            for i, k in self.edges:
                self.model.add_constraint(
                    self.model.Ue_i_k_t[i, k, t] <= half * self.model.Xe_i_k_t[i, k, t],
                    ctname=f"SYM_CAP_UP_i_{i}_k_{k}_t_{t}",
                )
                self.model.add_constraint(
                    self.model.Ue_i_k_t[i, k, t] >= -half * self.model.Xe_i_k_t[i, k, t],
                    ctname=f"SYM_CAP_DOWN_i_{i}_k_{k}_t_{t}",
                )

    def createFirstNeedSetups(self):
        """At least one setup of each product up to the period it is first needed.

        Customers consume their initial stock first and the plant covers part of the
        rest with its own, so a positive requirement ``R[p, l]`` forces production,
        hence a setup, at or before ``l`` (``first_need_periods``). The linear
        relaxation otherwise pays ``x / ub`` of a setup there, a small fraction;
        the inequality makes it pay a whole one. It is valid for every integer
        solution and skipped when the setups are already fixed by a plan.
        """
        if not self.first_need_setup_cuts or self.fixed_plan is not None:
            return False
        first = first_need_periods(ProblemData.from_map(self.data))
        for p in range(self.p):
            if first[p] < 0:
                continue
            self.model.add_constraint(
                self.model.sum(self.model.Y_p_t[p, t] for t in range(first[p] + 1)) >= 1,
                ctname=f"FIRST_NEED_SETUP_p_{p}_l_{first[p]}",
            )
        return True

    def createFacilityLocation(self):
        """Facility-location reformulation of the lot sizing (``solver.facility_location``).

        ``W[p,t,s]`` is the part of the production of period ``t`` used for the net
        requirement of period ``s >= t`` (``echelon``, summed over customers), or
        ``W[p,i,t,s]`` the part used for the requirement of customer ``i``
        (``customer``). Each requirement is covered by production of earlier
        periods, ``W <= requirement * Y`` ties the use of a period to its setup and
        the use of a period cannot exceed its production. Every integer solution
        has such an allocation (first-in first-out over the plant stock and over each
        customer's stock), so the constraints are valid and only cut fractional
        setups. Skipped when the setups are already fixed by a plan and in the
        restricted stages of the matheuristic (arc order or routing profile).
        """
        mode = self.facility_location
        restricted = self.arc_order is not None or bool(self.routing_profile)
        if mode == "none" or self.fixed_plan is not None or restricted:
            # Only the full MIP: its effect on the restricted stages of the
            # matheuristic has not been measured, and they have their own option.
            return "none"
        echelon, customer = net_requirements(ProblemData.from_map(self.data))
        model = self.model
        for p in range(self.p):
            if mode == "echelon":
                use = {t: [] for t in range(self.t)}
                for s in range(self.t):
                    need = float(echelon[p, s])
                    if need <= 0:
                        continue
                    parts = []
                    for t in range(s + 1):
                        w = model.continuous_var(lb=0, name=f"FL_W_p_{p}_t_{t}_s_{s}")
                        model.add_constraint(w <= need * model.Y_p_t[p, t], ctname=f"FL_Y_p_{p}_t_{t}_s_{s}")
                        parts.append(w)
                        use[t].append(w)
                    model.add_constraint(model.sum(parts) == need, ctname=f"FL_COVER_p_{p}_s_{s}")
                for t in range(self.t):
                    if use[t]:
                        model.add_constraint(model.sum(use[t]) <= model.X_p_t[p, t], ctname=f"FL_X_p_{p}_t_{t}")
            else:
                use = {t: [] for t in range(self.t)}
                plant_stock = float(self.I_p_i_0[p][0])
                from_stock = []
                for i in range(1, self.i):
                    for s in range(self.t):
                        need = float(customer[p, i - 1, s])
                        if need <= 0:
                            continue
                        parts = []
                        for t in range(s + 1):
                            w = model.continuous_var(lb=0, name=f"FL_W_p_{p}_i_{i}_t_{t}_s_{s}")
                            model.add_constraint(w <= need * model.Y_p_t[p, t], ctname=f"FL_Y_p_{p}_i_{i}_t_{t}_s_{s}")
                            parts.append(w)
                            use[t].append(w)
                        if plant_stock > 0:
                            w0 = model.continuous_var(lb=0, name=f"FL_W0_p_{p}_i_{i}_s_{s}")
                            parts.append(w0)
                            from_stock.append(w0)
                        model.add_constraint(model.sum(parts) == need, ctname=f"FL_COVER_p_{p}_i_{i}_s_{s}")
                for t in range(self.t):
                    if use[t]:
                        model.add_constraint(model.sum(use[t]) <= model.X_p_t[p, t], ctname=f"FL_X_p_{p}_t_{t}")
                if from_stock:
                    model.add_constraint(model.sum(from_stock) <= plant_stock, ctname=f"FL_STOCK_p_{p}")
        return mode

    def createMinimumProduction(self):
        """Fix each product's total production at the least that serves the demand.

        With f1 out of the criterion, producing more costs nothing while f3 stays
        below its target. Without backlog a plan without waste is always reachable
        from any feasible plan, so this loses no solution.
        """
        if self.optimize_f1 or self.fixed_plan is not None:
            return False
        totals = minimum_production_totals(ProblemData.from_map(self.data))
        for p in range(self.p):
            self.model.add_constraint(
                self.model.sum(self.model.X_p_t[p, t] for t in range(self.t))
                == float(totals[p]),
                ctname=f"MIN_PRODUCTION_p_{p}",
            )
        return True

    def _without_surplus(self, values):
        """Start values without the stock left at the end of the horizon.

        Needed when the production total is fixed (f1 off): a start with waste
        would be infeasible. The loads of the arcs follow the lowered deliveries.
        """
        if self.optimize_f1 or self.fixed_plan is not None:
            return values
        if not all(name in values for name in ("X", "I", "Q")):
            return values
        trimmed = trim_surplus(ProblemData.from_map(self.data), values)
        if trimmed is values:
            return values
        self.log.debug(">> Excedente de produção removido da solução inicial.")
        if "R" in trimmed and "Z" in trimmed and not self.symmetric_routes:
            trimmed["R"] = self._route_flows(trimmed["Z"], trimmed["Q"])
        return trimmed

    def _route_flows(self, z, q):
        """Arc loads ``{(p, v, i, k, t): load}`` of the routes in ``z`` for deliveries ``q``."""
        q = np.asarray(q, dtype=float)
        flows = {}
        for v in range(q.shape[1]):
            for t in range(self.t):
                for route in directed_routes(self._period_arcs(z, v, t)):
                    load = q[:, v, route, t].sum(axis=1)
                    path = [0, *route, 0]
                    for a, b in zip(path, path[1:]):
                        for p in range(self.p):
                            if load[p] > 1e-9:
                                flows[(p, v, a, b, t)] = float(load[p])
                        if b:
                            load = load - q[:, v, b, t]
        return flows

    @staticmethod
    def _period_arcs(z, v, t):
        if isinstance(z, dict):
            return {
                (i, k): value
                for (vehicle, i, k, period), value in z.items()
                if vehicle == v and period == t
            }
        array = np.asarray(z, dtype=float)[v, :, :, t]
        return {(int(i), int(k)): float(array[i, k]) for i, k in np.argwhere(array > 0.5)}

    def _set_symmetric_start(self, warm_start, values):
        """Turn the directed routes of a start into edges, net flows and visits."""
        if "Z" not in values or "Q" not in values:
            return
        z = aggregate_vehicle_axis("Z", values["Z"])
        q = np.asarray(values["Q"], dtype=float).sum(axis=1)
        edge, flow, visit = {}, {}, {}
        for t in range(self.t):
            if isinstance(z, dict):
                arcs = {(i, k): value for (i, k, period), value in z.items() if period == t}
            else:
                arcs = {
                    (int(i), int(k)): float(z[i, k, t])
                    for i, k in np.argwhere(z[:, :, t] > 0.5)
                }
            for route in directed_routes(arcs):
                load = q[:, route, t].sum()
                path = [0, *route, 0]
                for a, b in zip(path, path[1:]):
                    key = (min(a, b), max(a, b), t)
                    sign = 1.0 if a < b else -1.0
                    edge[key] = edge.get(key, 0.0) + 1.0
                    flow[key] = flow.get(key, 0.0) + sign * (load - self.C / 2)
                    if b:
                        load -= q[:, b, t].sum()
                for customer in route:
                    visit[(customer, t)] = 1.0
        for key, variable in self.model.Xe_i_k_t.items():
            warm_start.add_var_value(variable, edge.get(key, 0.0))
        for key, variable in self.model.Ue_i_k_t.items():
            warm_start.add_var_value(variable, flow.get(key, 0.0))
        for key, variable in self.model.Ye_i_t.items():
            warm_start.add_var_value(variable, visit.get(key, 0.0))

    def startVariables(self):
        values = self._without_surplus(self.start["variables"])
        warm_start = self.model.new_solution()
        if self.symmetric_routes:
            self._set_symmetric_start(warm_start, values)
        if self.aggregated_flow and "R" in values:
            # The start carries the load of each product; the model keeps their sum.
            loads = aggregate_vehicle_axis("R", values["R"])
            if isinstance(loads, dict):
                total = {}
                for (p, i, k, t), value in loads.items():
                    total[(i, k, t)] = total.get((i, k, t), 0.0) + float(value)
            else:
                summed = np.asarray(loads, dtype=float).sum(axis=0)
                total = {tuple(key): float(summed[tuple(key)]) for key in np.argwhere(summed != 0)}
            for (v, i, k, t), variable in self.model.F_v_i_k_t.items():
                warm_start.add_var_value(variable, total.get((i, k, t), 0.0))
        for name, mapping in (
            ("X", self.model.X_p_t),
            ("Y", self.model.Y_p_t),
            ("I", self.model.I_p_i_t),
            ("Q", self.model.Q_p_v_i_t),
            ("R", self.model.R_p_v_i_k_t),
            ("Z", self.model.Z_v_i_k_t),
            ("eta", self.eta),
        ):
            if name not in values:
                continue
            if self.symmetric_routes and name in ("R", "Z"):
                continue
            source = (
                values[name]
                if isinstance(values[name], dict)
                else np.asarray(values[name])
            )
            # A vehicle-indexed start is summed into the fleet-wide slot: each
            # arc and customer belongs to a single vehicle, so the sum is exact.
            vehicle_axis = None
            if self.aggregate_vehicles and name in ("Q", "R", "Z"):
                vehicle_axis = 0 if name == "Z" else 1
                source = aggregate_vehicle_axis(name, source)
            for key, variable in mapping.items():
                if vehicle_axis is not None:
                    key = (*key[:vehicle_axis], *key[vehicle_axis + 1 :])
                warm_start.add_var_value(
                    variable,
                    float(
                        source.get(key, 0) if isinstance(source, dict) else source[key]
                    ),
                )
        if Config.get_nested("solver", "multiobjective", default=False):
            positive, negative, limit = goal_start_values(
                ProblemData.from_map(self.data), values
            )
            for key, variable in self.positive.items():
                warm_start.add_var_value(variable, float(positive[key]))
            for key, variable in (self.negative or {}).items():
                warm_start.add_var_value(variable, float(negative[key]))
            warm_start.add_var_value(self.lambda_, limit)
        from docplex.mp.constants import WriteLevel

        self.model.add_mip_start(warm_start, write_level=WriteLevel.AllVars)

    def _adjust_targets(self):
        adjusted_targets(self.targets, self.t)
        self.new_targets = {}
        for t in range(self.t):
            self.new_targets[t] = self.targets[t].copy()

        for k in [
            "f1_target",
            "f2_target",
            "f3_target",
            "f4_target",
            "f5_target",
        ]:
            values_k = [self.targets[t][k] for t in range(self.t)]
            if values_k:  # Only calculate mean if there are non-zero values
                mean_val = np.mean(values_k)
                for t in range(self.t):
                    if self.targets[t][k] == 0:
                        self.log.debug(
                            f">> Adjusting target {t}_{k} from {self.targets[t][k]} to {mean_val}"
                        )
                        self.new_targets[t][k] = mean_val

    def _apply_polishing(self):
        """Start CPLEX solution polishing after ``solver.polishing.after_seconds``.

        Only the unrestricted MIP is polished (the matheuristic stages fix routes or
        arcs). With a task time budget the instant counts from the task start and
        is converted to the CPLEX clock; otherwise it counts from the MIP start.
        """
        after = Config.get_nested("solver", "polishing", "after_seconds")
        if (
            after is None
            or self.routing_profile
            or self.arc_order is not None
            or self.fixed_plan is not None
            or Config.get_nested("postprocessing", "build_target", default=False)
        ):
            return
        spent = time_budget.elapsed()
        start_after = max(1.0, float(after) - (spent or 0.0))
        self.model.context.cplex_parameters.mip.polishafter.time = start_after
        self.applied_features["polishing_after_seconds"] = start_after

    def _unscale(self, value):
        """Convert a CPLEX objective value or bound back to the reported unit."""
        if value is None or self.objective_scale == 1.0:
            return value
        return value / self.objective_scale

    def crateObjectiveFunction(self):
        objExpr_1 = [
            self.model.sum(self.c_p[p] * self.model.X_p_t[p, t] for p in range(self.p))
            for t in range(self.t)
        ]
        self.f1 = objExpr_1

        objExpr_2 = [
            self.model.sum(self.s_p[p] * self.model.Y_p_t[p, t] for p in range(self.p))
            for t in range(self.t)
        ]
        self.f2 = objExpr_2

        objExpr_3 = [
            self.model.sum(
                self.h_p_i[p][i] * self.model.I_p_i_t[p, i, t]
                for p in range(self.p)
                for i in range(self.i)
            )
            for t in range(self.t)
        ]
        self.f3 = objExpr_3

        if self.symmetric_routes:
            objExpr_4 = [self.f * self._route_count(t) for t in range(self.t)]
            objExpr_5 = [
                self.model.sum(
                    self.a_i_k[i][k] * self.model.Xe_i_k_t[i, k, t]
                    for i, k in self.edges
                )
                for t in range(self.t)
            ]
        else:
            objExpr_4 = [
                self.model.sum(
                    self.f * self.model.Z_v_i_k_t[v, 0, k, t]
                    for v in range(self.v_model)
                    for k in self.outgoing[t][0]
                )
                for t in range(self.t)
            ]
            objExpr_5 = [
                self.model.sum(
                    self.a_i_k[i][k] * self.model.Z_v_i_k_t[v, i, k, t]
                    for v in range(self.v_model)
                    for i, k in self.arcs_by_period[t]
                )
                for t in range(self.t)
            ]
        self.f4 = objExpr_4
        self.f5 = objExpr_5

        objExpr = (
            self.weight[0] * sum(self.f1)
            + self.weight[1] * sum(self.f2)
            + self.weight[2] * sum(self.f3)
            + self.weight[3] * sum(self.f4)
            + self.weight[4] * sum(self.f5)
        )
        if self.transport_objective:
            if Config.get_nested("solver", "multiobjective", default=False):
                self._adjust_targets()
            self.model.minimize(self.model.sum(self.f4) + self.model.sum(self.f5))
        elif Config.get_nested("postprocessing", "build_target"):
            self.log.debug(">> FO build_target.")
            self.model.minimize(objExpr)
        else:
            if Config.get_nested("solver", "multiobjective"):
                self._adjust_targets()
                self.log.debug(">> FO multiobjective.")
                # The marginal cost of a decision variable here is about
                # (1 - alpha) * w * c / target, below the CPLEX optimality
                # tolerance, so the simplex stops before the LP optimum.
                self.objective_scale = float(
                    Config.get_nested("solver", "objective_scale", default=1.0)
                )
                self.model.minimize(
                    self.objective_scale
                    * (
                        self.alpha * self.lambda_
                        + self.model.sum(
                            +(1 - self.alpha)
                            * (self.goal_weight[0] * self.positive[0, t])
                            / self.new_targets[t]["f1_target"]
                            + (1 - self.alpha)
                            * (self.goal_weight[1] * self.positive[1, t])
                            / self.new_targets[t]["f2_target"]
                            + (1 - self.alpha)
                            * (self.goal_weight[2] * self.positive[2, t])
                            / self.new_targets[t]["f3_target"]
                            + (1 - self.alpha)
                            * (self.goal_weight[3] * self.positive[3, t])
                            / self.new_targets[t]["f4_target"]
                            + (1 - self.alpha)
                            * (self.goal_weight[4] * self.positive[4, t])
                            / self.new_targets[t]["f5_target"]
                            for t in range(self.t)
                        )
                    )
                )
            else:
                self.log.debug(">> FO singleobjective.")
                self.model.minimize(
                    self.model.sum(self.f1)
                    + self.model.sum(self.f2)
                    + self.model.sum(self.f3)
                    + self.model.sum(self.f4)
                    + self.model.sum(self.f5)
                )

    def createEstablishInvetoryBalanceAtPlant(self):
        for p in range(self.p):
            for t in range(self.t):
                r1 = self.model.sum(
                    self.model.Q_p_v_i_t[p, v, i, t]
                    for v in range(self.v_model)
                    for i in range(1, self.i)
                )
                if t == 0:
                    self.model.add_constraint(
                        self.model.X_p_t[p, t] + self.I_p_i_0[p][0] - r1
                        == self.model.I_p_i_t[p, 0, t],
                        ctname=f"EQ_2_p_{p}_t_{t}",
                    )
                else:
                    self.model.add_constraint(
                        self.model.X_p_t[p, t] + self.model.I_p_i_t[p, 0, t - 1] - r1
                        == self.model.I_p_i_t[p, 0, t],
                        ctname=f"EQ_2_p_{p}_t_{t}",
                    )

    def creteInventoryBalancingInventoryCustomers(self):
        for p in range(self.p):
            for i in range(1, self.i):
                for t in range(self.t):
                    r2 = self.model.sum(
                        self.model.Q_p_v_i_t[p, v, i, t] for v in range(self.v_model)
                    )
                    if t == 0:
                        self.model.add_constraint(
                            r2 + self.I_p_i_0[p][i] - self.d_p_i_t[p][i - 1][t]
                            == self.model.I_p_i_t[p, i, t],
                            ctname=f"EQ_3_p_{p}_i_{i}_t_{t}",
                        )
                    else:
                        self.model.add_constraint(
                            r2
                            + self.model.I_p_i_t[p, i, t - 1]
                            - self.d_p_i_t[p][i - 1][t]
                            == self.model.I_p_i_t[p, i, t],
                            ctname=f"EQ_3_p_{p}_i_{i}_t_{t}",
                        )

    def createPlantsMaximum(self):
        for t in range(self.t):
            r3 = self.model.sum(
                self.b_p[p] * self.model.X_p_t[p, t] for p in range(self.p)
            )
            self.model.add_constraint(r3 <= self.B, ctname=f"EQ_4_t_{t+1}")

    def createRelationshipBetweenProduction(self):
        for p in range(self.p):
            for t in range(self.t):
                upper_bound = float(self.production_upper_bounds[p, t])
                self.model.add_constraint(
                    self.model.X_p_t[p, t] <= upper_bound * self.model.Y_p_t[p, t],
                    ctname=f"EQ_5_p_{p}_t_{t}",
                )

    def createDelimitMaximumCapacityItemsAtPlant(self):
        for p in range(self.p):
            for i in range(self.i):
                for t in range(self.t):
                    self.model.add_constraint(
                        self.model.I_p_i_t[p, i, t]
                        <= float(self.inventory_upper_bounds[p, i, t]),
                        ctname=f"EQ_6_p_{p}_i_{i}_t_{t}",
                    )

    def createVehiclePreventTransshipmentIntermediateNodes(self):
        if self.aggregated_flow:
            for v in range(self.v_model):
                for t in range(self.t):
                    for k in range(1, self.i):
                        incoming = self.model.sum(
                            self.model.F_v_i_k_t[v, i, k, t] for i in self.incoming[t][k]
                        )
                        outgoing = self.model.sum(
                            self.model.F_v_i_k_t[v, k, j, t] for j in self.outgoing[t][k]
                        )
                        delivered = self.model.sum(
                            self.model.Q_p_v_i_t[p, v, k, t] for p in range(self.p)
                        )
                        self.model.add_constraint(
                            incoming - outgoing == delivered,
                            ctname=f"EQ_7_F_v_{v}_k_{k}_t_{t}",
                        )
            return
        for p in range(self.p):
            for v in range(self.v_model):
                for t in range(self.t):
                    for k in range(1, self.i):
                        incoming = self.model.sum(
                            self.model.R_p_v_i_k_t[p, v, i, k, t]
                            for i in self.incoming[t][k]
                        )
                        outgoing = self.model.sum(
                            self.model.R_p_v_i_k_t[p, v, k, j, t]
                            for j in self.outgoing[t][k]
                        )
                        self.model.add_constraint(
                            incoming - outgoing == self.model.Q_p_v_i_t[p, v, k, t],
                            ctname=f"EQ_7_p_{p}_v_{v}_k_{k}_t_{t}",
                        )

    def createEliminationSubroutes(self):
        if self.aggregated_flow:
            for t in range(self.t):
                out_of_plant = self.model.sum(
                    self.model.F_v_i_k_t[v, 0, k, t]
                    for v in range(self.v_model)
                    for k in range(1, self.k)
                )
                into_plant = self.model.sum(
                    self.model.F_v_i_k_t[v, i, 0, t]
                    for v in range(self.v_model)
                    for i in range(1, self.i)
                )
                delivered = self.model.sum(
                    self.model.Q_p_v_i_t[p, v, l, t]
                    for p in range(self.p)
                    for v in range(self.v_model)
                    for l in range(1, self.i)
                )
                self.model.add_constraint(
                    out_of_plant - into_plant == delivered, ctname=f"EQ_8_F_t_{t}"
                )
            return
        for p in range(self.p):
            for t in range(self.t):
                r8_a = self.model.sum(
                    self.model.R_p_v_i_k_t[p, v, 0, k, t]
                    for v in range(self.v_model)
                    for k in range(1, self.k)
                )
                r8_b = self.model.sum(
                    self.model.R_p_v_i_k_t[p, v, i, 0, t]
                    for v in range(self.v_model)
                    for i in range(1, self.i)
                )
                r8_c = self.model.sum(
                    self.model.Q_p_v_i_t[p, v, l, t]
                    for v in range(self.v_model)
                    for l in range(1, self.i)
                )
                self.model.add_constraint(
                    r8_a - r8_b == r8_c, ctname=f"EQ_8_p_{p}_t_{t}"
                )

    def createVehicleLoadCapacityDelimited(self):
        if self.aggregated_flow:
            for v in range(self.v_model):
                for t in range(self.t):
                    for i, k in self.arcs_by_period[t]:
                        self.model.add_constraint(
                            self.model.F_v_i_k_t[v, i, k, t]
                            <= self.C * self.model.Z_v_i_k_t[v, i, k, t],
                            ctname=f"EQ_9_F_v_{v}_i_{i}_k_{k}_t_{t}",
                        )
            return
        for v in range(self.v_model):
            for t in range(self.t):
                for i, k in self.arcs_by_period[t]:
                    self.model.add_constraint(
                        self.model.sum(
                            self.model.R_p_v_i_k_t[p, v, i, k, t] for p in range(self.p)
                        )
                        <= self.C * self.model.Z_v_i_k_t[v, i, k, t],
                        ctname=f"EQ_9_v_{v}_i_{i}_k_{k}_t_{t}",
                    )

    def createImposeMostOneRouteEachVehicle(self):
        # Each vehicle leaves the plant at most once; the aggregated model has
        # one fleet-wide slot, so the plant may be left at most V times.
        for v in range(self.v_model):
            for t in range(self.t):
                r10 = self._visit_expression(v, 0, t)
                self.model.add_constraint(
                    r10 <= self.departure_limit, ctname=f"EQ_10_v_{v}_t_{t}"
                )

    def createEnsureRoutesOnlyPlant(self):
        for v in range(self.v_model):
            for k in range(self.k):
                for t in range(self.t):
                    r11_a = self.model.sum(
                        self.model.Z_v_i_k_t[v, i, k, t]
                        for i in range(self.i)
                        if k != i
                    )
                    r11_b = self.model.sum(
                        self.model.Z_v_i_k_t[v, k, l, t]
                        for l in range(self.i)
                        if k != l
                    )
                    self.model.add_constraint(
                        r11_a - r11_b == 0, ctname=f"EQ_11_v_{v}_k_{k}_t_{t}"
                    )

    def createVehicleMostVisitCustomerEachPeriod(self):
        for k in range(1, self.k):
            for t in range(self.t):
                r12 = self.model.sum(
                    self.model.Z_v_i_k_t[v, i, k, t]
                    for v in range(self.v_model)
                    for i in range(self.i)
                    if k != i
                )
                self.model.add_constraint(r12 <= 1, ctname=f"EQ_12_k_{k}_t_{t}")

    def createVehicleVisitDeliveryBounds(self):
        """Delivery bounds per visit (``solver.visit_delivery_bounds``, default on).

        ``sum_p q <= C * visit`` and ``q <= bound * visit``. The flow conservation of the
        indexed model already forbids deliveries without a visit, so turning them off
        keeps the optimum and gives the initial formulation.
        """
        if not Config.get_nested("solver", "visit_delivery_bounds", default=True):
            return False
        for v in range(self.v_model):
            for i in range(1, self.i):
                for t in range(self.t):
                    visit = self._visit_expression(v, i, t)
                    self.model.add_constraint(
                        self.model.sum(
                            self.model.Q_p_v_i_t[p, v, i, t] for p in range(self.p)
                        )
                        <= self.C * visit,
                        ctname=f"VISIT_CAP_Z_v_{v}_i_{i}_t_{t}",
                    )
                    for p in range(self.p):
                        q_upper = float(self.delivery_upper_bounds[p, i, t])
                        self.model.add_constraint(
                            self.model.Q_p_v_i_t[p, v, i, t] <= q_upper * visit,
                            ctname=f"VISIT_Q_Z_p_{p}_v_{v}_i_{i}_t_{t}",
                        )
        return True

    def createCoelhoValidInequalities(self):
        """Add logical inequalities (15)-(17) from Coelho and Laporte.

        The article uses undirected edge variables x and visit variables y.
        This model stores directed arcs in Z, so the same logic is written
        using projected visit and vehicle-use expressions over Z.
        """
        coelho_inequalities = self.coelho_inequalities
        if coelho_inequalities is None:
            coelho_inequalities = Config.get_nested(
                "solver", "coelho_inequalities", default=False
            )
        if self.symmetric_routes:
            # Part of the undirected formulation: they tie each edge to the visits of
            # its ends and, without them, the linear bound of the edges is weak.
            for t in range(self.t):
                routes = self._route_count(t)
                for i in range(1, self.i):
                    visit = self.model.Ye_i_t[i, t]
                    self.model.add_constraint(
                        self.model.Xe_i_k_t[0, i, t] <= 2 * visit,
                        ctname=f"COELHO_15_i_{i}_t_{t}",
                    )
                    self.model.add_constraint(
                        visit <= routes, ctname=f"COELHO_17_i_{i}_t_{t}"
                    )
                for i, k in self.edges:
                    if i == 0:
                        continue
                    for node in (i, k):
                        self.model.add_constraint(
                            self.model.Xe_i_k_t[i, k, t] <= self.model.Ye_i_t[node, t],
                            ctname=f"COELHO_16_i_{i}_k_{k}_node_{node}_t_{t}",
                        )
            return True

        if not coelho_inequalities:
            return False

        for v in range(self.v_model):
            for t in range(self.t):
                vehicle_active = self._visit_expression(v, 0, t)

                # Eq. (15): x_0i <= 2 y_i.
                for i in range(1, self.i):
                    customer_visit = self._visit_expression(v, i, t)
                    self.model.add_constraint(
                        self.model.Z_v_i_k_t[v, 0, i, t] <= 2 * customer_visit,
                        ctname=f"COELHO_15_v_{v}_i_{i}_t_{t}",
                    )

                # Eq. (16): x_ij <= y_i.
                for i in range(self.i):
                    origin_visit = (
                        vehicle_active if i == 0 else self._visit_expression(v, i, t)
                    )
                    for k in self.outgoing[t][i]:
                        self.model.add_constraint(
                            self.model.Z_v_i_k_t[v, i, k, t] <= origin_visit,
                            ctname=f"COELHO_16_v_{v}_i_{i}_k_{k}_t_{t}",
                        )

                # Eq. (17): y_i <= y_0.
                for i in range(1, self.i):
                    customer_visit = self._visit_expression(v, i, t)
                    self.model.add_constraint(
                        customer_visit <= vehicle_active,
                        ctname=f"COELHO_17_v_{v}_i_{i}_t_{t}",
                    )
        return True

    def createVehicleSymmetryBreaking(self):
        """Remove equivalent vehicle-label permutations from the MIP model.

        The vehicle indices are interchangeable in the current formulation. VC
        canonicalizes vehicle activation, and HC1 additionally requires a
        higher-index vehicle to serve a customer only when the preceding vehicle
        serves at least one lower-index customer in the same period.
        """
        symmetry_breaking_hc1 = self.symmetry_breaking_hc1
        if symmetry_breaking_hc1 is None:
            symmetry_breaking_hc1 = Config.get_nested(
                "solver", "symmetry_breaking", "hc1", default=False
            )
        if not symmetry_breaking_hc1:
            return False
        if self.aggregate_vehicles:
            # No vehicle labels exist in the aggregated model, hence no symmetry.
            self.log.debug(">> HC1/VC dispensados: veículos agregados.")
            return False

        for v in range(1, self.v):
            for t in range(self.t):
                current_vehicle_active = self._visit_expression(v, 0, t)
                previous_vehicle_active = self._visit_expression(v - 1, 0, t)
                self.model.add_constraint(
                    current_vehicle_active <= previous_vehicle_active,
                    ctname=f"SB_VC_v_{v}_t_{t}",
                )

            for i in range(1, self.i):
                for t in range(self.t):
                    current_vehicle_visit = self._visit_expression(v, i, t)
                    previous_vehicle_lower_customer_visit = self.model.sum(
                        self._visit_expression(v - 1, j, t) for j in range(1, i)
                    )
                    self.model.add_constraint(
                        current_vehicle_visit <= previous_vehicle_lower_customer_visit,
                        ctname=f"SB_HC1_v_{v}_i_{i}_t_{t}",
                    )
        return True

    def createGoalProgrammingRestrictions(self):
        for t in range(self.t):
            objectives = self.f1, self.f2, self.f3, self.f4, self.f5
            target_keys = (
                "f1_target",
                "f2_target",
                "f3_target",
                "f4_target",
                "f5_target",
            )
            if self.positive_only_deviations:
                self.model.add_constraints(
                    self.positive[j, t]
                    >= objectives[j][t] - self.targets[t][target_keys[j]]
                    for j in range(self.j)
                )
            else:
                self.model.add_constraints(
                    objectives[j][t] + self.negative[j, t] - self.positive[j, t]
                    == self.targets[t][target_keys[j]]
                    for j in range(self.j)
                )

    def createEpsilonRestricted(self):
        for t in range(self.t):
            self.model.add_constraints(
                [
                    self.goal_weight[0] * self.positive[0, t]
                    <= self.lambda_ * self.new_targets[t]["f1_target"],
                    self.goal_weight[1] * self.positive[1, t]
                    <= self.lambda_ * self.new_targets[t]["f2_target"],
                    self.goal_weight[2] * self.positive[2, t]
                    <= self.lambda_ * self.new_targets[t]["f3_target"],
                    self.goal_weight[3] * self.positive[3, t]
                    <= self.lambda_ * self.new_targets[t]["f4_target"],
                    self.goal_weight[4] * self.positive[4, t]
                    <= self.lambda_ * self.new_targets[t]["f5_target"],
                ]
            )

    def outModel(self):
        self.model.export_as_lp(f"{self.dir}modelo.lp")

    def getResults(self):
        config = {
            "solver": {
                "multiobjective": Config.get_nested(
                    "solver", "multiobjective", default=False
                )
            }
        }
        values = self.get_variables() if self.solCount else None
        if values is None:
            return build_results_from_variables(
                ProblemData.from_map(self.data), {}, 0, self.time, solution_count=0
            )
        problem = ProblemData.from_map(self.data)
        objective = self._unscale(float(self.model.objective_value))
        if self.disconnected_arcs_removed:
            # The model objective still charges the dropped cycles: report the
            # configured objective of the solution that is actually returned.
            objective = evaluate_configured_objective(
                problem, values, Config.snapshot()
            )
        result = list(
            build_results_from_variables(
                problem,
                values,
                objective,
                self.time,
                config=config,
            )
        )
        result[8] = self.model.solve_details.mip_relative_gap
        if not (self.disconnected_arcs_removed and config["solver"]["multiobjective"]):
            result[6] = [
                [
                    self.model.solution.get_value(self.positive[j, t])
                    for j in range(self.j)
                ]
                for t in range(self.t)
            ]
            result[10] = self.model.solution.get_value(self.lambda_)
            if not self.optimize_f1:
                for t in range(self.t):
                    result[6][t][0] = self._f1_deviation(t)
        if self._relaxation_replaced:
            # Target generation still exports fractional arc/setup values.
            result[0] = values["Z"].transpose(3, 0, 1, 2).tolist()
            result[2] = values["Y"].T.tolist()
        result[12:16] = [
            self.relaxedModelObjVal,
            self.nodeCount,
            self.objBound,
            getattr(self, "new_targets", None),
        ]
        return tuple(result)

    def no_solution_record(self):
        """Status and bound of a MIP that reached the time limit without a solution.

        That is a result of the experiment, written as such. ``None`` when there is a
        solution or the solve ended for another reason (memory, infeasibility), which
        stays a missing task.
        """
        if self.solCount:
            return None
        details = getattr(self.model, "solve_details", None)
        status = str(getattr(details, "status", ""))
        if "time limit" not in status.lower():
            return None
        bound = self.objBound
        if bound is None or not np.isfinite(bound) or abs(bound) >= 1e70:
            bound = float("nan")  # CPLEX has no bound yet (root LP unfinished)
        return {"status": status, "best_bound": float(bound)}

    def _f1_deviation(self, t):
        """Deviation of f1 above its target in period ``t``.

        f1 has no weight, so the model leaves ``p1`` free above its lower bound.
        """
        target = self.new_targets[t]["f1_target"]
        return max(0.0, float(self.model.solution.get_value(self.f1[t])) - target)

    def get_snapshot(self):
        # Physical states are linear in nodes; sparse arc maps avoid R/Z tensors.
        values = {
            "X": np.zeros((self.p, self.t), dtype=float),
            "Y": np.zeros((self.p, self.t), dtype=float),
            "I": np.zeros((self.p, self.i, self.t), dtype=float),
            "Q": np.zeros((self.p, self.v_model, self.i, self.t), dtype=float),
        }
        solution = self.model.solution
        for name, mapping in (
            ("X", self.model.X_p_t),
            ("Y", self.model.Y_p_t),
            ("I", self.model.I_p_i_t),
            ("Q", self.model.Q_p_v_i_t),
        ):
            for key, variable in mapping.items():
                values[name][key] = solution.get_value(variable)
        if self.symmetric_routes:
            values["R"], values["Z"] = self._symmetric_arcs(values["Q"])
        else:
            for name, mapping in (
                ("R", self.model.R_p_v_i_k_t),
                ("Z", self.model.Z_v_i_k_t),
            ):
                values[name] = {}
                for key, variable in mapping.items():
                    value = float(solution.get_value(variable))
                    if value != 0:
                        values[name][key] = value
            if self.aggregated_flow:
                # One load per arc in the model: split it back into the products.
                values["R"] = self._route_flows(values["Z"], values["Q"])
        if self.eta:
            values["eta"] = np.zeros((self.v, self.i, self.t), dtype=float)
            for key, variable in self.eta.items():
                values["eta"][key] = solution.get_value(variable)
        if not self.eta and not (self.symmetric_routes and self._relaxation_replaced):
            # The model allows cycles among customers without delivery, detached
            # from the plant. They carry nothing and only add F5: drop them here,
            # before the route audit, which rejects any arc outside a plant route.
            values["Z"], values["R"], dropped = drop_disconnected_arcs(
                values["Z"], values["R"]
            )
            self.disconnected_arcs_removed = len(dropped)
            if dropped:
                self.log.warning(
                    f">> {len(dropped)} arcos de ciclos desconectados da planta "
                    "removidos da solução do MIP."
                )
        if self.aggregate_vehicles:
            # Output keeps one slice per vehicle: split the fleet-wide routes.
            values = expand_aggregated_vehicles(values, self.v)
        elif self.symmetric_routes:
            # Relaxed targets: one fleet-wide slot, padded to the vehicle axis.
            padded = np.zeros((self.p, self.v, self.i, self.t), dtype=float)
            padded[:, : values["Q"].shape[1]] = values["Q"]
            values["Q"] = padded
        return values

    def _symmetric_arcs(self, q):
        """Directed arcs and loads, ``(R, Z)``, from the edge solution.

        Each route gets an orientation (first customer with the smaller index) and
        the load of an arc is what is still to be delivered. The linear relaxation
        has no routes to orient: every edge becomes half an arc in each direction,
        which keeps the transport costs.
        """
        solution = self.model.solution
        flows, arcs = {}, {}
        for t in range(self.t):
            edges = {
                (i, k): float(solution.get_value(self.model.Xe_i_k_t[i, k, t]))
                for i, k in self.edges
            }
            if self._relaxation_replaced:
                for (i, k), value in edges.items():
                    if value > 1e-9:
                        arcs[(0, i, k, t)] = arcs[(0, k, i, t)] = value / 2
                continue
            routes, cycles = edge_walks(edges)
            for route in routes:
                load = q[:, 0, route, t].sum(axis=1)
                path = [0, *route, 0]
                for a, b in zip(path, path[1:]):
                    arcs[(0, a, b, t)] = 1.0
                    for p in range(self.p):
                        if load[p] > 1e-9:
                            flows[(p, 0, a, b, t)] = float(load[p])
                    if b:
                        load = load - q[:, 0, b, t]
            for cycle in cycles:
                for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                    arcs[(0, a, b, t)] = 1.0
        return flows, arcs

    def get_variables(self):
        from src.solvers._routing_common import materialize_snapshot

        return materialize_snapshot(
            ProblemData.from_map(self.data), self.get_snapshot()
        )

    def get_auxiliary_variables(self):
        if not self.solCount or not Config.get_nested(
            "solver", "multiobjective", default=False
        ):
            return {}
        auxiliary = {
            "P": np.asarray(
                [
                    [
                        self.model.solution.get_value(self.positive[j, t])
                        for t in range(self.t)
                    ]
                    for j in range(5)
                ]
            ),
            "lambda": np.asarray(self.model.solution.get_value(self.lambda_)),
        }
        if not self.optimize_f1:
            auxiliary["P"][0] = [self._f1_deviation(t) for t in range(self.t)]
        if self.negative:
            auxiliary["N"] = np.asarray(
                [
                    [
                        self.model.solution.get_value(self.negative[j, t])
                        for t in range(self.t)
                    ]
                    for j in range(5)
                ]
            )
        return auxiliary

    def _visit_expression(self, v, i, t):
        if self.symmetric_routes:
            return self._route_count(t) if i == 0 else self.model.Ye_i_t[i, t]
        return (
            self.eta[v, i, t]
            if self.eta
            else self.model.sum(
                self.model.Z_v_i_k_t[v, i, k, t] for k in self.outgoing[t][i]
            )
        )

    def createRouteVisitDegrees(self):
        for v in range(self.v):
            for t in range(self.t):
                for i in range(self.i):
                    self.model.add_constraint(
                        self.model.sum(
                            self.model.Z_v_i_k_t[v, i, k, t]
                            for k in self.outgoing[t][i]
                        )
                        == self.eta[v, i, t],
                        ctname=f"ETA_OUT_{v}_{i}_{t}",
                    )
                    self.model.add_constraint(
                        self.model.sum(
                            self.model.Z_v_i_k_t[v, k, i, t]
                            for k in self.incoming[t][i]
                        )
                        == self.eta[v, i, t],
                        ctname=f"ETA_IN_{v}_{i}_{t}",
                    )
                if self.fixed_plan is not None:
                    self.model.add_constraint(
                        self.model.sum(self.eta[v, i, t] for i in range(1, self.i))
                        <= (self.i - 1) * self.eta[v, 0, t],
                        ctname=f"ETA_ACTIVE_{v}_{t}",
                    )
        for t in range(self.t):
            for i in range(1, self.i):
                visits = self.model.sum(self.eta[v, i, t] for v in range(self.v))
                if self.fixed_plan is None:
                    self.model.add_constraint(visits <= 1, ctname=f"ETA_ASSIGN_{i}_{t}")
                else:
                    required = int(
                        self.fixed_plan["delivery_totals"][:, i, t].sum() > 0
                    )
                    self.model.add_constraint(
                        visits == required, ctname=f"ETA_REQUIRED_{i}_{t}"
                    )
        if self.fixed_plan is not None:
            for p in range(self.p):
                for t in range(self.t):
                    self.model.add_constraint(
                        self.model.X_p_t[p, t] == float(self.fixed_plan["X"][p, t]),
                        ctname=f"FIX_X_{p}_{t}",
                    )
                    self.model.add_constraint(
                        self.model.Y_p_t[p, t] == int(self.fixed_plan["Y"][p, t]),
                        ctname=f"FIX_Y_{p}_{t}",
                    )
                    for i in range(1, self.i):
                        self.model.add_constraint(
                            self.model.sum(
                                self.model.Q_p_v_i_t[p, v, i, t] for v in range(self.v)
                            )
                            == float(self.fixed_plan["delivery_totals"][p, i, t]),
                            ctname=f"FIX_Q_{p}_{i}_{t}",
                        )

    def createFixedPlanConstraints(self):
        """Fix production, setups and delivery totals; each loaded customer is visited.

        Used by the route improvement without ``eta``: the routes and, if the
        model is not aggregated, the vehicle assignment stay free. Customers
        without delivery have no arcs, so only loaded customers get a constraint.
        """
        plan = self.fixed_plan
        totals = plan["delivery_totals"]
        for p in range(self.p):
            for t in range(self.t):
                self.model.add_constraint(
                    self.model.X_p_t[p, t] == float(plan["X"][p, t]),
                    ctname=f"FIX_X_{p}_{t}",
                )
                self.model.add_constraint(
                    self.model.Y_p_t[p, t] == int(plan["Y"][p, t]),
                    ctname=f"FIX_Y_{p}_{t}",
                )
                for i in range(1, self.i):
                    self.model.add_constraint(
                        self.model.sum(
                            self.model.Q_p_v_i_t[p, v, i, t]
                            for v in range(self.v_model)
                        )
                        == float(totals[p, i, t]),
                        ctname=f"FIX_Q_{p}_{i}_{t}",
                    )
        for t in range(self.t):
            for i in range(1, self.i):
                if totals[:, i, t].sum() > 0:
                    self.model.add_constraint(
                        self.model.sum(
                            self._visit_expression(v, i, t) for v in range(self.v_model)
                        )
                        == 1,
                        ctname=f"FIX_VISIT_{i}_{t}",
                    )

    def terminate(self):
        model = getattr(self, "model", None)
        if model is not None:
            model.end()
            self.model = None
        if hasattr(self, "solution"):
            self.solution = None

    def generteRelax(self, REPLACE_MODEL=True):
        # Create a linear relaxation of the model using docplex
        linear_relaxer = LinearRelaxer()
        cloned = self.model.clone()
        try:
            relaxed = linear_relaxer.linear_relaxation(cloned)
        finally:
            cloned.end()
        if relaxed is None:
            self.log.error("Relaxation not generated")
            return
        if REPLACE_MODEL:
            self.log.debug("Relaxation model replaced")
            original_model = self.model
            for attr in (
                "X_p_t",
                "Y_p_t",
                "I_p_i_t",
                "Q_p_v_i_t",
                "R_p_v_i_k_t",
                "Z_v_i_k_t",
                *(("F_v_i_k_t",) if self.aggregated_flow else ()),
            ):
                source = getattr(original_model, attr)
                rebound = {
                    key: relaxed.get_var_by_name(variable.name)
                    for key, variable in source.items()
                }
                setattr(
                    relaxed,
                    attr,
                    (
                        ZeroArcDict(rebound)
                        if isinstance(source, ZeroArcDict)
                        else rebound
                    ),
                )
            for attr in ("Xe_i_k_t", "Ue_i_k_t", "Ye_i_t"):
                source = getattr(original_model, attr, None)
                if source is not None:
                    setattr(
                        relaxed,
                        attr,
                        {
                            key: relaxed.get_var_by_name(variable.name)
                            for key, variable in source.items()
                        },
                    )
            self.eta = {
                key: relaxed.get_var_by_name(variable.name)
                for key, variable in self.eta.items()
            }
            self.positive = {
                key: relaxed.get_var_by_name(variable.name)
                for key, variable in self.positive.items()
            }
            if self.negative is not None:
                self.negative = {
                    key: relaxed.get_var_by_name(variable.name)
                    for key, variable in self.negative.items()
                }
            self.lambda_ = relaxed.get_var_by_name(self.lambda_.name)
            self.model = relaxed
            self._relaxation_replaced = True
            original_model.end()

        try:
            solution = relaxed.solve()
            if solution:
                self.relaxedModelObjVal = self._unscale(solution.objective_value)
            else:
                self.relaxedModelObjVal = 0
        finally:
            if not REPLACE_MODEL:
                relaxed.end()

    def _get_cplex_progress_value(self, method_name):
        try:
            progress = self.model.get_cplex().solution.progress
            value = getattr(progress, method_name)()
            return int(value) if value is not None else None
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return None

    def _update_node_progress(self, processed=None, remaining=None):
        if processed is not None:
            self.nodeCount = max(self.nodeCount, int(processed))
        if remaining is not None:
            self.nodesRemaining = int(remaining)

    def processInformationsSolver(self):
        details = getattr(self.model, "solve_details", None)
        if details:
            self.solCount = 1 if self.model.solution else 0
            self.objBound = (
                self._unscale(details.best_bound) if hasattr(details, "best_bound") else 0
            )

            detail_nodes = getattr(details, "nb_nodes_processed", None)
            progress_nodes = self._get_cplex_progress_value("get_num_nodes_processed")
            self._update_node_progress(processed=progress_nodes)
            node_counts = [
                int(value)
                for value in (detail_nodes, progress_nodes)
                if value is not None and int(value) >= 0
            ]
            self.nodeCount = max(self.nodeCount, max(node_counts, default=0))
            progress_remaining = self._get_cplex_progress_value(
                "get_num_nodes_remaining"
            )
            self._update_node_progress(remaining=progress_remaining)
        else:
            self.solCount = 0
            self.objBound = 0
            self.nodeCount = 0
            self.nodesRemaining = 0

    def _record_mip_telemetry(self, elapsed_seconds, has_incumbent, relative_gap):
        if not self.telemetry_config["enabled"]:
            return
        if has_incumbent and self._first_feasible_seconds is None:
            self._first_feasible_seconds = float(elapsed_seconds)
            self._telemetry_events.append(
                {
                    "event": "first_feasible",
                    "elapsed_seconds": float(elapsed_seconds),
                    "source": "mip",
                }
            )
        if (
            relative_gap is not None
            and relative_gap <= self.telemetry_config["gap_target_relative"]
            and self._gap_target_seconds is None
        ):
            self._gap_target_seconds = float(elapsed_seconds)
            self._telemetry_events.append(
                {
                    "event": "gap_target",
                    "elapsed_seconds": float(elapsed_seconds),
                    "gap": float(relative_gap),
                }
            )

    def _record_bound_progress(
        self,
        elapsed_seconds,
        best_bound,
        incumbent_objective=None,
        relative_gap=None,
        nodes_processed=None,
        nodes_remaining=None,
    ):
        if not self.telemetry_config["enabled"] or best_bound is None:
            return
        try:
            best_bound = float(best_bound)
        except (TypeError, ValueError):
            return

        interval = self.telemetry_config.get("bound_progress_interval_seconds", 1.0)
        elapsed_seconds = float(elapsed_seconds)
        if (
            self._last_bound_progress_seconds is not None
            and elapsed_seconds - self._last_bound_progress_seconds < interval
            and best_bound == self._last_bound_progress_value
        ):
            return

        event = {
            "event": "bound_progress",
            "elapsed_seconds": elapsed_seconds,
            "best_bound": best_bound,
            "incumbent_objective": (
                float(incumbent_objective) if incumbent_objective is not None else None
            ),
            "relative_gap": (float(relative_gap) if relative_gap is not None else None),
            "nodes_processed": (
                int(nodes_processed) if nodes_processed is not None else None
            ),
            "nodes_remaining": (
                int(nodes_remaining) if nodes_remaining is not None else None
            ),
            "is_root": nodes_processed == 0 and nodes_remaining == 1,
        }
        self._telemetry_events.append(event)
        self._last_bound_progress_seconds = elapsed_seconds
        self._last_bound_progress_value = best_bound

    def get_telemetry(self):
        details = getattr(self.model, "solve_details", None)
        status = str(getattr(details, "status", "unknown"))
        timed_out = "time limit" in status.lower()
        objective = None
        if getattr(self, "solution", None) is not None:
            try:
                objective = self._unscale(float(self.model.objective_value))
            except Exception:
                pass
        gap = getattr(details, "mip_relative_gap", None)
        self._record_mip_telemetry(self.time, objective is not None, gap)
        self._record_bound_progress(
            self.time,
            self._unscale(getattr(details, "best_bound", None)),
            incumbent_objective=objective,
            relative_gap=gap,
            nodes_processed=self.nodeCount,
            nodes_remaining=self.nodesRemaining,
        )
        rounded_capacity = dict(self._rounded_capacity_stats)
        rounded_capacity["callback_registered"] = (
            self._rounded_capacity_callback_registered
        )
        separator_calls = rounded_capacity["separator_calls"]
        rounded_capacity["separator_average_seconds"] = (
            rounded_capacity["separator_seconds"] / separator_calls
            if separator_calls
            else 0.0
        )
        root_bounds = [
            event["best_bound"]
            for event in self._telemetry_events
            if event.get("event") == "bound_progress" and event.get("is_root")
        ]
        return {
            "strategy": "solver",
            "mip_seconds": float(self.time),
            "status": status,
            "timed_out": timed_out,
            "objective": objective,
            "best_bound": self._unscale(getattr(details, "best_bound", None)),
            "root_bound": root_bounds[0] if root_bounds else None,
            "relative_gap": gap,
            "node_count": self.nodeCount,
            "solution_count": self.solCount,
            "nodes_remaining": self.nodesRemaining,
            "positive_only_deviations": self.positive_only_deviations,
            "objective_scale": self.objective_scale,
            "strengthened_bounds": self.strengthened_bounds,
            "first_feasible_seconds": self._first_feasible_seconds,
            "gap_target_seconds": self._gap_target_seconds,
            "mip_events": list(self._telemetry_events),
            "pso_iterations": [],
            "rounded_capacity": rounded_capacity,
            "applied_features": getattr(self, "applied_features", {}),
        }

    def _rounded_capacity_enabled(self):
        return bool(self.rounded_capacity_config.get("enabled", False))

    def _prepare_rounded_capacity_callback_data(self):
        if not self._rounded_capacity_enabled():
            return False

        self._rounded_capacity_obligatory_demands = build_obligatory_demands(
            self.d_p_i_t, self.I_p_i_0
        )
        cplex_model = self.model.get_cplex()
        index_by_name = {
            name: index for index, name in enumerate(cplex_model.variables.get_names())
        }
        self._rounded_capacity_z_indices = [
            (t, v, i, k, index_by_name[variable.name])
            for (v, i, k, t), variable in self.model.Z_v_i_k_t.items()
        ]
        return True

    def _rounded_capacity_should_separate(self, node_count):
        if node_count == 0:
            return True
        max_non_root_node = int(
            self.rounded_capacity_config.get("max_non_root_node", 200)
        )
        frequency = int(self.rounded_capacity_config.get("node_frequency", 50))
        return node_count <= max_non_root_node and node_count % frequency == 0

    def _rounded_capacity_build_row(self, cut):
        selected = set(customer + 1 for customer in cut.customers)
        indices = []
        values = []
        for t, v, i, k, index in self._rounded_capacity_z_indices:
            if t > cut.tau:
                continue
            if (i in selected) != (k in selected):
                indices.append(index)
                values.append(1.0)
        return indices, values

    def _run_rounded_capacity_separator(self, callback, max_cuts):
        started_at = time.perf_counter()
        self._rounded_capacity_stats["separator_calls"] += 1
        try:
            indices = [item[4] for item in self._rounded_capacity_z_indices]
            values = callback.get_values(indices)
            # The separator uses vehicle sums; avoid constructing a dense Z tensor.
            z_values = np.zeros((self.t, self.i, self.k), dtype=float)
            for item, value in zip(self._rounded_capacity_z_indices, values):
                t, v, i, k, _ = item
                z_values[t, i, k] += float(value)

            separation_stats = {}
            cuts = separate_cumulative_cuts(
                z_values,
                self._rounded_capacity_obligatory_demands,
                self.C,
                max_cuts=max_cuts,
                min_violation=float(
                    self.rounded_capacity_config.get("min_violation", 1e-6)
                ),
                customer_node_offset=1,
                statistics=separation_stats,
            )
            self._rounded_capacity_stats["candidate_evaluations"] += int(
                separation_stats.get("candidate_evaluations", 0)
            )
            self._rounded_capacity_stats["cuts_found"] += len(cuts)
            for cut in cuts:
                self._rounded_capacity_stats["max_violation"] = max(
                    self._rounded_capacity_stats["max_violation"], cut.violation
                )
                if cut.key in self._rounded_capacity_cut_rows:
                    self._rounded_capacity_stats["duplicate_cuts"] += 1
                    continue
                row_indices, row_values = self._rounded_capacity_build_row(cut)
                if not row_indices:
                    self._rounded_capacity_stats["cuts_rejected"] += 1
                    continue
                self._rounded_capacity_cut_rows[cut.key] = (cut.rhs, cut.violation)
                import cplex

                callback.add(
                    cplex.SparsePair(ind=row_indices, val=row_values), "G", cut.rhs
                )
                self._rounded_capacity_stats["cuts_added"] += 1
        finally:
            self._rounded_capacity_stats["separator_seconds"] += (
                time.perf_counter() - started_at
            )

    def _install_rounded_capacity_callback(self):
        if not self._rounded_capacity_enabled():
            return False
        if self.symmetric_routes:
            self.log.warning(
                ">> rounded_capacity_inequalities ignorado com symmetric_routes."
            )
            return False
        try:
            from cplex.callbacks import UserCutCallback

            self._prepare_rounded_capacity_callback_data()
            owner = self

            class RoundedCapacityCallback(UserCutCallback):
                def __call__(self):
                    owner._rounded_capacity_stats["callback_calls"] += 1
                    try:
                        node_count = int(self.get_num_nodes())
                        if not owner._rounded_capacity_should_separate(node_count):
                            return
                        max_cuts = int(
                            owner.rounded_capacity_config.get(
                                "max_cuts_per_callback", 20
                            )
                            if node_count == 0
                            else owner.rounded_capacity_config.get(
                                "max_cuts_per_non_root_callback", 3
                            )
                        )
                        owner._run_rounded_capacity_separator(self, max_cuts)
                    except Exception as error:
                        owner._rounded_capacity_stats["callback_errors"] += 1
                        owner.log.warning(
                            f"Separacao de capacidade arredondada ignorada: {error}"
                        )

            self.model.register_callback(RoundedCapacityCallback)
            self._rounded_capacity_callback_registered = True
            return True
        except Exception as error:
            self.log.warning(
                f"Callback de capacidade arredondada indisponivel: {error}"
            )
            return False

    def _install_mip_telemetry_callback(self):
        try:
            from cplex.callbacks import MIPInfoCallback

            owner = self
            started_at = time.perf_counter()

            class TelemetryCallback(MIPInfoCallback):
                def __call__(self):
                    try:
                        owner._update_node_progress(
                            processed=self.get_num_nodes(),
                            remaining=self.get_num_remaining_nodes(),
                        )
                        if not owner.telemetry_config["enabled"]:
                            return
                        elapsed = time.perf_counter() - started_at
                        incumbent = self.has_incumbent()
                        gap = self.get_MIP_relative_gap() if incumbent else None
                        best_bound = owner._unscale(self.get_best_objective_value())
                        incumbent_objective = (
                            owner._unscale(self.get_incumbent_objective_value())
                            if incumbent
                            else None
                        )
                        owner._record_bound_progress(
                            elapsed,
                            best_bound,
                            incumbent_objective=incumbent_objective,
                            relative_gap=gap,
                            nodes_processed=self.get_num_nodes(),
                            nodes_remaining=self.get_num_remaining_nodes(),
                        )
                        owner._record_mip_telemetry(elapsed, incumbent, gap)
                    except Exception:
                        pass

            self.model.register_callback(TelemetryCallback)
        except Exception as error:
            self.log.warning(f"Telemetria MIP sem callback: {error}")

    def solver(self, numThreads=None, timeLimit=None):
        build_started_at = time.perf_counter()
        self.createDecisionVariables()

        self.log.debug(f"Variabes.start == {self.start['start']}")
        self.crateObjectiveFunction()
        self.log.debug("Objetivo criado")
        if Config.get_nested("solver", "multiobjective"):
            self.createGoalProgrammingRestrictions()
            self.createEpsilonRestricted()
        self.createEstablishInvetoryBalanceAtPlant()
        self.log.debug("Balanceamento estoque Planta criado")
        self.creteInventoryBalancingInventoryCustomers()
        self.log.debug("Balanceamento estoque Cliente criado")
        self.createPlantsMaximum()
        self.log.debug("Planta max criado")
        self.createRelationshipBetweenProduction()
        self.log.debug("Produção criado")
        self.createDelimitMaximumCapacityItemsAtPlant()
        self.log.debug("Capacidade maxima planta criado")
        if self.symmetric_routes:
            self.createSymmetricRouting()
            self.log.debug("Rotas simétricas criadas")
        else:
            self.createVehiclePreventTransshipmentIntermediateNodes()
            self.log.debug("Transshipment criado")
            self.createEliminationSubroutes()
            self.log.debug("Subrotas criado")
            self.createVehicleLoadCapacityDelimited()
            self.log.debug("Capacidade maxima veículo criado")
            if self.routing_profile:
                self.createRouteVisitDegrees()
            else:
                self.createImposeMostOneRouteEachVehicle()
                self.createEnsureRoutesOnlyPlant()
                self.createVehicleMostVisitCustomerEachPeriod()
        if self.fixed_plan is not None and not self.routing_profile:
            self.createFixedPlanConstraints()
        self.applied_features = {
            "strengthened_bounds": self.strengthened_bounds,
            "aggregate_vehicles": self.aggregate_vehicles,
            "positive_only_deviations": self.positive_only_deviations,
            "objective_scale": self.objective_scale,
            "symmetric_routes": self.symmetric_routes,
            "optimize_f1": self.optimize_f1,
            "routing_profile": (
                self.routing_profile["mode"] if self.routing_profile else "full"
            ),
        }
        self.applied_features["visit_delivery_bounds"] = (
            self.createVehicleVisitDeliveryBounds()
        )
        if self.applied_features["visit_delivery_bounds"]:
            self.log.debug("Bounds de entrega por visita em função de Z criados")
        self.applied_features["coelho_inequalities"] = (
            self.createCoelhoValidInequalities()
        )
        if self.applied_features["coelho_inequalities"]:
            self.log.debug("Desigualdades lógicas de Coelho (15)-(17) criadas")
        self.applied_features["minimum_production"] = self.createMinimumProduction()
        self.applied_features["first_need_setup_cuts"] = self.createFirstNeedSetups()
        self.applied_features["facility_location"] = self.createFacilityLocation()
        self.applied_features["aggregated_flow"] = self.aggregated_flow
        self.applied_features["hc1"] = self.createVehicleSymmetryBreaking()
        if self.applied_features["hc1"]:
            self.log.debug("Quebra de simetria VC + HC1 criada")
        if self.start["start"]:
            self.startVariables()
        # self.outModel()
        if Config.get_nested("postprocessing", "build_target"):
            target_use_relaxation = Config.get_nested(
                "relaxed_solution", "target_use_relaxation", default=True
            )
            if target_use_relaxation:
                self.generteRelax(
                    REPLACE_MODEL=Config.get_nested("relaxed_solution", "replace_model")
                )
                self.log.debug("Solução relaxada gerada para construção do target")
            else:
                self.log.debug("Construção do target usando o modelo MIP inteiro")
        else:
            self.log.debug("Solução não relaxada - usando modelo original")

        # Set parameters
        if timeLimit is not None:
            self.model.set_time_limit(time_budget.clamp(timeLimit))
        if numThreads is not None:
            self.model.context.cplex_parameters.threads = numThreads
        self._apply_polishing()

        self.build_seconds = time.perf_counter() - build_started_at
        start_time = time.time()
        self._telemetry_started_at = time.perf_counter()
        self._install_mip_telemetry_callback()
        if not Config.get_nested("postprocessing", "build_target", default=False):
            self.applied_features["rounded_capacity_callback"] = (
                self._install_rounded_capacity_callback()
            )
        if not Config.get_nested("relaxed_solution", "use"):
            self.solution = self.model.solve(log_output=False)
        end_time = time.time()
        self.time = end_time - start_time

        self.processInformationsSolver()
        elapsed = time.perf_counter() - self._telemetry_started_at
        details = getattr(self.model, "solve_details", None)
        self._record_mip_telemetry(
            elapsed, self.solCount > 0, getattr(details, "mip_relative_gap", None)
        )
