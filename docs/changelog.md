# Changelog

## 2026-12-01

### Fixes

- `validate_targets` took the number of periods from the instance name. `PRP1_C5_P2_V1_T2_S1.dat` has three periods, so a multiobjective run of `DATA_PRP_5C` would stop before starting, and a job with several experiments would run none of them. The check now uses the number declared in the file.

### New

- Added `solver.matheuristic.start: "none"`: the restricted stage of the matheuristic is solved without a MIP start, with neither the PSO nor its decoder involved. When CPLEX finds no incumbent within the limit, the stage returns nothing, as before for an infeasible start. The default (`decoder`) and the fingerprints of the other values are unchanged.
- Configured the runs of the PSO alone (`pso_5c`, `pso_10c`, `pso_20c`, submitted by `script_paralela_pso.sh`): no matheuristic, exact solver or lot sizing bounds; 1000 particles and 1000 iterations as in the runs that handed the PSO to the MIP, capped at 3600 s.
- Added `pso_5c_a001`, `pso_10c_a001` and `pso_20c_a001` (`alpha` 0.01, `script_paralela_pso_a001.sh`). `pso_5c`, `pso_10c` and `pso_20c` set no `solver.alphas` and therefore ran `alpha` 0.99 only (`constants.ALPHA`), although they had been documented as running both; they are left unchanged so that their results are not recomputed.
- Configured the 20C comparison (both `alpha`, 1 thread, 3600 s per task, no polishing): MIP alone adding one reformulation at a time (`mip_agg_20c`, `mip_sym_20c`, `mip_fl_20c`) and then the extra cuts (`mip_fl_cuts_20c`); the hybrids `pso_mip_20c` and `matheuristic_mip_20c` on the last formulation; and `matheuristic_pure_20c` (no MIP start, route improvement, no extra cuts). Queue scripts `script_memshort_mip1.sh`, `script_memshort_mip2.sh`, `script_memshort_hybrid.sh` (one memshort submission each) and `script_paralela_matheuristic.sh`. The restricted stage of the pure matheuristic gets 3540 s so that the route improvement fits in the total budget.
- Added `base_cuts_20c_a001` and `base_cuts_20c_a099`: the 20C runs of the base model (vehicle-indexed) with `strengthened_bounds`, `first_need_setup_cuts` and `visit_delivery_bounds` on and nothing else changed; one queue script per `alpha` on `par128` (`script_par128_base_cuts_a001.sh`, `script_par128_base_cuts_a099.sh`), reserving the node and running 32 tasks at a time (`mpirun -np 33`) to fit its 488 GB.
- A matheuristic task that reaches its time limit without a solution is now written as a result (`solution_status = "no_solution"`), as the exact model already did. Before, it produced no row and left the experiment `incomplete`, so a resubmission reran every task. With `use_as: final` the bound is empty (the restricted bound is not valid for the full problem); with `exact_start` it is the bound of the full MIP.
- All the 20C comparison experiments now run with the three extra reinforcements (`strengthened_bounds`, `first_need_setup_cuts`, `visit_delivery_bounds`), before any of them was submitted: `mip_agg_20c`, `mip_sym_20c` and `matheuristic_pure_20c` turn them on; the facility location experiment without cuts was dropped and `mip_fl_cuts_20c` took the name `mip_fl_20c`; `script_memshort_mip2.sh` runs that single experiment.
- Added `base_cuts_10c` (`script_paralela_base_cuts_10c.sh`): `base_mip_10c` with `strengthened_bounds`, `first_need_setup_cuts` and `visit_delivery_bounds` on and nothing else changed, both `alpha`.
- `target_generation.formulation` accepts the optional `visit_delivery_bounds` (default `true`), so the targets can also be generated for the initial formulation. It is absent from the defaults, so the fingerprint of the existing targets, `0f3b0299`, is unchanged.
- Configured the runs of the initial formulation (`config/config.json`): `base_mip_5c`, `base_mip_10c` (`alpha` 0.01 and 0.99), `base_mip_20c_a001` and `base_mip_20c_a099`. Vehicle-indexed MIP alone, without PSO, matheuristic, polishing, aggregation, symmetric routes, facility location, aggregated flow, first-need inequalities, strengthened bounds or delivery bounds per visit; f1 stays out of the criterion (with the minimum production constraint) and the objective stays scaled. 20C runs last.
- Added `solver.visit_delivery_bounds` (default `true`). With `false` (only without symmetric routes) the model has no `Q <= bound * visit`; the product flow conservation already forbids deliveries without a visit, so the optimum is the same (`tests/test_base_formulation.py`). While `true` the option stays out of the fingerprint.
- A task whose MIP reaches the time limit without any solution is now a result: one row per period with `solution_status = "no_solution"`, `FO`, `gap`, `f1..f5` and totals empty, and `best_bound`. The experiment can then finish as `complete` and a resubmission does not rerun it. Every result gains the columns `solution_status` and `best_bound`. Other endings without a result (memory, infeasibility, errors, an incumbent rejected by the matheuristic audit) still leave the task missing and the experiment `incomplete`. Before the root relaxation finishes, `best_bound` is CPLEX's trivial 0.
- `main.py --experiments a,b` runs only the named experiments of `config.experiments`, without changing their fingerprints, so jobs on different queues share one configuration. One script per experiment of the base model: `script_paralela_5c.sh`, `script_paralela_10c.sh`, `script_memshort.sh` (`base_mip_20c_a001`) and `script_memlong.sh` (`base_mip_20c_a099`).
- Added `solver.alphas` (default `null`): the list of `alpha` values of an experiment. While `null` the run uses `constants.ALPHA` and the option stays out of the fingerprint, so earlier experiments and targets keep theirs (checked against the fingerprint recorded by the run of 28/11). Before this, the values came only from the constant, which the fingerprint does not see: changing it and resubmitting skipped a finished experiment. Tests in `tests/test_experiment_alphas.py`.

## 2026-11-30

### Fixes

- Reports of the run of 25/11 (`docs/gap-analysis/production-run-20261125/`): the claim that the differences between runs were not repetition noise, drawn from the restricted stage of B returning the same value, was wrong. With the same start and the same model the final FO of the full MIP differs by more than 5% in 21% of the tasks. Differences between runs are now summarised by the geometric mean (`geometric_change`), the paired method tables show it next to the arithmetic mean, and the run of 28/11 (B with the aggregated flow, no effect on the final result) was added, with its generator `completo/fluxo_em_b.py`.

## 2026-11-27

### New

- Configured the next 20C production run (`config/config.json`) with a single experiment, `matheuristic_mip_polish_fl_flow`: method B of the run of 25/11 (`matheuristic_mip_polish_fl`) plus `solver.aggregated_flow: true`, which only reaches the restricted stage of the matheuristic. The resolved configurations differ only in the name, the output folder, the telemetry id and that option. The three experiments of 25/11 are no longer listed, so a submission does not rerun them (`matheuristic_flow` ended with 899 of 900 tasks and would otherwise run again).
- Reports of the run of 25/11 against the run of 14/11 in `docs/gap-analysis/production-run-20261125/` (full and paired), with the generators of the tables, the task-by-task comparison and the telemetry analysis.

## 2026-11-26

### Fixes

- Report weight labels are fixed per vector (`LABELLED_WEIGHTS` in `src/reports/utils.py`). They were numbered by order of first appearance in the results file, so the same `$w_{i}$` meant different vectors in reports of different runs. The numbers follow the weight table of the paper, which is the one `out/2026-07-06_union_results.xlsx` produced. A vector outside the list is labelled with its own values. Tables generated from other results files before this change can have another numbering. `weight_mapping.txt` lists the labels in order.

## 2026-11-07

### New

- Configured the next 20C production run (`config/config.json`): three experiments that each change one option of the base of the previous run (same commit logic, same targets, symmetric routes, f1 out of the criterion): `pso_mip_polish_fl` (A, `facility_location: echelon`), `matheuristic_mip_polish_fl` (B, `facility_location: echelon`, which only reaches the full MIP) and `matheuristic_flow` (C, `aggregated_flow: true`, which only reaches the restricted stage). The base declares both options off. The overrides were reduced to what differs from the base (the matheuristic start, TSP, restricted time and route improvement were repeated with the base values) and the resolved configuration of each experiment was checked against the previous run: only the name, the output folder, the telemetry id and the one option differ. The previous experiments (`pso_mip_polish_sym_nof1`, `matheuristic_mip_polish_sym_nof1`, `matheuristic_nof1`) are no longer listed, so a submission does not rerun them; their results stay under their own folders.
- Added `solver.facility_location` (`none` default, `echelon`, `customer`): a facility-location reformulation of the lot sizing on the net requirements of the horizon (`net_requirements`). It is valid for every integer solution, so the MIP optimum is unchanged, and it raises the linear relaxation. Applied to the full MIP only: skipped with a fixed plan and in the restricted stages of the matheuristic. While `none` it is left out of the experiment fingerprint, so earlier runs and targets keep theirs.
- Added `solver.aggregated_flow` (default `false`): in the directed restricted stage of the matheuristic (`arc_order`), one total load per arc `F` replaces the load per product `R`. The network is acyclic and the direction is fixed, so the linear relaxation is the same; the stage has about 67% fewer variables (PRP1_C20: 29,029 to 9,709). On six 20C instances the root LP of the restricted stage was identical (relative difference below 1e-6), with or without Coelho, and 30% to 60% faster with `F`. `R` is rebuilt per product after solving, so `validate_variables` and `ProcessResults` still read it. Off by default and out of the fingerprint while off.
- Added `target_generation.lp.time_limit` (default `1800` seconds, positive number). It is the CPLEX `timelimit` of every LP solved while generating targets (the first relaxed solve and each base and face LP), which used to run without a limit. An LP that reaches it fails its instance with `LP excedeu o limite de tempo` and no other algorithm is tried; finished instances stay in `out/target/work/`. The value is part of the generation fingerprint. A 20C instance (PRP1_S1) finishes all its LPs in about 320 s with one thread.
- The fingerprint of an experiment now includes the SHA-256 of `targets.xlsx` whenever the run reads it (multiobjective and not building targets), and `experiment_state.json` records it as `targets_sha256`. Regenerating the targets with an unchanged configuration therefore moves the old experiment folder to `<name>.stale-<timestamp>` and reruns it, instead of skipping results computed with the old targets. Runs that do not read a targets file keep the fingerprint of the configuration alone.
- Added `solver.first_need_setup_cuts` (default `true`) and `target_generation.formulation.first_need_setup_cuts` (default `true`). For every product that needs production (`first_need_periods` in `src/solvers/_solver_common.py`: customers only consume their own initial stock and the plant covers part of the rest) the model adds `sum_{t <= l*} Y[p,t] >= 1`, with `l*` the first period with a positive requirement. The inequality is valid for every integer solution, so the MIP optimum is unchanged, and it makes the linear relaxation pay a whole setup instead of `x/ub` of one: in the f2-only LP of two 20-customer instances the setup cost went from 3,995 and 3,494 to 5,382 and 4,874 (MIP: 5,600 and 5,100). It is skipped when the setups are already fixed by a plan (`fixed_plan`). The targets generated before this change used the relaxation without it.

## 2026-11-01

### New

- Second production run of the 20-customer instances: `config/config.json` now sets `solver.symmetric_routes: true` and `solver.goal_programming.optimize_f1: false` in the base configuration, and the three experiments are renamed `pso_mip_polish_sym_nof1`, `matheuristic_mip_polish_sym_nof1` and `matheuristic_nof1` (same overrides as before: PSO plus MIP with polishing after 3000 s, matheuristic with an exact-start MIP, matheuristic alone). The new names keep the first run in `out/pso_mip_polish/`, `out/matheuristic_mip_polish/` and `out/matheuristic/` untouched. The targets are the ones generated from the symmetric relaxation (`out/target/targets.xlsx`). In `matheuristic_nof1` the restricted stages keep directed arcs, so only the f1 switch applies.
- `validate_targets` (`src/process/RuntimeContext.py`) runs before a multiobjective job (single run or every experiment): `targets.xlsx` must exist and hold one row per period for every instance of `instance.files`. A missing file used to be only a loader warning, so every task started and then failed.

## 2026-10-31

### New

- Added `solver.symmetric_routes` (default `false`; requires `solver.aggregate_vehicles`). The distance matrix is symmetric in every PRP 1–30 instance of 5, 10 and 20 customers, so the unrestricted MIP and the relaxed target construction use one variable per undirected edge (`Xe`, integer in `{0,1,2}` on plant edges), a signed net load flow per edge (`Ue`, `|u| <= C/2 x`) and a visit variable per customer (`Ye`) instead of the arcs `Z` and the per-product flows `R`. In the 20-customer, 8-product, 12-period instances this is 2,520 edge, 2,520 flow and 240 visit columns instead of 5,040 arc and 40,320 flow columns. The linking inequalities `x_0k <= 2y_k`, `x_ik <= y_i`, `x_ik <= y_k`, `y_k <= routes` are always created with it. The matheuristic stages (`arc_order`, `routing_profile`, `fixed_plan`) keep directed arcs; the PSO and the matheuristic are unchanged. Starts are converted from directed arcs and the extracted solution is converted back to `Z`, `R` and `Q`, so audits, outputs and reports see the same format. Optimal values match the directed model; bound and proof time can differ, hence the default.
- Added `solver.goal_programming.optimize_f1` (default `true`). With `false` (and `multiobjective`), f1 leaves the goal criterion, the weights of f2..f5 are rescaled to sum to one inside the model and in `objective_from_components`, and the total production of every product is fixed at its physical minimum (`createMinimumProduction`, `minimum_production_totals`) so f1 is constant. MIP starts with surplus stock at the end of the horizon are trimmed (`trim_surplus`). `p1` is still reported. Not applied to `build_target`.
- The PSO scores particles with the same criterion (`ParticleSwarmOptimization.objective_config` carries `optimize_f1`), so its comparison with the MIP result stays consistent.
- Both flags are declared in `config/config.json` (`false` and `true`).

### Fixes

- The solution extracted from the unrestricted MIP no longer carries cycles among customers detached from the plant. The model has no constraint tying an arc to the plant, so a cycle without deliveries satisfies every constraint (with or without a circulating load), and CPLEX returns it when it is free under goal programming (F5 below its target). The route audit rejected those incumbents ("Rota desconectada da planta"), which discarded the MIP result in 318 of 900 `matheuristic_mip_polish` tasks of the first production run (all with this error; `pso_mip_polish` discarded 342 of 900 through the same audit, but its stage records were not kept to confirm the error). `get_snapshot` now drops these arcs and the load on them (`drop_disconnected_arcs`); the solution stays feasible and F5 only decreases. `getResults` reports the configured objective, deviations and `lambda` of the cleaned solution. The audit itself is unchanged.

- `validate_variables` no longer returns at the first routing defect (cycle, degree, non-binary arc): it reports it and still runs the quantity, stock, flow, capacity and arc-order checks, so a rejection lists every violation. Defects that make the arcs unreadable (wrong dimensions, invalid index) still return at once.
- A MIP result discarded in favour of the heuristic is no longer silent. `ParticleSwarmOptimization.getResults` logs a warning with the task (file, weight, alpha), the violations, the MIP objective and its gap when the validation rejects it, and an info line when it is valid but not better. `get_artifacts` writes an `exact` stage record (`has_solution`, `selected`, `objective`, `gap`, `bound`, `validation_errors`) through `write_artifacts`, and the telemetry carries `exact_validation_errors`. `DeterministicMatheuristic` logs a warning when the `exact_start`/`pso_start` result is rejected, and a rejected restricted-stage incumbent keeps its objective in `rejected_objective` of the stage record.

### Notes

- Results (`*_fobs.xlsx`, `parquets/`, `union_results`) keep their columns; the new records are in `<instance>/matheuristic/*.stages.parquet`, which `pso_mip_polish` now also writes (one `exact` row per task). `InstanceProcess` skips `write_artifacts` when `get_artifacts` returns `None`.
- A task whose MIP result was a rejected incumbent now returns that incumbent (cleaned), so its objective can be lower than before and the gap is filled in; no model constraint, variable or CPLEX parameter changed.

## 2026-10-20

### New

- Added `experiments` to `config/config.json`: a list of `{name, overrides}` run one after another in a single job (a single queue submission on the cluster). Each experiment is the base configuration with its overrides deep-merged on top, runs to completion including its `union_results`, and writes under `<instance.output>/<name>/`. Overrides of `instance.output`, `workers` and `experiments` are rejected, and every experiment is validated before anything runs. Without `experiments` the behavior is unchanged.
- `src/process/ExperimentRunner.py` keeps an `experiment_state.json` per experiment and resumes safely: it skips an experiment only after opening the exact `union_results` recorded in the state and checking the experiment name, the configuration fingerprint and the number of tasks. A changed configuration moves the old folder to `<name>.stale-<timestamp>` (nothing is deleted). A failing experiment does not stop the next ones and the job exits with code 1.
- The consolidated `union_results` has pairing keys: `experiment`, `experiment_fingerprint`, `experiment_run_tag`, `instance_key`, `task_key` (`instance|weight|alpha`) and `row_key` (`task_key|period`). `task_key` and `row_key` are the same in every experiment for the same instance, weight vector and alpha.
- MPI workers apply the resolved configuration carried by each task (`config_json`), so persistent ranks follow the experiment being run, and one `MPIPoolExecutor` is shared by all experiments. `WorkerProcess.run_parallel` accepts an `executor`, and `Config.experiments()` / `Config.replace()` were added.
- Added `solver.total_time_budget` (default `false`): `timeLimit` becomes the total budget of a task and every CPLEX call receives only the time left (`src/helpers/TimeBudget.py`).
- Added `solver.polishing.after_seconds` (default `null`): starts CPLEX solution polishing on the unrestricted MIP after that many seconds (counted from the task start with a time budget).
- `config/config.json` now holds the production setup for the 20-customer instances (1 thread, 3600 s per task, vehicle-free model, `objective_scale` 1e5, single-threaded PSO) and three experiments: `pso_mip_polish`, `matheuristic_mip_polish` and `matheuristic`.

### Fixes

- The matheuristic PSO start now uses the thread limit of the run instead of every available core.

### Notes

- The tests of the vehicle-indexed model no longer depend on `config/config.json`.

## 2026-10-19

### New

- Added `solver.objective_scale` (default `1.0`; `config/config.json` uses `100000.0`): the multiobjective goal programming objective is multiplied by this factor inside CPLEX, and every objective value and bound read back (`FO`, `objBound`, `relaxedModelObjVal`, bound and incumbent telemetry, matheuristic stage records) is divided by it. `FO`, bound, and gap keep their previous unit.

### Fixes

- With `alpha = 0.99` the marginal cost of a decision variable (about `(1 - alpha) * w * c / target`, between 1e-10 and 1e-5 for the coefficients of `p`) is below the CPLEX optimality tolerance, so the dual and primal simplex stopped before the LP optimum. On the aggregated model the LP value was 3.9% (`PRP13_C20_P8_V5_T12_S4`), 9.7% (`PRP10_C20_P8_V5_T12_S2`) and 7.5% (`PRP19_C30_P10_V5_T12_S4`) above the exact value given by barrier, so the reported lower bound was above the valid one. With a factor of 1e4 the three algorithms agree within 3e-6 (relative), and from 1e5 on they match in every digit measured.

### Notes

- A change of variable `q = p / target` was tried and dropped: it keeps the objective coefficients between 0.002 and 0.99, but the reduced cost of the decision variables is unchanged and the dual simplex stayed inexact.

## 2026-10-10

### New

- Added `solver.aggregate_vehicles` (default `false`): the exact model can drop the vehicle index from `Z`, `R`, and `Q`, bounding plant departures by the fleet size, and rebuilds one route per vehicle on output. The output tuple, Excel, and Parquet contracts are unchanged.
- Added `expand_aggregated_vehicles` and `aggregate_vehicle_axis` to split fleet-wide routes into vehicles and to sum a vehicle-indexed MIP start.
- Added unit and CPLEX integration coverage that compares the aggregated and vehicle-indexed optima.
- Added `decoder.delivery = lookahead` and `solver.pso.initial_bias`: deliveries ahead of the deficit through load levelling and per-customer cover genes, clipped by customer storage, vehicle capacity, fleet capacity, and production time. No instance of the 801 in the repository is left without a feasible particle (103 before); the delivery genes now change the cost and the delivery profile diversity goes from 1 to hundreds.
- Added `solver.pso.decoder` (`setup_threshold`, `routing`): production genes can now skip a setup, customers are partitioned into routes by Clarke-Wright savings, and every route is improved with 2-opt and Or-opt. The numba kernel and the Python reference agree on every option. The legacy decoder remains available.
- Added `solver.matheuristic.start` (`legacy`, `decoder`, `pso`; default `decoder`). The restricted stage used to start from a particle of zero genes with the legacy decoder (objective 24.6 on `PRP13_C20_P8_V5_T12_S4`), and its 137k-variable vehicle-indexed MIP never improved it.
- With `solver.aggregate_vehicles`, the matheuristic stages use the vehicle-free model: the restricted stage keeps binary arcs along the TSP order (`arc_order`, 29k variables instead of 137k) and the route improvement fixes the plan on all arcs (`fixed_plan` without `eta`). The restricted optimum matches the vehicle-indexed one on small instances.
- The route improvement now minimizes the configured objective under goal programming: a lower transport total could still be a worse solution because `lambda` is a maximum.
- Numerical residue in the delivery totals (near 1e-12) no longer counts as a delivery: it made the improvement start infeasible and allowed zero-delivery cycles.

### Improvements

- Matheuristic alone on `PRP13_C20_P8_V5_T12_S4`: 24.6 to 0.25. Across four 20-customer instances it matched or beat PSO followed by the full MIP in three of four at a similar or lower total time (mean 0.2375 against 0.2630, one run each, noisy under CPU contention); the full MIP after it did not improve the solution in 100 seconds.
- Full MIP started from the PSO solution on `PRP13_C20_P8_V5_T12_S4` (5 minutes, 2 threads): the reported gap fell from 100% (vehicle-indexed model, root relaxation did not finish) to 70% with `aggregate_vehicles` and the old PSO, and to 30% with `aggregate_vehicles` and the new PSO (objective 0.2405, bound 0.1685).
- PSO cost on `PRP13_C20_P8_V5_T12_S4` dropped from 1.20 to 0.35; across 12 instances of 20 customers the mean cost went from 0.73 to 0.28.
- `config/config.json` disables `lot_sizing_bounds`: with them on, the PSO only returned the LP vertex (`X = lower`), and they rescued no infeasible instance.

### Notes

- On `PRP13_C20_P8_V5_T12_S4` the delivery lookahead does not lower the PSO cost (five seeds: 0.327 before, 0.335 after); its value is feasibility on tight instances and diversity. Only one of the delivery genes per customer and period is read.
- The matheuristic stages, relaxed target construction, and HC1/VC do not use the aggregated model; Coelho inequalities and rounded capacity cuts remain valid with it.
- Documented that the objective coefficients of `p_t^j` are below the default CPLEX optimality tolerance, so an unscaled LP can return a value above its optimum.

## 2026-10-04

### New

- Added a configurable deterministic MPPRP matheuristic with a shared TSP order, restricted routing, route improvement, and optional exact or PSO initialization.
- Added complementary stage outputs, an offline debug notebook, and the mathematical and implementation documentation.
- Added unit coverage for fractional quantities, routing stages, solver handoffs, and debug outputs.

### Improvements

- Standardized production, inventory, delivery, and load quantities as continuous `float64` values across the exact solver and PSO.
- Added optional PSO iteration time limit and kept matheuristic stage budgets independent.
- Expanded the debug notebook with run discovery and period-by-period demand service and inventory balance analysis.

### Fixes

- Preserved valid best solutions when a later exact solve has no better feasible incumbent.
- Kept stage-specific gaps from being reported as bounds for the unrestricted MPPRP.
