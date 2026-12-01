#!/usr/bin/env python3
"""Method B with the aggregated flow (run of 2026-11-28) against B of 25/11, and the run-to-run noise.

The only configuration change is ``solver.aggregated_flow``, which reaches the restricted stage of the
matheuristic. In the tasks where that stage returned the same value in both runs the full MIP received
the same start and is the same model, so the differences between the two runs in those tasks measure the
noise of repeating a time-limited task. Writes to ``generated/``:

* ``tab_fluxob_resultado.tex``   final results of B, B with the flow and A;
* ``tab_fluxob_estagio.tex``     restricted stage of B in the two runs;
* ``tab_fluxob_trajetoria.tex``  incumbent along the full MIP, with the flow against without it;
* ``tab_ruido.tex``              differences between the two runs in the tasks with the same start;
* ``numbers_fluxob.tex``         numbers quoted in the text.

Run from the repository root::

    poetry run python docs/gap-analysis/production-run-20261125/completo/fluxo_em_b.py \
        --input-dir <run of 25/11> --flow-dir <run of 28/11>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import EXPERIMENTS, bootstrap_mean_ci, geometric_change, load_union, num, pct, table  # noqa: E402

FLOW = "matheuristic_mip_polish_fl_flow"
INSTANTS = (900, 1200, 1800, 2400, 3000)
GENERATED = HERE / "generated"


def write(name, content):
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / name).write_text(content, encoding="utf-8")


def signed(value, digits=2):
    return ("+" if value > 0 else "") + pct(value, digits)


def integer(value):
    return f"{value:,.0f}".replace(",", "~")


def task_key(instance_file, weight, alpha):
    instance = os.path.normpath(instance_file)
    return f"{instance[instance.index('data'):]}|{weight}|{alpha:g}"


def stages(base, name):
    rows = {}
    for path in glob.glob(os.path.join(base, name, "DATA_PRP_20C", "*", "matheuristic", "*.stages.parquet")):
        meta = json.load(open(path.replace(".stages.parquet", ".metadata.json")))
        records = pd.read_parquet(path).set_index("stage")
        restricted, exact = records.loc["restricted"], records.loc["exact_start"]
        errors = restricted.validation_errors
        rows[task_key(meta["instance_file"], meta["weight"], meta["alpha"])] = {
            "objective": restricted.objective,
            "bound": restricted.bound,
            "gap": restricted.gap,
            "variables": restricted.variables,
            "constraints": restricted.constraints,
            "rejected": errors is not None and len(errors) > 0,
            "exact_variables": exact.variables,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def trajectories(base, name):
    rows = {}
    for path in glob.glob(os.path.join(base, name, "DATA_PRP_20C", "*", "telemetry", "*.mip_events.parquet")):
        summary = pd.read_parquet(path.replace(".mip_events.parquet", ".run_summary.parquet")).iloc[0]
        events = pd.read_parquet(path).sort_values("elapsed_seconds", kind="stable")
        events = events[(events.event == "bound_progress") & events.incumbent_objective.notna()]
        times = events.elapsed_seconds.to_numpy(float)
        incumbent = events.incumbent_objective.to_numpy(float)
        weight = summary.weight if isinstance(summary.weight, str) else list(summary.weight)
        row = {"first": incumbent[0], "final": incumbent[-1], "nodes": float(summary.node_count)}
        for instant in INSTANTS:
            position = np.searchsorted(times, instant, side="right") - 1
            row[f"i{instant}"] = incumbent[position] if position >= 0 else np.nan
        rows[task_key(summary.instance_file, weight, summary.alpha)] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def pso_costs(base, name):
    values = []
    for path in glob.glob(os.path.join(base, name, "logs", "*.log")):
        values += [float(v) for v in re.findall(r"PSO final best_cost=([0-9.eE+-]+)", Path(path).read_text())]
    return np.sort(np.array(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Run of 25/11.")
    parser.add_argument("--flow-dir", required=True, help="Run of 28/11 (B with the aggregated flow).")
    args = parser.parse_args()
    b_name = EXPERIMENTS["B"]

    old = load_union(args.input_dir, b_name)[0]
    new = load_union(args.flow_dir, FLOW)[0].loc[old.index]
    a = load_union(args.input_dir, EXPERIMENTS["A"])[0].loc[old.index]
    stage_old = stages(args.input_dir, b_name).loc[old.index]
    stage_new = stages(args.flow_dir, FLOW).loc[old.index]
    path_old = trajectories(args.input_dir, b_name).loc[old.index]
    path_new = trajectories(args.flow_dir, FLOW).loc[old.index]
    macros = {}

    # ---- final results
    rows = []
    for label, data in (("B (25/11)", old), ("B com fluxo agregado (28/11)", new), ("A (25/11)", a)):
        gap = data.gap.dropna()
        rows.append([label, str(len(data)), num(data.FO.mean()), num(data.FO.median()), pct(gap.median()),
                     pct(gap.mean()), pct((gap <= 0.10).mean()), pct((gap <= 0.20).mean())])
    columns = ["Execução", "n", "FO média", "FO mediana", "Gap mediano", "Gap médio", "$\\le 10\\%$", "$\\le 20\\%$"]
    write("tab_fluxob_resultado.tex", table(columns, rows, spec="lrrrrrrr"))

    for label, x, y in (("flowFinal", new.FO, old.FO), ("flowVsA", new.FO, a.FO), ("noFlowVsA", old.FO, a.FO)):
        mean, low, high = geometric_change(x, y)
        macros[label] = signed(mean)
        macros[f"{label}Interval"] = f"[{signed(low)}; {signed(high)}]"
    gap_change = (new.gap - old.gap).dropna() * 100
    low, high = bootstrap_mean_ci(gap_change.values)
    macros["flowGapPoints"] = num(gap_change.mean(), 2)
    macros["flowGapPointsInterval"] = f"[{num(low, 2)}; {num(high, 2)}]"

    # ---- restricted stage
    change = (stage_new.objective.astype(float) / stage_old.objective.astype(float) - 1).dropna()
    identical = change.abs() < 1e-9
    better = change < -1e-4
    macros["stageIdentical"] = pct(identical.mean(), 0)
    macros["stageBetter"] = pct(better.mean(), 0)
    macros["stageBetterGain"] = pct(-change[better].median())
    macros["stageGeometric"] = signed(geometric_change(stage_new.objective[change.index].astype(float),
                                                       stage_old.objective[change.index].astype(float))[0], 1)
    rows = []
    for label, stage in (("B (25/11)", stage_old), ("B com fluxo agregado", stage_new)):
        rows.append([label, integer(stage.variables.median()), integer(stage.constraints.median()),
                     pct(stage.gap.astype(float).median()), num(stage.bound.astype(float).median()),
                     num(stage.objective.astype(float).mean()), str(int(stage.rejected.sum()))])
    columns = ["Estágio restrito (180~s)", "Variáveis", "Restrições", "Gap mediano", "Limite mediano", "FO média",
               "Rejeitadas"]
    write("tab_fluxob_estagio.tex", table(columns, rows, spec="lrrrrrr"))
    pso_old, pso_new = pso_costs(args.input_dir, b_name), pso_costs(args.flow_dir, FLOW)
    macros["psoIdentical"] = "sim" if len(pso_old) == len(pso_new) and np.allclose(pso_old, pso_new, rtol=1e-9) else "não"
    macros["psoMean"] = num(pso_old.mean(), 4)
    macros["stageMeanOld"] = num(stage_old.objective.astype(float).mean(), 4)
    macros["stageMeanNew"] = num(stage_new.objective.astype(float).mean(), 4)
    macros["finalMeanOld"] = num(old.FO.mean(), 4)

    # ---- the same start or a different one
    same = pd.Series(False, index=old.index)
    same.loc[identical[identical].index] = True
    macros["nSameStart"] = str(int(same.sum()))
    macros["nChangedStart"] = str(int((~same).sum()))
    macros["sameFirstIncumbent"] = pct((np.abs(path_new["first"] / path_old["first"] - 1)[same] < 1e-4).mean(), 0)
    macros["sameModel"] = pct((stage_new.exact_variables == stage_old.exact_variables).mean(), 0)

    rows = []
    for column, label in [("first", "1ª incumbente do MIP")] + [(f"i{t}", f"{t}~s") for t in INSTANTS] + [("final", "fim")]:
        row = [label]
        for mask in (same | ~same, ~same):
            mean, low, high = geometric_change(path_new[column][mask], path_old[column][mask])
            row += [signed(mean), f"[{signed(low)}; {signed(high)}]"]
        rows.append(row)
    columns = ["Instante", "Todas", "IC 95\\%", "Partida mudou", "IC 95\\%"]
    write("tab_fluxob_trajetoria.tex", table(columns, rows, spec="lrrrr"))
    for column, label in (("first", "changedStart"), ("i1800", "changedEighteen"), ("final", "changedFinal")):
        macros[label] = signed(geometric_change(path_new[column][~same], path_old[column][~same])[0], 1)

    # ---- noise: same start and same model
    fo_change = (new.FO / old.FO - 1)[same]
    gap_points = ((new.gap - old.gap) * 100)[same]
    bound_change = (new.FO * (1 - new.gap) / (old.FO * (1 - old.gap)) - 1)[same]
    nodes_change = (path_new.nodes / path_old.nodes - 1)[same]
    rows = []
    for label, series, fmt in (
        ("$|\\Delta$ FO final$|$", fo_change.abs(), lambda v: pct(v, 2)),
        ("$|\\Delta$ gap$|$ (pontos)", gap_points.abs(), lambda v: num(v, 2)),
        ("$|\\Delta$ limite$|$", bound_change.abs(), lambda v: pct(v, 3)),
        ("$|\\Delta$ nós processados$|$", nodes_change.abs(), lambda v: pct(v, 1)),
    ):
        rows.append([label, fmt(series.median()), fmt(series.quantile(0.75)), fmt(series.quantile(0.9)),
                     fmt(series.quantile(0.95))])
    write("tab_ruido.tex", table(["Diferença entre as duas execuções", "Mediana", "P75", "P90", "P95"], rows, spec="lrrrr"))
    macros["noiseFoMedian"] = pct(fo_change.abs().median(), 2)
    macros["noiseFoAboveOne"] = pct((fo_change.abs() > 0.01).mean(), 0)
    macros["noiseFoAboveFive"] = pct((fo_change.abs() > 0.05).mean(), 0)
    macros["noiseFoIdentical"] = pct((fo_change.abs() < 1e-4).mean(), 0)
    macros["noiseBoundMedian"] = pct(bound_change.abs().median(), 3)
    macros["noiseGapMedian"] = num(gap_points.abs().median(), 2)
    for column, label in (("i1800", "noiseSameEighteen"), ("i2400", "noiseSameTwentyFour"), ("i3000", "noiseSameThirty")):
        macros[label] = pct((np.abs(path_new[column] / path_old[column] - 1)[same] < 1e-4).mean(), 0)

    write("numbers_fluxob.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print("written to", GENERATED)


if __name__ == "__main__":
    main()
