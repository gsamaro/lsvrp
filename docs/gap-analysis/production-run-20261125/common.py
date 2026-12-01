"""Helpers shared by the reports of the production run of 2026-11-25 (completo and pareado).

The run is compared with the one of 2026-11-14 (``PREVIOUS``): same targets, same budgets; the only
configuration changes are ``facility_location = "echelon"`` in A and B and ``aggregated_flow`` in C.
To rebuild the inputs, unzip the three result archives of the run into one directory (one folder per
experiment) and pass it as ``--input-dir``.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

EXPERIMENTS = {
    "A": "pso_mip_polish_fl",
    "B": "matheuristic_mip_polish_fl",
    "C": "matheuristic_flow",
}
PREVIOUS = {
    "A": "pso_mip_polish_sym_nof1",
    "B": "matheuristic_mip_polish_sym_nof1",
    "C": "matheuristic_nof1",
}
LABELS = {
    "A": "PSO + MIP",
    "B": "Matheur\u00edstica + MIP",
    "C": "Matheur\u00edstica",
}
COLORS = {"A": "#1f77b4", "B": "#d95f02", "C": "#2a9d4b"}
EXPECTED_TASKS = 900


def num(value, digits=4):
    """Decimal-comma number for LaTeX text."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "--"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value, digits=1):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "--"
    return f"{100 * value:.{digits}f}".replace(".", ",") + "\\%"


def weight_label(text):
    values = [float(x) for x in str(text).strip("[]").split(",")]
    return "(" + "; ".join(f"{v:g}".replace(".", ",") for v in values) + ")"


def table(columns, rows, spec=None, header_note=None):
    spec = spec or "l" + "r" * (len(columns) - 1)
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(columns) + " \\\\", "\\midrule"]
    out += [" & ".join(str(c) for c in row) + " \\\\" for row in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- loading


def load_union(input_dir, name):
    path = glob.glob(os.path.join(input_dir, name, "*-union_results.xlsx"))[0]
    frame = pd.read_excel(path)
    grouped = frame.groupby("task_key")
    tasks = grouped.first().reset_index()[
        ["task_key", "file", "weight", "alpha", "FO", "gap", "solver_time", "classe", "seeds", "instancia"]
    ]
    totals = grouped[["f1", "f2", "f3", "f4", "f5", "total_setup", "total_production"]].sum().reset_index()
    return tasks.merge(totals, on="task_key").set_index("task_key"), frame


def load_stages(input_dir, name=None):
    base = os.path.join(input_dir, name or EXPERIMENTS["B"], "DATA_PRP_20C")
    records = []
    for path in glob.glob(os.path.join(base, "*", "matheuristic", "*.stages.parquet")):
        metadata = json.load(open(path.replace(".stages.parquet", ".metadata.json")))
        stages = pd.read_parquet(path)
        exact = stages[stages.stage == "exact_start"].iloc[0]
        restricted = stages[stages.stage == "restricted"].iloc[0]
        instance = os.path.normpath(metadata["instance_file"])
        instance = instance[instance.index("data"):]
        records.append(
            {
                "task_key": f"{instance}|{metadata['weight']}|{metadata['alpha']:g}",
                "mip_fo": float(exact.objective),
                "mip_bound": float(exact.bound),
                "mip_gap": float(exact.gap),
                "mip_selected": bool(exact.selected),
                "restricted_fo": float(restricted.objective),
                "restricted_gap": float(restricted.gap),
                "validation_errors": ";".join(exact.validation_errors) if exact.validation_errors is not None else "",
            }
        )
    return pd.DataFrame(records).set_index("task_key")


def bootstrap_mean_ci(values, seed=0, draws=4000):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    means = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def geometric_change(x, y):
    """Geometric mean of ``x / y - 1`` over paired tasks, with its bootstrap 95% interval.

    The arithmetic mean of ratios is biased upward when both runs are noisy, so differences between
    runs or methods are summarised by the geometric mean.
    """
    logs = np.log(np.asarray(x, float) / np.asarray(y, float))
    logs = logs[~np.isnan(logs)]
    low, high = bootstrap_mean_ci(logs)
    return float(np.expm1(logs.mean())), float(np.expm1(low)), float(np.expm1(high))


# ------------------------------------------------------------------ FO composition


def fo_composition(frame, f1_in_criterion):
    """Share of each cost f_j in the value of the goal-programming objective, per task.

    The objective is ``alpha * lambda + (1 - alpha) * sum_{j,t} w_j p_jt / b_jt`` with ``lambda`` the
    largest ``w_j p_jt / b_jt`` over ``j`` and ``t``. The sum splits exactly by ``j``. The ``alpha * lambda``
    term is attributed to the cost ``j`` that attains the maximum. ``f1_in_criterion`` False drops f1 and
    renormalizes the other weights (``optimize_f1 = false``). Returns a frame indexed by ``task_key`` with
    ``lam_j``, ``sum_j`` and ``total_j`` (fractions of the FO, ``j = 1..5``).
    """
    import ast

    rows = {}
    for task, g in frame.groupby("task_key"):
        w = np.array(ast.literal_eval(g["weight"].iloc[0]), float)
        if not f1_in_criterion:
            w[0] = 0.0
            w /= w.sum()
        alpha = float(g["alpha"].iloc[0])
        p = np.stack([g[f"p{j}"].values for j in range(1, 6)])
        b = np.stack([g[f"new_f{j}_target"].values for j in range(1, 6)])
        weighted = w[:, None] * p / b
        owner = int(weighted.max(axis=1).argmax())
        lam = np.zeros(5)
        lam[owner] = alpha * weighted.max()
        sums = (1 - alpha) * weighted.sum(axis=1)
        value = lam.sum() + sums.sum()
        rows[task] = np.concatenate([lam / value, sums / value, (lam + sums) / value])
    columns = [f"{kind}_{j}" for kind in ("lam", "sum", "total") for j in range(1, 6)]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def composition_table(shares, f1_in_criterion):
    """LaTeX table of the mean share of each f_j in the FO, for methods A, B and C.

    ``shares`` maps ``"A"``, ``"B"``, ``"C"`` to ``fo_composition`` frames.
    """
    names = ["f1 (produção)", "f2 (setup)", "f3 (estoque)", "f4 (transp. fixo)", "f5 (transp. variável)"]
    rows = []
    for j, name in enumerate(names, start=1):
        if j == 1 and not f1_in_criterion:
            rows.append([name] + ["fora do critério"] * 1 + ["--"] * 4)
            continue
        rows.append(
            [
                name,
                pct(shares["A"][f"total_{j}"].mean(), 1),
                pct(shares["A"][f"lam_{j}"].mean(), 1),
                pct(shares["A"][f"sum_{j}"].mean(), 1),
                pct(shares["B"][f"total_{j}"].mean(), 1),
                pct(shares["C"][f"total_{j}"].mean(), 1),
            ]
        )
    lam_total = shares["A"][[f"lam_{j}" for j in range(1, 6)]].sum(axis=1).mean()
    rows.append(["Total", "100\\%", pct(lam_total, 1), pct(1 - lam_total, 1), "100\\%", "100\\%"])
    return table(
        ["Componente", "A: total", "A: via $\\alpha\\lambda$", "A: via soma", "B: total", "C: total"],
        rows,
        spec="lrrrrr",
    )
