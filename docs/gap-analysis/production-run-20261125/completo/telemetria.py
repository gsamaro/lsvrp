#!/usr/bin/env python3
"""Evolution of bound and incumbent in the methods with a full MIP (A and B), from the telemetry.

``elapsed_seconds`` in the event shards counts from the start of the task: the time spent before the MIP
(PSO, and in B also the TSP and the restricted stage) is already included.

The shards have no events during solution polishing (from 3000 s on): only the final record. The curves
therefore stop at 3000 s and the value at the end of the task is drawn as a separate point.

Writes ``generated/tab_telemetria.tex``, ``generated/tab_telemetria_tempo.tex``,
``generated/numbers_telemetria.tex`` and ``figures/production-run-telemetria.pdf``.

Run from the repository root::

    poetry run python docs/gap-analysis/production-run-20261125/completo/telemetria.py --input-dir <new run>
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import COLORS, EXPERIMENTS, LABELS, num, pct, table  # noqa: E402

TIMES = (900, 1200, 1800, 2400, 3000, 3600)
GRID = np.arange(700, 3001, 50)


def last_before(times, values, instant):
    position = np.searchsorted(times, instant, side="right") - 1
    return values[position] if position >= 0 else np.nan


def read_task(events_path):
    summary = pd.read_parquet(events_path.replace(".mip_events.parquet", ".run_summary.parquet")).iloc[0]
    events = pd.read_parquet(events_path).sort_values("elapsed_seconds", kind="stable")
    bounds = events[(events.event == "bound_progress") & events.best_bound.notna() & events.incumbent_objective.notna()]
    times = bounds.elapsed_seconds.to_numpy(float)
    bound = bounds.best_bound.to_numpy(float)
    incumbent = bounds.incumbent_objective.to_numpy(float)
    branching = bounds[bounds.nodes_processed > 0]
    record = {
        "before_mip": float(summary.pipeline_solver_seconds - summary.mip_seconds),
        "mip_seconds": float(summary.mip_seconds),
        "first_root_bound": float(summary.root_bound),
        "nodes": float(summary.node_count),
        "t_branch": float(branching.elapsed_seconds.iloc[0]) if len(branching) else np.nan,
        "branch_bound": float(branching.best_bound.iloc[0]) if len(branching) else np.nan,
        "end_bound": bound[-1],
        "end_incumbent": incumbent[-1],
        "events_while_polishing": int(((times > 3001) & (times < times[-1])).sum()),
    }
    for instant in TIMES:
        record[f"b_{instant}"] = last_before(times, bound, instant)
        record[f"i_{instant}"] = last_before(times, incumbent, instant)
    curve_bound = np.array([last_before(times, bound, t) for t in GRID]) / bound[-1]
    curve_incumbent = np.array([last_before(times, incumbent, t) for t in GRID]) / incumbent[-1]
    return record, curve_bound, curve_incumbent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    args = parser.parse_args()
    generated, figures = HERE / "generated", HERE / "figures"
    generated.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    data, curves, macros = {}, {}, {}
    for key in "AB":
        pattern = os.path.join(args.input_dir, EXPERIMENTS[key], "DATA_PRP_20C", "*", "telemetry", "*.mip_events.parquet")
        loaded = [read_task(path) for path in sorted(glob.glob(pattern))]
        data[key] = pd.DataFrame([item[0] for item in loaded])
        curves[key] = (np.vstack([item[1] for item in loaded]), np.vstack([item[2] for item in loaded]))

    def seconds(value):
        return f"{value:.0f}~s"

    rows = [
        ("Tarefas com telemetria", [str(len(data[k])) for k in "AB"]),
        ("Tempo antes do MIP (mediana)", [seconds(data[k].before_mip.median()) for k in "AB"]),
        ("Tempo do MIP (mediana)", [seconds(data[k].mip_seconds.median()) for k in "AB"]),
        ("Início da ramificação, desde o início da tarefa", [seconds(data[k].t_branch.median()) for k in "AB"]),
        ("Início da ramificação, desde o início do MIP",
         [seconds((data[k].t_branch - data[k].before_mip).median()) for k in "AB"]),
        ("1º limite da raiz / limite final", [num((data[k].first_root_bound / data[k].end_bound).median(), 3) for k in "AB"]),
        ("Limite ao começar a ramificar / final", [num((data[k].branch_bound / data[k].end_bound).median(), 3) for k in "AB"]),
        ("Nós processados (mediana)", [f"{data[k].nodes.median():,.0f}".replace(",", "~") for k in "AB"]),
        ("Nós processados (P90)", [f"{data[k].nodes.quantile(0.9):,.0f}".replace(",", "~") for k in "AB"]),
    ]
    write = lambda name, content: (generated / name).write_text(content, encoding="utf-8")  # noqa: E731
    write("tab_telemetria.tex", table(["Indicador"] + [f"{k}. {LABELS[k]}" for k in "AB"],
                                      [[label] + values for label, values in rows], spec="lrr"))

    rows = []
    for instant in TIMES:
        row = [f"{instant}~s"]
        for key in "AB":
            d = data[key]
            gap = (d[f"i_{instant}"] - d[f"b_{instant}"]) / d[f"i_{instant}"]
            row += [pct(gap.median()), num((d[f"i_{instant}"] / d.end_incumbent).median(), 3),
                    num((d[f"b_{instant}"] / d.end_bound).median(), 3)]
        rows.append(row)
    columns = ["Instante", "A: gap", "A: inc./final", "A: lim./final", "B: gap", "B: inc./final", "B: lim./final"]
    write("tab_telemetria_tempo.tex", table(columns, rows, spec="lrrrrrr"))

    rows = []
    for key in "AB":
        d = data[key]
        gain = (d.i_3000 - d.end_incumbent) / d.i_3000
        rows.append([f"{key}. {LABELS[key]}", pct(gain.median()), pct(gain.mean()), pct(gain.quantile(0.9)),
                     pct((gain > 0.05).mean(), 0), num(d.events_while_polishing.mean(), 1)])
        macros[f"polishGainMedian{key}"] = pct(gain.median())
        macros[f"polishGainMean{key}"] = pct(gain.mean())
        macros[f"polishShareFive{key}"] = pct((gain > 0.05).mean(), 0)
    columns = ["Método", "Mediana", "Média", "P90", "Mais de 5\\%", "Eventos intermediários (média)"]
    write("tab_telemetria_polishing.tex", table(columns, rows, spec="lrrrrr"))

    for key in "AB":
        d = data[key]
        macros[f"beforeMip{key}"] = f"{d.before_mip.median():.0f}"
        macros[f"beforeMipShare{key}"] = pct((d.before_mip / (d.before_mip + d.mip_seconds)).median(), 0)
        macros[f"rootSeconds{key}"] = f"{(d.t_branch - d.before_mip).median():.0f}"
        macros[f"firstRootShare{key}"] = pct((d.first_root_bound / d.end_bound).median(), 0)
        macros[f"branchShare{key}"] = pct((d.branch_bound / d.end_bound).median(), 0)
        macros[f"incAtEighteen{key}"] = pct((d.i_1800 / d.end_incumbent - 1).median(), 0)
        macros[f"incAtThirty{key}"] = pct((d.i_3000 / d.end_incumbent - 1).median(), 1)
        macros[f"boundAtEighteen{key}"] = pct((1 - d.b_1800 / d.end_bound).median(), 1)
        macros[f"nodesMedian{key}"] = f"{d.nodes.median():,.0f}".replace(",", "~")
    write("numbers_telemetria.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for key in "AB":
        bound, incumbent = curves[key]
        for matrix, style, label in ((incumbent, "-", "incumbente"), (bound, "--", "limite inferior")):
            counts = np.sum(~np.isnan(matrix), axis=0)
            shown = counts >= 0.95 * matrix.shape[0]  # only instants reached by almost every task
            ax.plot(GRID[shown], np.nanmedian(matrix[:, shown], axis=0), color=COLORS[key], linestyle=style,
                    linewidth=2, label=f"{key}. {LABELS[key]}: {label}")
    ax.scatter([3600], [1.0], color="#1a1a1a", s=30, zorder=3, label="fim da tarefa")
    ax.axvline(3000, color="#999", linewidth=0.8)
    ax.text(3030, 1.35, "polishing\n(sem registro)", fontsize=8.5, color="#444")
    ax.set_xlim(650, 3700)
    ax.axhline(1, color="#999", linewidth=0.8)
    ax.set_xlabel("Tempo desde o início da tarefa (s)")
    ax.set_ylabel("Valor no instante / valor final (mediana)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures / "production-run-telemetria.pdf")
    plt.close(fig)
    print("written to", generated)


if __name__ == "__main__":
    main()
