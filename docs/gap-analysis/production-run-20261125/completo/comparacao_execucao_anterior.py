#!/usr/bin/env python3
"""Task-by-task comparison of the run of 2026-11-25 with the run of 2026-11-14.

Both runs use the same targets (sha256 ``6443ca74...``), instances, weights and time budgets, so the
objective values are comparable task by task. Writes to ``generated/``:

* ``tab_comparacao.tex``            indicators of each method in the two runs;
* ``tab_comparacao_fo.tex``         paired relative difference of the objective (geometric mean);
* ``tab_decomposicao.tex``          median gap crossing bound and incumbent of the two runs;
* ``tab_estagios.tex``              restricted stage of B (control) and of C;
* ``tab_melhor_conhecida.tex``      distance to the best solution found by any method in either run;
* ``tab_comparacao_peso.tex``       median gap and objective change by weight vector;
* ``numbers_comparacao.tex``        numbers quoted in the text;

and ``figures/production-run-comparacao-gap-cdf.pdf``.

Run from the repository root::

    poetry run python docs/gap-analysis/production-run-20261125/completo/comparacao_execucao_anterior.py \
        --input-dir <new run> --previous-dir <run of 14/11>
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

from common import (  # noqa: E402
    COLORS,
    EXPERIMENTS,
    LABELS,
    PREVIOUS,
    fo_composition,
    geometric_change,
    load_stages,
    load_union,
    num,
    pct,
    table,
    weight_label,
)

GENERATED = HERE / "generated"


def write(name, content):
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / name).write_text(content, encoding="utf-8")


def integer(value):
    return f"{value:,.0f}".replace(",", "~")


def signed(value, digits=1):
    return ("+" if value > 0 else "") + pct(value, digits)


def bound_of(frame):
    return frame.FO * (1 - frame.gap)


def stage_records(base, name, stage):
    paths = glob.glob(os.path.join(base, name, "DATA_PRP_20C", "*", "matheuristic", "*.stages.parquet"))
    frames = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    return frames[frames.stage == stage].set_index("hash_file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--previous-dir", required=True)
    args = parser.parse_args()

    new = {k: load_union(args.input_dir, name)[0] for k, name in EXPERIMENTS.items()}
    old = {k: load_union(args.previous_dir, name)[0] for k, name in PREVIOUS.items()}
    common = {k: new[k].index.intersection(old[k].index) for k in "ABC"}
    macros = {}

    # ---- indicators of the two runs
    rows = []
    for key in "ABC":
        for label, data in (("14/11", old[key]), ("25/11", new[key])):
            has_gap = data.gap.notna().any()
            gap = data.gap.dropna()
            rows.append(
                [
                    f"{key}. {LABELS[key]}" if label == "14/11" else "",
                    label,
                    str(len(data)),
                    num(data.FO.mean()),
                    num(data.FO.median()),
                    pct(gap.median()) if has_gap else "--",
                    pct(gap.mean()) if has_gap else "--",
                    pct((gap <= 0.10).mean()) if has_gap else "--",
                    pct((gap <= 0.20).mean()) if has_gap else "--",
                    num(bound_of(data).median()) if has_gap else "--",
                ]
            )
    columns = ["Método", "Run", "n", "FO média", "FO mediana", "Gap mediano", "Gap médio",
               "$\\le 10\\%$", "$\\le 20\\%$", "Limite mediano"]
    write("tab_comparacao.tex", table(columns, rows, spec="llrrrrrrrr"))

    # ---- paired objective
    rows = []
    for key in "ABC":
        i = common[key]
        d = (new[key].FO[i] - old[key].FO[i]) / old[key].FO[i]
        mean, lo, hi = geometric_change(new[key].FO[i], old[key].FO[i])
        rows.append(
            [
                f"{key}. {LABELS[key]}",
                str(len(d)),
                pct((d < -1e-4).mean(), 0),
                pct((d.abs() <= 1e-4).mean(), 0),
                pct((d > 1e-4).mean(), 0),
                signed(d.median(), 2),
                signed(mean, 2),
                f"[{signed(lo, 2)}; {signed(hi, 2)}]",
            ]
        )
        macros[f"foMean{key}"] = signed(mean, 1)
        macros[f"foBetterFive{key}"] = pct((d < -0.05).mean(), 0)
        macros[f"foWorseFive{key}"] = pct((d > 0.05).mean(), 0)
        macros[f"foMedian{key}"] = signed(d.median(), 1)
        macros[f"foBetter{key}"] = pct((d < -1e-4).mean(), 0)
    columns = ["Método", "n", "Melhorou", "Igual", "Piorou", "Mediana", "Média geom.", "IC 95\\% (geom.)"]
    write("tab_comparacao_fo.tex", table(columns, rows, spec="lrrrrrrr"))

    # ---- what moved the gap: cross bound and incumbent of the two runs
    rows = []
    for key in "AB":
        i = common[key]
        old_bound, new_bound = bound_of(old[key]).loc[i], bound_of(new[key]).loc[i]
        old_fo, new_fo = old[key].FO[i], new[key].FO[i]
        values = [
            old[key].gap[i].median(),
            ((old_fo - new_bound) / old_fo).median(),
            ((new_fo - old_bound) / new_fo).median(),
            new[key].gap[i].median(),
        ]
        rows.append([f"{key}. {LABELS[key]}"] + [pct(v) for v in values])
        ratio = new_bound / old_bound - 1
        macros[f"boundMedian{key}"] = signed(ratio.median(), 1)
        macros[f"boundMean{key}"] = signed(ratio.mean(), 1)
        macros[f"boundUp{key}"] = pct((ratio > 1e-4).mean(), 0)
        delta = new[key].gap[i] - old[key].gap[i]
        macros[f"gapDown{key}"] = pct((delta < 0).mean(), 0)
        macros[f"gapOld{key}"] = pct(values[0])
        macros[f"gapNew{key}"] = pct(values[3])
        macros[f"gapOnlyBound{key}"] = pct(values[1])
        macros[f"gapOnlyIncumbent{key}"] = pct(values[2])
    columns = ["Método", "14/11", "Só o limite novo", "Só a incumbente nova", "25/11"]
    write("tab_decomposicao.tex", table(columns, rows, spec="lrrrr"))

    # ---- stage records: restricted stage of B (unchanged configuration) and of C
    b_old = load_stages(args.previous_dir, PREVIOUS["B"])
    b_new = load_stages(args.input_dir, EXPERIMENTS["B"])
    i = b_new.index.intersection(b_old.index)
    control = b_new.restricted_fo[i] / b_old.restricted_fo[i] - 1
    macros["controlTasks"] = str(len(i))
    macros["controlEqual"] = pct((control.abs() < 1e-4).mean(), 0)
    macros["startMeanB"] = num(b_new.restricted_fo.mean(), 4)
    macros["finalMeanB"] = num(b_new.mip_fo.mean(), 4)

    rows = []
    for label, base, name in (("C em 14/11", args.previous_dir, PREVIOUS["C"]), ("C em 25/11", args.input_dir, EXPERIMENTS["C"])):
        stage = stage_records(base, name, "restricted")
        rejected = stage.validation_errors.map(lambda v: v is not None and len(v) > 0).sum()
        rows.append(
            [
                label,
                integer(stage.variables.median()),
                integer(stage.constraints.median()),
                pct(stage.gap.median()),
                num(stage.objective.median()),
                num(stage.bound.median()),
                str(int(rejected)),
            ]
        )
        suffix = "New" if base == args.input_dir else "Old"
        macros[f"cVariables{suffix}"] = integer(stage.variables.median())
        macros[f"cGap{suffix}"] = pct(stage.gap.median())
    columns = ["Estágio restrito", "Variáveis", "Restrições", "Gap mediano", "FO mediana", "Limite mediano", "Rejeitadas"]
    write("tab_estagios.tex", table(columns, rows, spec="lrrrrrr"))

    # ---- best known solution and best known bound over all runs
    fo = pd.DataFrame({(k, r): d[k].FO for r, d in (("14/11", old), ("25/11", new)) for k in "ABC"})
    bounds = pd.DataFrame({(k, r): bound_of(d[k]) for r, d in (("14/11", old), ("25/11", new)) for k in "AB"})
    best, best_bound = fo.min(axis=1), bounds.max(axis=1)
    violations = sum(int(((bounds[column] - best) / best > 1e-4).sum()) for column in bounds)
    rows = []
    for key in "ABC":
        for run in ("14/11", "25/11"):
            excess = (fo[(key, run)] / best - 1).dropna()
            rows.append(
                [
                    f"{key}. {LABELS[key]}" if run == "14/11" else "",
                    run,
                    pct(excess.median(), 2),
                    pct(excess.mean(), 2),
                    pct(excess.quantile(0.9), 1),
                    pct((excess < 1e-4).mean(), 0),
                ]
            )
    columns = ["Método", "Run", "Mediana acima", "Média acima", "P90 acima", "É a melhor"]
    write("tab_melhor_conhecida.tex", table(columns, rows, spec="llrrrr"))
    combined = (best - best_bound) / best
    macros["boundViolations"] = str(violations)
    macros["combinedGapMedian"] = pct(combined.median())
    macros["combinedGapMean"] = pct(combined.mean())
    macros["combinedGapPNinety"] = pct(combined.quantile(0.9))

    # ---- C against A in each run
    for suffix, data in (("Old", old), ("New", new)):
        i = data["A"].index.intersection(data["C"].index)
        ratio = data["C"].FO[i] / data["A"].FO[i] - 1
        macros[f"cOverAMedian{suffix}"] = pct(ratio.median(), 1)
        macros[f"cOverAMean{suffix}"] = pct(data["C"].FO[i].mean() / data["A"].FO[i].mean() - 1, 1)

    # ---- share of the excess of C over A that comes from f2, in each run
    for suffix, base, names, data in (
        ("Old", args.previous_dir, PREVIOUS, old),
        ("New", args.input_dir, EXPERIMENTS, new),
    ):
        shares = {k: fo_composition(load_union(base, names[k])[1], f1_in_criterion=False) for k in "AC"}
        i = data["A"].index.intersection(data["C"].index)
        f_two = {k: (data[k].FO[i] * shares[k].loc[i, "total_2"]).sum() for k in "AC"}
        excess = data["C"].FO[i].sum() - data["A"].FO[i].sum()
        macros[f"cExcessFTwo{suffix}"] = pct((f_two["C"] - f_two["A"]) / excess)
        macros[f"fTwoShare{suffix}"] = pct(shares["A"]["total_2"].mean())

    # ---- by weight vector
    rows = []
    for value, index in sorted(new["A"].groupby("weight").groups.items()):
        row = [weight_label(value)]
        for key in "AB":
            row += [pct(old[key].gap[index].median()), pct(new[key].gap[index].median())]
        for key in "ABC":
            i = index.intersection(common[key])
            row.append(signed(((new[key].FO[i] - old[key].FO[i]) / old[key].FO[i]).median(), 1))
        rows.append(row)
    columns = ["Pesos $w_1,\\ldots,w_5$", "Gap A 14/11", "Gap A 25/11", "Gap B 14/11", "Gap B 25/11",
               "$\\Delta$FO A", "$\\Delta$FO B", "$\\Delta$FO C"]
    write("tab_comparacao_peso.tex", table(columns, rows, spec="lrrrrrrr"))

    write("numbers_comparacao.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))

    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for key in "AB":
        for run, data, style in (("14/11", old, "--"), ("25/11", new, "-")):
            values = np.sort(data[key].gap.dropna().values) * 100
            ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=COLORS[key], linestyle=style,
                    label=f"{key}. {LABELS[key]}, {run}")
    ax.set_xlabel("Gap (%)")
    ax.set_ylabel("Fração acumulada de tarefas")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures / "production-run-comparacao-gap-cdf.pdf")
    plt.close(fig)
    print("written to", GENERATED)


if __name__ == "__main__":
    main()
