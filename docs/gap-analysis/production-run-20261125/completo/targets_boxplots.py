#!/usr/bin/env python3
"""Boxplots of the cost components, of the targets and of the imbalance among objectives.

Reads the ``*-union_results.xlsx`` of the three experiments of the production run of
2026-11-25 and writes, next to this script,

* ``figures/boxplot_componentes.png``           total cost of f1..f5 per task and method;
* ``figures/boxplot_componentes_relativo.png``  cost of B and C relative to A;
* ``figures/boxplot_normalizado.png``           weighted normalized deviations and who attains lambda;
* ``generated/tab_btilde.tex``, ``generated/numbers_targets.tex`` with the numbers quoted in the text.

Run from the repository root::

    poetry run python docs/gap-analysis/production-run-20261125/completo/targets_boxplots.py \
        --input-dir <directory with one folder per experiment>
"""

from __future__ import annotations

import argparse
import ast
import glob
import os
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import COLORS, EXPERIMENTS, LABELS, num  # noqa: E402

FIGURES = HERE / "figures"
GENERATED = HERE / "generated"
TITLE = {
    "f1": "f1 · produção",
    "f2": "f2 · setup",
    "f3": "f3 · estoque",
    "f4": "f4 · transporte fixo",
    "f5": "f5 · transporte variável",
}
SHORT = {"f2": "f2\nsetup", "f3": "f3\nestoque", "f4": "f4\ntransp. fixo", "f5": "f5\ntransp. var."}
FLIER = dict(marker="o", markersize=2.5, markerfacecolor="#888", markeredgecolor="none", alpha=0.5)
LINES = dict(
    medianprops=dict(color="#1a1a1a", linewidth=1.6),
    whiskerprops=dict(color="#555"),
    capprops=dict(color="#555"),
)


def read_union(input_dir, name):
    return pd.read_excel(glob.glob(os.path.join(input_dir, name, "*-union_results.xlsx"))[0])


def style(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def box(ax, data, colors, labels=None, whis=1.5, widths=0.6):
    bp = ax.boxplot(data, patch_artist=True, widths=widths, whis=whis, showfliers=True, flierprops=FLIER, **LINES)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#333")
    ax.scatter(
        range(1, len(data) + 1), [np.mean(d) for d in data],
        marker="D", s=22, color="white", edgecolor="#1a1a1a", zorder=3,
    )
    if labels:
        ax.set_xticks(range(1, len(data) + 1))
        ax.set_xticklabels(labels, fontsize=9.5)
    style(ax)
    return bp


def component_totals(frames):
    totals = {k: f.groupby("task_key")[["f1", "f2", "f3", "f4", "f5"]].sum() for k, f in frames.items()}
    common = totals["A"].index
    for k in totals:
        common = common.intersection(totals[k].index)
    return totals, common


def figure_components(totals, common):
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.8))
    for ax, j in zip(axes, ["f1", "f2", "f3", "f4", "f5"]):
        box(ax, [totals[k].loc[common, j].values for k in "ABC"], [COLORS[k] for k in "ABC"], ["A", "B", "C"])
        ax.set_title(TITLE[j] + ("\n(igual nos 3 métodos)" if j == "f1" else ""), fontsize=11)
        if j != "f2":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[k], alpha=0.78, ec="#333") for k in "ABC"]
    fig.legend(handles, [LABELS[k] for k in "ABC"], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=11)
    fig.text(0.5, -0.02, f"Custo total no horizonte por tarefa (12 períodos), {len(common)} tarefas em comum. "
             "Caixa: quartis; linha: mediana; losango: média; bigodes: 1,5×IQR.",
             ha="center", fontsize=9.5, color="#444")
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "boxplot_componentes.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6))
    relative = {}
    for ax, j in zip(axes, ["f2", "f3", "f4", "f5"]):
        ratio = [(totals[k].loc[common, j] / totals["A"].loc[common, j] - 1).values * 100 for k in "BC"]
        relative[j] = ratio
        box(ax, ratio, [COLORS[k] for k in "BC"], ["B contra A", "C contra A"], widths=0.55)
        ax.axhline(0, color="#999", linewidth=0.9)
        ax.set_title(TITLE[j], fontsize=11)
        ax.set_ylabel("variação do custo (%)" if j == "f2" else "")
        lo, hi = np.percentile(np.concatenate(ratio), [1, 99])
        pad = 0.15 * (hi - lo + 1)
        ax.set_ylim(lo - pad, hi + pad)
    fig.text(0.5, -0.03, f"Variação do custo total no horizonte de cada tarefa em relação a A ({len(common)} tarefas). "
             "Positivo = mais caro que A. Eixo cortado em p1–p99; caixa: quartis; linha: mediana; losango: média.",
             ha="center", fontsize=9.5, color="#444")
    plt.tight_layout()
    fig.savefig(FIGURES / "boxplot_componentes_relativo.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return relative


def normalized_deviations(frame):
    """Per task: sum and max over periods of ``w_j p_jt / b_jt`` (f1 out), and who attains lambda."""
    frame = frame.copy()
    frame["w"] = frame["weight"].apply(ast.literal_eval)
    sums, maxima, owner = [], [], []
    for _, g in frame.groupby("task_key"):
        w = np.array(g["w"].iloc[0], float)
        w[0] = 0.0
        w /= w.sum()
        p = np.stack([g[f"p{j}"].values for j in range(1, 6)])
        b = np.stack([g[f"new_f{j}_target"].values for j in range(1, 6)])
        weighted = w[:, None] * p / b
        sums.append(weighted.sum(axis=1))
        maxima.append(weighted.max(axis=1))
        owner.append(int(weighted.max(axis=1).argmax()))
    return np.array(sums), np.array(maxima), np.array(owner)


def figure_normalized(frame):
    sums, maxima, owner = normalized_deviations(frame)
    columns = (1, 2, 3, 4)
    names = ["f2", "f3", "f4", "f5"]
    colors = ["#d95f02", "#6b8fb5", "#6b8fb5", "#6b8fb5"]
    labels = [SHORT[n] for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for ax, matrix, title, ylabel in (
        (axes[0], sums, "Soma no horizonte  Σ_t w·p/b̃", "desvio normalizado e ponderado (escala log)"),
        (axes[1], maxima, "Pior período  max_t w·p/b̃  (candidato a λ)", ""),
    ):
        box(ax, [matrix[:, j] for j in columns], colors, labels)
        ax.set_yscale("log")
        ax.set_ylim(0.02, None)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=9.5)
    share = [100 * float((owner == j).mean()) for j in columns]
    axes[2].bar(range(1, 5), share, color=colors, width=0.6, edgecolor="#333", alpha=0.85)
    for x, value in zip(range(1, 5), share):
        axes[2].text(x, value + 1.5, f"{value:.1f}%".replace(".", ","), ha="center", fontsize=10)
    axes[2].set_ylim(0, 112)
    axes[2].set_xticks(range(1, 5))
    axes[2].set_xticklabels(labels, fontsize=9.5)
    axes[2].set_title("Quem atinge λ (% das tarefas)", fontsize=11)
    axes[2].set_ylabel(f"% das {len(owner)} tarefas", fontsize=9.5)
    style(axes[2])
    fig.text(0.5, -0.03, f"Experimento A ({len(owner)} tarefas); B e C seguem o mesmo padrão. w = pesos sem f1, renormalizados; "
             "p = desvio acima do target; b̃ = target ajustado. f1 está fora do critério.\n"
             "Caixa: quartis; linha: mediana; losango: média; bigodes: 1,5×IQR; eixo vertical logarítmico.",
             ha="center", fontsize=9.3, color="#444")
    plt.tight_layout()
    fig.savefig(FIGURES / "boxplot_normalizado.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    ratio_f2 = np.median(maxima[:, 1] / np.maximum(maxima[:, [2, 3, 4]].max(axis=1), 1e-9))
    return sums, maxima, share, float(ratio_f2)


def btilde_table(frame):
    """Mean and median of the adjusted target against the real cost per period and objective."""
    unique = frame.drop_duplicates(["file", "time"])
    rows = []
    for j in range(1, 6):
        b = unique[f"new_f{j}_target"]
        real = frame[f"f{j}"]
        rows.append(
            [
                TITLE[f"f{j}"].replace("·", "--"),
                f"{b.mean():,.0f}".replace(",", " "),
                f"{b.median():,.0f}".replace(",", " "),
                f"{real.mean():,.0f}".replace(",", " "),
                f"{real.median():,.0f}".replace(",", " "),
                num(real.median() / b.median(), 2),
            ]
        )
    header = "Objetivo & $\\tilde b$ média & $\\tilde b$ mediana & custo médio & custo mediano & mediana custo/$\\tilde b$ \\\\"
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", header, "\\midrule"]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Directory with one folder per experiment.")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    GENERATED.mkdir(exist_ok=True)

    frames = {k: read_union(args.input_dir, name) for k, name in EXPERIMENTS.items()}
    totals, common = component_totals(frames)
    relative = figure_components(totals, common)
    sums, maxima, share, ratio_f2 = figure_normalized(frames["A"])
    (GENERATED / "tab_btilde.tex").write_text(btilde_table(frames["A"]), encoding="utf-8")

    macros = {
        "nCommonBox": str(len(common)),
        "shareLambdaFTwo": num(share[0], 1) + "\\%",
        "shareLambdaFThree": num(share[1], 1) + "\\%",
        "shareLambdaFFour": num(share[2], 1) + "\\%",
        "shareLambdaFFive": num(share[3], 1) + "\\%",
        "ratioWorstFTwo": num(ratio_f2, 1),
        "sumFTwoMean": num(float(sums[:, 1].mean()), 1),
        "sumFThreeMean": num(float(sums[:, 2].mean()), 2),
        "sumFFourMean": num(float(sums[:, 3].mean()), 2),
        "sumFFiveMean": num(float(sums[:, 4].mean()), 2),
        "relFTwoCMedian": num(float(np.median(relative["f2"][1])), 1) + "\\%",
        "relFTwoCMean": num(float(np.mean(relative["f2"][1])), 1) + "\\%",
        "relFTwoBMedian": num(float(np.median(relative["f2"][0])), 1) + "\\%",
    }
    text = "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items())
    (GENERATED / "numbers_targets.tex").write_text(text, encoding="utf-8")
    paired_figures = HERE.parent / "pareado" / "figures"
    paired_figures.mkdir(exist_ok=True)
    for name in ("boxplot_componentes_relativo.png", "boxplot_normalizado.png"):
        shutil.copy(FIGURES / name, paired_figures / name)  # the paired report uses these two
    print(f"written to {FIGURES} and {GENERATED}")


if __name__ == "__main__":
    main()
