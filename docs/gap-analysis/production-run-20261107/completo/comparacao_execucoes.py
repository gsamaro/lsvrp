#!/usr/bin/env python3
"""Tabelas que comparam a execução mais recente com as duas anteriores e explicam o que mudou.

Lê os ``*-union_results.xlsx`` da execução mais recente (``--input-dir``), recebe os resumos
das duas anteriores de ``../runs_anteriores.json`` e escreve em ``generated/``:

* ``tab_execucoes.tex``  indicadores das três execuções lado a lado;
* ``tab_mecanismo.tex``  o que mudou nos targets (antigos contra novos);
* ``numbers_comparacao.tex``  macros usadas no texto.

``--old-targets`` (opcional) é o ``targets.xlsx`` antigo (hash 24a71d36...); com ele a parte
"antigos" da tabela de mecanismo é recalculada em vez de lida do JSON.

Uso, a partir da raiz do repositório::

    poetry run python docs/gap-analysis/production-run-20261107/completo/comparacao_execucoes.py \
        --input-dir /Users/gabamaro/repos/lsvrp/out
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    EXPERIMENTS,
    fo_composition,
    bootstrap_mean_ci,
    load_stages,
    load_union,
    num,
)
from targets_boxplots import normalized_deviations, read_union  # noqa: E402

GENERATED = HERE / "generated"


def thousands(value):
    return f"{value:,.0f}".replace(",", " ")


def gap_stats(series):
    values = np.asarray(series.dropna(), float) * 100
    return {
        "n": int(len(values)),
        "media": float(values.mean()),
        "mediana": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
        "le5": float(100 * (values <= 5).mean()),
        "le10": float(100 * (values <= 10).mean()),
        "le20": float(100 * (values <= 20).mean()),
    }


def paired(first, second, common):
    d = ((first.loc[common, "FO"] - second.loc[common, "FO"]) / second.loc[common, "FO"]).values * 100
    low, high = bootstrap_mean_ci(d)
    return {"media": float(d.mean()), "ic": [low, high]}


def restricted_gap(input_dir, name):
    """Median own gap (in %) of the ``restricted`` stage of a matheuristic experiment."""
    import glob
    import os

    values = []
    for path in glob.glob(os.path.join(input_dir, name, "DATA_PRP_20C", "*", "matheuristic", "*.stages.parquet")):
        stages = pd.read_parquet(path).set_index("stage")
        if "restricted" in stages.index:
            values.append(float(stages.loc["restricted", "gap"]))
    return float(100 * np.median(values))


def latest_summary(input_dir):
    data = {key: load_union(input_dir, name)[0] for key, name in EXPERIMENTS.items()}
    common = data["A"].index.intersection(data["B"].index).intersection(data["C"].index)
    frame_a = read_union(input_dir, EXPERIMENTS["A"])
    stages = load_stages(input_dir)
    sums, maxima, owner = normalized_deviations(frame_a)
    others = np.maximum(maxima[:, [2, 3, 4]].max(axis=1), 1e-9)
    unique = frame_a.drop_duplicates(["file", "time"])
    rejected = {
        "A": int(data["A"].gap.isna().sum()),
        "B": int((~stages["mip_selected"]).sum()),
        "C_faltantes": 900 - len(data["C"]),
    }
    gain = (stages["restricted_fo"] - stages["mip_fo"]) / stages["restricted_fo"]
    shares = {k: fo_composition(read_union(input_dir, name), False) for k, name in EXPERIMENTS.items()}
    fo = {k: read_union(input_dir, name).groupby("task_key").FO.first() for k, name in EXPERIMENTS.items()}
    both = fo["A"].index.intersection(fo["C"].index)
    excess = {
        j: float((shares["C"].loc[both, f"total_{j}"] * fo["C"].loc[both] - shares["A"].loc[both, f"total_{j}"] * fo["A"].loc[both]).mean())
        for j in range(2, 6)
    }
    first4_target = unique[unique.time <= 3].groupby("file")["f2_target"].sum() / unique.groupby("file")["f2_target"].sum()
    total = frame_a.groupby("task_key")["f2"].sum()
    first4_real = frame_a[frame_a.time <= 3].groupby("task_key")["f2"].sum() / total
    return {
        "gap_A": gap_stats(data["A"].gap),
        "gap_B_mip": gap_stats(stages["mip_gap"]),
        "rejeicoes": rejected,
        "fo_media": {k: float(v.FO.mean()) for k, v in data.items()},
        "A_contra_B": paired(data["A"], data["B"], common),
        "A_contra_C": paired(data["A"], data["C"], common),
        "lambda_f2_pct": float(100 * (owner == 1).mean()),
        "soma_desvio_f2": float(sums[:, 1].mean()),
        "razao_pior_f2_outros": float(np.median(maxima[:, 1] / others)),
        "razao_custo_alvo_f2": float(frame_a["f2"].median() / unique["new_f2_target"].median()),
        "f2_na_fo_pct": float(100 * shares["A"]["total_2"].mean()),
        "excesso_C_de_f2_pct": float(100 * excess[2] / sum(excess.values())),
        "gap_restrito_B_pct": restricted_gap(input_dir, EXPERIMENTS["B"]),
        "gap_restrito_C_pct": restricted_gap(input_dir, EXPERIMENTS["C"]),
        "ganho_mip_mediana_pct": float(100 * gain.median()),
        "tempo_mediano_A_min": float(data["A"].solver_time.median() / 60),
        "alvos": {
            "soma_f2_horizonte_media": float(unique.groupby("file")["f2_target"].sum().mean()),
            "f2_primeiros_4_periodos_pct": float(100 * first4_target.mean()),
            "media_por_periodo": {f"f{j}": float(unique[f"f{j}_target"].mean()) for j in range(1, 6)},
            "f2_real_primeiros_4_periodos_pct": float(100 * first4_real.mean()),
            "f2_real_medio_tarefa": float(total.mean()),
        },
    }


def cell(value, kind):
    if value is None:
        return "n/d"
    if kind == "pct":
        return num(value, 1) + "\\%"
    if kind == "pct2":
        return num(value, 2) + "\\%"
    if kind == "int":
        return str(int(value))
    return num(value, 1)


def interval(entry):
    low, high = entry["ic"]
    return f"{num(entry['media'], 2)}\\% [{num(low, 2)}; {num(high, 2)}]"


def metrics_table(runs):
    r1, r2, r3 = runs
    rows = [
        ("Período", [r["periodo"] for r in runs]),
        ("Commit", [f"\\texttt{{{r['commit']}}}" for r in runs]),
        ("Targets", [r["targets"] for r in runs]),
        ("Restrição de primeira necessidade", ["não", "sim", "sim"]),
        ("Gap A: mediana", [cell(r["gap_A"]["mediana"], "pct") for r in runs]),
        ("Gap A: média", [cell(r["gap_A"]["media"], "pct") for r in runs]),
        ("Gap A: P90", [cell(r["gap_A"]["p90"], "pct") for r in runs]),
        ("Gap A: máximo", [cell(r["gap_A"]["max"], "pct") for r in runs]),
        ("Gap A $\\le 5\\%$ / $\\le 20\\%$ das tarefas", [f"{r['gap_A']['le5']:.0f}\\% / {r['gap_A']['le20']:.0f}\\%" for r in runs]),
        ("Gap B (MIP, 900 tarefas): mediana", [cell(r["gap_B_mip"]["mediana"], "pct") for r in runs]),
        ("Gap B (MIP, 900 tarefas): média", [cell(r["gap_B_mip"]["media"], "pct") for r in runs]),
        ("$\\lambda$ vem de f2 (\\% das tarefas)", [cell(r["lambda_f2_pct"], "pct") for r in runs]),
        ("Soma ponderada dos desvios de f2", [cell(r["soma_desvio_f2"], "num") for r in runs]),
        ("Pior desvio de f2 / maior dos outros (mediana)", [cell(r["razao_pior_f2_outros"], "num") for r in runs]),
        ("Custo real de f2 / target (mediana)", [cell(r["razao_custo_alvo_f2"], "num") for r in runs]),
        ("f2 na FO de A (\\% do valor)", [cell(r["f2_na_fo_pct"], "pct") for r in runs]),
        ("Excesso de FO de C sobre A vindo de f2", [cell(r["excesso_C_de_f2_pct"], "pct") for r in runs]),
        ("Gap próprio do estágio restrito: B (180 s) / C (3600 s)", [("n/d" if r["gap_restrito_B_pct"] is None else num(r['gap_restrito_B_pct'], 1) + "\\% / " + num(r['gap_restrito_C_pct'], 1) + "\\%") for r in runs]),
        ("Rejeições do MIP: A / B", [f"{r['rejeicoes']['A']} / {r['rejeicoes']['B']}" for r in runs]),
        ("Tarefas faltando em C", [str(r["rejeicoes"]["C_faltantes"]) for r in runs]),
        ("Melhora do MIP sobre o estágio restrito (mediana)", [cell(r["ganho_mip_mediana_pct"], "pct") for r in runs]),
        ("A contra B: diferença média da FO", [interval(r["A_contra_B"]) for r in runs]),
        ("A contra C: diferença média da FO", [interval(r["A_contra_C"]) for r in runs]),
        ("Tempo mediano de A (min)", [cell(r["tempo_mediano_A_min"], "num") for r in runs]),
    ]
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Indicador & Run 1 & Run 2 & Run 3 \\\\", "\\midrule"]
    lines += [f"{name} & " + " & ".join(values) + " \\\\" for name, values in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def mechanism_table(old, new):
    names = {"f1": "f1 (produção)", "f2": "f2 (setup)", "f3": "f3 (estoque)", "f4": "f4 (transp. fixo)", "f5": "f5 (transp. variável)"}
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Target médio por período & Antigo & Novo & Novo / antigo \\\\",
        "\\midrule",
    ]
    for key, label in names.items():
        o, n = old["media_por_periodo"][key], new["media_por_periodo"][key]
        lines.append(f"{label} & {thousands(o)} & {thousands(n)} & {num(n / o, 2)} \\\\")
    lines += [
        "\\midrule",
        f"Soma de f2 no horizonte (média por instância) & {thousands(old['soma_f2_horizonte_media'])} & {thousands(new['soma_f2_horizonte_media'])} & {num(new['soma_f2_horizonte_media'] / old['soma_f2_horizonte_media'], 2)} \\\\",
        f"f2: parcela do target nos 4 primeiros períodos & {old['f2_primeiros_4_periodos_pct']:.0f}\\% & {new['f2_primeiros_4_periodos_pct']:.0f}\\% & -- \\\\",
        f"f2: parcela do custo real nos 4 primeiros períodos & {old['f2_real_primeiros_4_periodos_pct_R1']:.0f}\\% & {new['f2_real_primeiros_4_periodos_pct']:.0f}\\% & -- \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--old-targets", default=None)
    args = parser.parse_args()
    GENERATED.mkdir(exist_ok=True)
    previous = json.loads((HERE.parent / "runs_anteriores.json").read_text(encoding="utf-8"))
    latest = {"periodo": "14/11 a 15/11", "targets": "novos (com restrição)", "commit": "489f4d", **latest_summary(args.input_dir)}
    runs = [previous["R1"], previous["R2"], latest]
    old_targets = previous["alvos_antigos"]
    if args.old_targets:
        old = pd.read_excel(args.old_targets)
        old = old[old.file.str.contains("DATA_PRP_20C")]
        first4 = old[old.time <= 3].groupby("file")["f2_target"].sum() / old.groupby("file")["f2_target"].sum()
        old_targets = {
            **old_targets,
            "soma_f2_horizonte_media": float(old.groupby("file")["f2_target"].sum().mean()),
            "f2_primeiros_4_periodos_pct": float(100 * first4.mean()),
            "media_por_periodo": {f"f{j}": float(old[f"f{j}_target"].mean()) for j in range(1, 6)},
        }
    (GENERATED / "tab_execucoes.tex").write_text(metrics_table(runs), encoding="utf-8")
    (GENERATED / "tab_mecanismo.tex").write_text(mechanism_table(old_targets, latest["alvos"]), encoding="utf-8")
    macros = {
        "gapMedianNew": num(latest["gap_A"]["mediana"], 1) + "\\%",
        "gapMeanNew": num(latest["gap_A"]["media"], 1) + "\\%",
        "gapPNinetyNew": num(latest["gap_A"]["p90"], 1) + "\\%",
        "gapMaxNew": num(latest["gap_A"]["max"], 1) + "\\%",
        "gapLeFiveNew": f"{latest['gap_A']['le5']:.0f}\\%",
        "gapLeTenNew": f"{latest['gap_A']['le10']:.0f}\\%",
        "gapLeTwentyNew": f"{latest['gap_A']['le20']:.0f}\\%",
        "gapBMedianNew": num(latest["gap_B_mip"]["mediana"], 1) + "\\%",
        "gapBMeanNew": num(latest["gap_B_mip"]["media"], 1) + "\\%",
        "gainMipMedianNew": num(latest["ganho_mip_mediana_pct"], 1) + "\\%",
        "diffACMeanNew": num(latest["A_contra_C"]["media"], 1) + "\\%",
        "diffABMeanNew": num(latest["A_contra_B"]["media"], 2) + "\\%",
        "fTwoShareFoNew": num(latest["f2_na_fo_pct"], 1) + "\\%",
        "excessCFromFTwoNew": num(latest["excesso_C_de_f2_pct"], 1) + "\\%",
        "restrictedGapBNew": num(latest["gap_restrito_B_pct"], 1) + "\\%",
        "restrictedGapCNew": num(latest["gap_restrito_C_pct"], 1) + "\\%",
        "ratioWorstNew": num(latest["razao_pior_f2_outros"], 1),
        "ratioCostTargetNew": num(latest["razao_custo_alvo_f2"], 2),
        "fTwoTargetSumRatio": num(latest["alvos"]["soma_f2_horizonte_media"] / old_targets["soma_f2_horizonte_media"], 2),
    }
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (GENERATED / "numbers_comparacao.tex").write_text(text, encoding="utf-8")
    paired_dir = HERE.parent / "pareado" / "generated"
    paired_dir.mkdir(exist_ok=True)
    for name in ("tab_execucoes.tex", "tab_mecanismo.tex", "numbers_comparacao.tex"):
        shutil.copy(GENERATED / name, paired_dir / name)  # the paired report quotes the same tables
    print(f"written to {GENERATED} and {paired_dir}")


if __name__ == "__main__":
    main()
