import ast
from pathlib import Path
import pandas as pd
from typing import Any
from constants import FILE

EXCLUDED_WEIGHTS = [
    "[1, 0, 0, 0, 0]",
    "[0, 1, 0, 0, 0]",
    "[0, 0, 1, 0, 0]",
    "[0, 0, 0, 1, 0]",
    "[0, 0, 0, 0, 1]",
]

# Position gives the number: the first vector is $w_{1}$. This is the mapping of the
# weight table in the paper; append new vectors at the end so no label changes.
LABELLED_WEIGHTS = [
    (0.3, 0.3, 0.1, 0.2, 0.1),
    (0.25, 0.25, 0.25, 0.125, 0.125),
    (0.3, 0.3, 0.1, 0.1, 0.2),
    (0.2, 0.5, 0.1, 0.1, 0.1),
    (0.35, 0.35, 0.1, 0.1, 0.1),
    (0.2, 0.2, 0.2, 0.2, 0.2),
]


def weight_label(weight: str) -> str:
    """Label of a weight vector as stored in the results, e.g. ``"[0.2, 0.5, ...]"``.

    A vector outside ``LABELLED_WEIGHTS`` is labelled with its own values, so it
    never takes the number of another one.
    """
    # Rounded because older results carry float noise (0.30000000000000004).
    vector = tuple(round(float(value), 6) for value in ast.literal_eval(weight))
    if vector in LABELLED_WEIGHTS:
        return rf"$w_{{{LABELLED_WEIGHTS.index(vector) + 1}}}$"
    return "$(" + ", ".join(f"{value:g}" for value in vector) + ")$"


def read_results_df() -> pd.DataFrame:
    path = Path().absolute() / "out" / FILE
    df = pd.read_excel(path, engine="openpyxl")
    df = df[~df["weight"].isin(EXCLUDED_WEIGHTS)].copy()
    df = df[~df["instancia"].isna()].copy()
    try:
        df["instancia"] = df["instancia"].astype(int)
    except Exception:
        pass
    
    #TODO: Remover de ter todos os resultados completos.
    df = df.query("clientes <= 20")

    df["weight_label"] = df["weight"].map(weight_label)

    # compute relative deviations for FOBs when source columns exist
    for i in range(1, 6):
        p_col = f"p{i}"
        target_col = f"f{i}_target"
        out_col = f"desv_rel_targ_{i}"
        if p_col in df.columns and target_col in df.columns:
            # avoid division by zero
            df[out_col] = df[p_col] / df[target_col].replace({0: pd.NA})

    # compute f_sum_t if not present
    if "f_sum_t" not in df.columns:
        f_cols = [c for c in ["f1", "f2", "f3", "f4", "f5"] if c in df.columns]
        if f_cols:
            df["f_sum_t"] = df[f_cols].sum(axis=1)

    return df
