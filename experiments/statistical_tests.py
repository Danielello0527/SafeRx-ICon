"""Aggregazione Media ± Dev. Standard e test di significatività statistica (Wilcoxon).

Uso:
    python -m experiments.statistical_tests
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import wilcoxon

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FOLDS_CSV = RESULTS_DIR / "nested_cv_folds.csv"
SUMMARY_CSV = RESULTS_DIR / "summary_table.csv"
SUMMARY_MD = RESULTS_DIR / "summary_table.md"
WILCOXON_CSV = RESULTS_DIR / "wilcoxon_tests.csv"


def generate_summary_and_tests(folds_path: Path = FOLDS_CSV) -> None:
    """Calcola tabelle Media ± Dev. Standard e test di Wilcoxon sui risultati delle fold."""
    if not folds_path.exists():
        raise FileNotFoundError(
            f"File {folds_path} non trovato. Esegui prima: python -m experiments.nested_cv"
        )

    df = pd.read_csv(folds_path)

    # 1. Tabella riassuntiva Media ± Dev. Standard
    agg = (
        df.groupby(["scenario", "level", "model"], sort=False)[
            ["roc_auc", "pr_auc", "f1_macro"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_rows: list[dict[str, Any]] = []
    for _, r in agg.iterrows():
        summary_rows.append(
            {
                "scenario": r[("scenario", "")],
                "level": r[("level", "")],
                "model": r[("model", "")],
                "roc_auc": f"{r[('roc_auc', 'mean')]:.4f} ± {r[('roc_auc', 'std')]:.4f}",
                "pr_auc": f"{r[('pr_auc', 'mean')]:.4f} ± {r[('pr_auc', 'std')]:.4f}",
                "f1_macro": f"{r[('f1_macro', 'mean')]:.4f} ± {r[('f1_macro', 'std')]:.4f}",
                "roc_auc_mean": round(float(r[("roc_auc", "mean")]), 6),
                "pr_auc_mean": round(float(r[("pr_auc", "mean")]), 6),
                "f1_macro_mean": round(float(r[("f1_macro", "mean")]), 6),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    md_cols = ["scenario", "level", "model", "roc_auc", "pr_auc", "f1_macro"]
    SUMMARY_MD.write_text(
        summary_df[md_cols].to_markdown(index=False), encoding="utf-8"
    )

    # 2. Test di Wilcoxon signed-rank appaiato sulle 5 fold esterne
    comparisons = [
        ("L3_RDKit_KB_Reasoned", "L1_RDKit"),
        ("L3_RDKit_KB_Reasoned", "L2_RDKit_KB_Flat"),
        ("L4b_RDKit_KGE_Materialized", "L1_RDKit"),
        ("L4b_RDKit_KGE_Materialized", "L4a_RDKit_KGE_Raw"),
    ]

    w_rows: list[dict[str, Any]] = []
    for scenario in df["scenario"].unique():
        for model in df["model"].unique():
            sub = df[(df["scenario"] == scenario) & (df["model"] == model)]
            for lvl_new, lvl_base in comparisons:
                s_new = sub[sub["level"] == lvl_new].sort_values("fold")
                s_base = sub[sub["level"] == lvl_base].sort_values("fold")
                if len(s_new) != len(s_base) or len(s_new) < 2:
                    continue
                for metric in ["roc_auc", "pr_auc", "f1_macro"]:
                    diff = s_new[metric].to_numpy() - s_base[metric].to_numpy()
                    if (diff == 0).all():
                        stat, p_val = 0.0, 1.0
                    else:
                        stat, p_val = wilcoxon(
                            s_new[metric].to_numpy(),
                            s_base[metric].to_numpy(),
                            alternative="greater",
                        )
                    w_rows.append(
                        {
                            "scenario": scenario,
                            "model": model,
                            "metric": metric,
                            "comparison": f"{lvl_new} > {lvl_base}",
                            "mean_diff": round(float(diff.mean()), 5),
                            "wilcoxon_stat": float(stat),
                            "p_value": round(float(p_val), 5),
                            "significant_0.05": bool(p_val < 0.05),
                        }
                    )

    w_df = pd.DataFrame(w_rows)
    w_df.to_csv(WILCOXON_CSV, index=False)

    print("=== TABELLA RIASSUNTIVA (Media ± Dev. Std) ===")
    print(summary_df[md_cols].to_string(index=False))
    print(f"\n[statistical_tests] Salvati {SUMMARY_CSV}, {SUMMARY_MD}, {WILCOXON_CSV}")


if __name__ == "__main__":
    generate_summary_and_tests()
