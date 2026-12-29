"""Pipeline Nested Cross-Validation (Warm-start e Cold-drug) per SafeRx.

Uso:
    python -m experiments.nested_cv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold, ParameterGrid, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
PAIRS_PATH = PROCESSED_DIR / "ddi_pairs.csv"


def load_ablation_datasets() -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Carica le matrici dei 4 livelli e compone le configurazioni dell'ablation study."""
    pairs_df = pd.read_csv(PAIRS_PATH)
    l1 = np.load(PROCESSED_DIR / "features_level1_rdkit.npz")
    l2 = np.load(PROCESSED_DIR / "features_level2_sparql_flat.npz")
    l3 = np.load(PROCESSED_DIR / "features_level3_sparql_reasoned.npz")
    l4_raw = np.load(PROCESSED_DIR / "features_level4_kge_raw.npz")
    l4_mat = np.load(PROCESSED_DIR / "features_level4_kge_materialized.npz")

    X_l1 = l1["X"]
    y = l1["y"]

    datasets = {
        "L1_RDKit": X_l1,
        "L2_RDKit_KB_Flat": np.hstack([X_l1, l2["X"]]),
        "L3_RDKit_KB_Reasoned": np.hstack([X_l1, l3["X"]]),
        "L4a_RDKit_KGE_Raw": np.hstack([X_l1, l4_raw["X"]]),
        "L4b_RDKit_KGE_Materialized": np.hstack([X_l1, l4_mat["X"]]),
    }
    return pairs_df, datasets, y


def get_models_and_grids(seed: int = 42) -> dict[str, tuple[Any, list[dict[str, Any]]]]:
    """Restituisce i 4 modelli supervisionati e le griglie compatte per l'inner CV."""
    models = {
        "RandomForest": (
            RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
            list(ParameterGrid({"max_depth": [12, None]})),
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=seed,
                n_jobs=-1,
                eval_metric="logloss",
                tree_method="hist",
            ),
            list(ParameterGrid({"max_depth": [4, 6]})),
        ),
        "SVM": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(random_state=seed, max_iter=2000, dual="auto"),
                            cv=3,
                        ),
                    ),
                ]
            ),
            list(ParameterGrid({"clf__estimator__C": [0.1, 1.0]})),
        ),
        "MLP": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(64,),
                            max_iter=60,
                            batch_size=512,
                            tol=1e-3,
                            early_stopping=True,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            list(ParameterGrid({"clf__alpha": [1e-4, 1e-3]})),
        ),
    }
    return models


def _generate_warm_splits(
    y: np.ndarray, n_outer: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def _generate_cold_drug_splits(
    pairs_df: pd.DataFrame, n_splits: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split cold-drug: nessun farmaco di test compare nel training set."""
    drugs = np.array(sorted(set(pairs_df["drug_1"]) | set(pairs_df["drug_2"])))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    d1_arr = pairs_df["drug_1"].to_numpy()
    d2_arr = pairs_df["drug_2"].to_numpy()

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for _, test_drug_idx in kf.split(drugs):
        test_drugs = set(drugs[test_drug_idx])
        in_d1 = np.isin(d1_arr, list(test_drugs))
        in_d2 = np.isin(d2_arr, list(test_drugs))
        test_mask = in_d1 & in_d2
        train_mask = (~in_d1) & (~in_d2)
        splits.append((np.where(train_mask)[0], np.where(test_mask)[0]))
    return splits


def _inner_splits(
    scenario: str,
    pairs_sub: pd.DataFrame,
    y_sub: np.ndarray,
    n_inner: int = 3,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if scenario == "warm_start":
        skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(len(y_sub)), y_sub))
    return _generate_cold_drug_splits(pairs_sub, n_splits=n_inner, seed=seed)


def _select_best_params(
    base_estimator: Any,
    param_grid: list[dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    inner_cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Seleziona gli iperparametri migliori massimizzando la ROC-AUC media interna."""
    if len(param_grid) == 1:
        return param_grid[0]

    best_score = -1.0
    best_params = param_grid[0]

    for params in param_grid:
        scores: list[float] = []
        for in_tr, in_val in inner_cv_splits:
            if len(np.unique(y_train[in_val])) < 2:
                continue
            est = clone(base_estimator)
            est.set_params(**params)
            est.fit(X_train[in_tr], y_train[in_tr])
            prob = est.predict_proba(X_train[in_val])[:, 1]
            scores.append(roc_auc_score(y_train[in_val], prob))
        mean_score = float(np.mean(scores)) if scores else -1.0
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params


def run_nested_cv(
    scenarios: list[str] | None = None,
    n_outer: int = 5,
    n_inner: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Esegue la Nested CV completa su tutti i livelli, modelli e scenari."""
    if scenarios is None:
        scenarios = ["warm_start", "cold_drug"]

    pairs_df, datasets, y = load_ablation_datasets()
    models_cfg = get_models_and_grids(seed=seed)

    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for scenario in scenarios:
        outer_splits = (
            _generate_warm_splits(y, n_outer=n_outer, seed=seed)
            if scenario == "warm_start"
            else _generate_cold_drug_splits(pairs_df, n_splits=n_outer, seed=seed)
        )
        print(f"\n[nested_cv] === Scenario: {scenario} ({n_outer}-fold outer) ===")

        for level_name, X in datasets.items():
            for model_name, (base_est, param_grid) in models_cfg.items():
                fold_aucs: list[float] = []
                for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
                    X_tr, y_tr = X[tr_idx], y[tr_idx]
                    X_te, y_te = X[te_idx], y[te_idx]

                    inner_cv = _inner_splits(
                        scenario,
                        pairs_df.iloc[tr_idx].reset_index(drop=True),
                        y_tr,
                        n_inner=n_inner,
                        seed=seed + fold_idx,
                    )
                    best_params = _select_best_params(
                        base_est, param_grid, X_tr, y_tr, inner_cv
                    )

                    final_est = clone(base_est)
                    final_est.set_params(**best_params)
                    final_est.fit(X_tr, y_tr)

                    y_prob = final_est.predict_proba(X_te)[:, 1]
                    y_pred = (y_prob >= 0.5).astype(int)

                    roc_auc = float(roc_auc_score(y_te, y_prob))
                    pr_auc = float(average_precision_score(y_te, y_prob))
                    f1_mac = float(f1_score(y_te, y_pred, average="macro"))

                    fold_aucs.append(roc_auc)
                    rows.append(
                        {
                            "scenario": scenario,
                            "level": level_name,
                            "model": model_name,
                            "fold": fold_idx,
                            "n_train": len(tr_idx),
                            "n_test": len(te_idx),
                            "roc_auc": roc_auc,
                            "pr_auc": pr_auc,
                            "f1_macro": f1_mac,
                            "best_params": str(best_params),
                        }
                    )

                print(
                    f"  {level_name:26s} | {model_name:12s} | "
                    f"ROC-AUC = {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}",
                    flush=True,
                )

    df_results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "nested_cv_folds.csv"
    df_results.to_csv(out_csv, index=False)
    print(
        f"\n[nested_cv] Completato in {time.perf_counter() - t_start:.1f}s. "
        f"Risultati salvati in {out_csv}"
    )
    return df_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Esegue Nested CV per SafeRx.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["warm_start", "cold_drug"],
        choices=["warm_start", "cold_drug"],
        help="Scenari di valutazione da eseguire.",
    )
    parser.add_argument("--n-outer", type=int, default=5)
    parser.add_argument("--n-inner", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_nested_cv(
        scenarios=args.scenarios,
        n_outer=args.n_outer,
        n_inner=args.n_inner,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
