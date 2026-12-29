"""Livello 1: Estrazione feature chimico-strutturali (Morgan Fingerprints con RDKit).

Uso:
    python -m features.baseline_rdkit
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
DRUGS_PATH = PROCESSED_DIR / "drugs_metadata.json"
PAIRS_PATH = PROCESSED_DIR / "ddi_pairs.csv"
OUT_PATH = PROCESSED_DIR / "features_level1_rdkit.npz"


def compute_morgan_fingerprints(
    drugs_data: dict[str, dict[str, Any]],
    radius: int = 2,
    fp_size: int = 128,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Calcola i Morgan Fingerprint binari e gli oggetti ExplicitBitVect per ogni farmaco."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    arr_map: dict[str, np.ndarray] = {}
    bv_map: dict[str, Any] = {}

    for drug_id, info in drugs_data.items():
        smiles = info.get("smiles", "")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            arr = np.zeros(fp_size, dtype=np.float32)
            bv = None
        else:
            bv = gen.GetFingerprint(mol)
            arr = np.zeros((fp_size,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(bv, arr)
        arr_map[drug_id] = arr
        bv_map[drug_id] = bv

    return arr_map, bv_map


def build_level1_matrix(
    pairs_df: pd.DataFrame,
    drugs_data: dict[str, dict[str, Any]],
    radius: int = 2,
    fp_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Costruisce la matrice X (n_pairs, 2*fp_size + 1) e il vettore y."""
    arr_map, bv_map = compute_morgan_fingerprints(
        drugs_data, radius=radius, fp_size=fp_size
    )

    n = len(pairs_df)
    X = np.zeros((n, 2 * fp_size + 1), dtype=np.float32)
    y = pairs_df["label"].to_numpy(dtype=np.int32)

    for idx, (d1, d2) in enumerate(zip(pairs_df["drug_1"], pairs_df["drug_2"])):
        fp1 = arr_map[d1]
        fp2 = arr_map[d2]
        # Combinazione simmetrica: somma bit-wise, differenza assoluta e Tanimoto
        X[idx, :fp_size] = fp1 + fp2
        X[idx, fp_size : 2 * fp_size] = np.abs(fp1 - fp2)
        bv1, bv2 = bv_map[d1], bv_map[d2]
        sim = (
            DataStructs.TanimotoSimilarity(bv1, bv2)
            if bv1 is not None and bv2 is not None
            else 0.0
        )
        X[idx, -1] = sim

    feature_names = (
        [f"morgan_sum_{i}" for i in range(fp_size)]
        + [f"morgan_absdiff_{i}" for i in range(fp_size)]
        + ["tanimoto_similarity"]
    )
    return X, y, feature_names


def main() -> None:
    drugs_data = json.loads(DRUGS_PATH.read_text(encoding="utf-8"))
    pairs_df = pd.read_csv(PAIRS_PATH)

    X, y, feature_names = build_level1_matrix(pairs_df, drugs_data)
    np.savez_compressed(
        OUT_PATH,
        X=X,
        y=y,
        feature_names=np.array(feature_names, dtype=object),
    )
    print(
        f"[baseline_rdkit] Salvato {OUT_PATH}: shape={X.shape}, "
        f"positivi={int((y == 1).sum())}, negativi={int((y == 0).sum())}"
    )


if __name__ == "__main__":
    main()
