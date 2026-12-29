"""Analisi qualitativa dei casi spiegabili dalla Knowledge Base e confronto errori L1 vs L3.

Uso:
    python -m experiments.explain_cases
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from owlready2 import World
from sklearn.ensemble import RandomForestClassifier

from experiments.nested_cv import (
    _generate_cold_drug_splits,
    load_ablation_datasets,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DRUGS_PATH = BASE_DIR / "data" / "processed" / "drugs_metadata.json"
MAT_ABOX_PATH = BASE_DIR / "ontology" / "saferx_abox_materialized.owl"
OUT_MD = BASE_DIR / "experiments" / "results" / "explainable_cases.md"


def extract_explainable_cases(max_cases: int = 8) -> list[dict[str, Any]]:
    """Trova coppie DDI positive in cold_drug dove L3 corregge L1 grazie alle inferenze KB."""
    pairs_df, datasets, y = load_ablation_datasets()
    drugs_meta = json.loads(DRUGS_PATH.read_text(encoding="utf-8"))

    X_l1 = datasets["L1_RDKit"]
    X_l3 = datasets["L3_RDKit_KB_Reasoned"]

    # Prendiamo la prima fold cold_drug (nessun farmaco di test visto in training)
    tr_idx, te_idx = _generate_cold_drug_splits(pairs_df, n_splits=5, seed=42)[0]

    rf_l1 = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)
    rf_l3 = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)
    rf_l1.fit(X_l1[tr_idx], y[tr_idx])
    rf_l3.fit(X_l3[tr_idx], y[tr_idx])

    p_l1 = rf_l1.predict_proba(X_l1[te_idx])[:, 1]
    p_l3 = rf_l3.predict_proba(X_l3[te_idx])[:, 1]

    # Carichiamo la KB materializzata per costruire la spiegazione semantica
    world = World()
    onto = world.get_ontology(str(MAT_ABOX_PATH)).load()

    candidates: list[tuple[float, int]] = []
    for local_i, global_i in enumerate(te_idx):
        if y[global_i] == 1 and p_l1[local_i] < 0.45 and p_l3[local_i] >= 0.55:
            gain = float(p_l3[local_i] - p_l1[local_i])
            candidates.append((gain, local_i))

    candidates.sort(reverse=True)
    cases: list[dict[str, Any]] = []

    for gain, local_i in candidates:
        global_i = te_idx[local_i]
        d1_id = str(pairs_df.iloc[global_i]["drug_1"])
        d2_id = str(pairs_df.iloc[global_i]["drug_2"])

        ind1 = onto[d1_id]
        ind2 = onto[d2_id]
        if ind1 is None or ind2 is None:
            continue

        reasons: list[str] = []
        if ind2 in ind1.rischioAccumulo or ind1 in ind2.rischioAccumulo:
            reasons.append("SWRL: rischioAccumulo (conflitto farmacocinetico inibitore-substrato)")
        if ind2 in ind1.rischioSinergia or ind1 in ind2.rischioSinergia:
            reasons.append("SWRL: rischioSinergia (target condiviso o stessa classe ATC L4)")

        shared_tgt = set(ind1.haTarget) & set(ind2.haTarget)
        if shared_tgt:
            tgt_names = [t.label[0] if t.label else t.name for t in list(shared_tgt)[:3]]
            reasons.append(f"Target proteici condivisi: {', '.join(tgt_names)}")

        shared_atc = set(ind1.appartieneAClasseATC) & set(ind2.appartieneAClasseATC)
        if shared_atc:
            reasons.append(f"Classi ATC condivise: {', '.join(a.name for a in list(shared_atc)[:3])}")

        c1 = {c.name for c in ind1.is_a if hasattr(c, "name")}
        c2 = {c.name for c in ind2.is_a if hasattr(c, "name")}
        if "FarmacoRischioCardiotossico" in c1 and "FarmacoRischioCardiotossico" in c2:
            reasons.append("Entrambi classificati come FarmacoRischioCardiotossico (CanaleHERG)")

        if not reasons:
            continue

        cases.append(
            {
                "drug_1": d1_id,
                "name_1": drugs_meta[d1_id]["name"],
                "drug_2": d2_id,
                "name_2": drugs_meta[d2_id]["name"],
                "prob_L1": round(float(p_l1[local_i]), 4),
                "prob_L3": round(float(p_l3[local_i]), 4),
                "gain": round(gain, 4),
                "kb_explanation": " | ".join(reasons),
            }
        )
        if len(cases) >= max_cases:
            break

    lines = [
        "# Casi Cold-Drug Spiegabili dalla Knowledge Base (L1 < 0.45 → L3 >= 0.55)\n",
        "| Farmaco 1 | Farmaco 2 | P(DDI) L1 (RDKit) | P(DDI) L3 (KB Ragionata) | Spiegazione Ontologica (OWL + SWRL) |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for c in cases:
        lines.append(
            f"| {c['name_1']} (`{c['drug_1']}`) | {c['name_2']} (`{c['drug_2']}`) | "
            f"{c['prob_L1']:.4f} | **{c['prob_L3']:.4f}** | {c['kb_explanation']} |"
        )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[explain_cases] Estratti {len(cases)} casi spiegabili in {OUT_MD}")
    for c in cases:
        print(
            f"  - {c['name_1']} + {c['name_2']}: L1={c['prob_L1']:.3f} -> L3={c['prob_L3']:.3f} "
            f"[{c['kb_explanation']}]"
        )
    return cases


if __name__ == "__main__":
    extract_explainable_cases()
