"""Livelli 2 & 3: Estrazione feature via SPARQL pre-reasoner (KB piatta) e post-reasoner.

Uso:
    python -m features.sparql_features
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace

BASE_DIR = Path(__file__).resolve().parent.parent
ONTOLOGY_DIR = BASE_DIR / "ontology"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_raw.owl"
MAT_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_materialized.owl"
PAIRS_PATH = PROCESSED_DIR / "ddi_pairs.csv"
DRUGS_PATH = PROCESSED_DIR / "drugs_metadata.json"

OUT_LEVEL2 = PROCESSED_DIR / "features_level2_sparql_flat.npz"
OUT_LEVEL3 = PROCESSED_DIR / "features_level3_sparql_reasoned.npz"

SAFERX_NS = "http://saferx.uniba.it/ontology/saferx.owl#"
SAFERX = Namespace(SAFERX_NS)


def _local_name(uri: object) -> str:
    s = str(uri)
    return s.rsplit("#", 1)[-1] if "#" in s else s.rsplit("/", 1)[-1]


def _extract_flat_maps(g: Graph) -> dict[str, dict[str, set[str]]]:
    """Estrae tramite query SPARQL i fatti espliciti (Livello 2 - no reasoner)."""
    enzymes: dict[str, set[str]] = defaultdict(set)
    targets: dict[str, set[str]] = defaultdict(set)
    atc_l4: dict[str, set[str]] = defaultdict(set)

    q_enz = """
    PREFIX sx: <http://saferx.uniba.it/ontology/saferx.owl#>
    SELECT ?d ?e WHERE {
        ?d a sx:Farmaco .
        { ?d sx:inibisce ?e } UNION { ?d sx:metabolizzatoDa ?e } UNION { ?d sx:induce ?e }
    }
    """
    for d, e in g.query(q_enz):
        enzymes[_local_name(d)].add(_local_name(e))

    q_tgt = """
    PREFIX sx: <http://saferx.uniba.it/ontology/saferx.owl#>
    SELECT ?d ?t WHERE {
        ?d a sx:Farmaco ;
           sx:haTarget ?t .
    }
    """
    for d, t in g.query(q_tgt):
        targets[_local_name(d)].add(_local_name(t))

    q_atc = """
    PREFIX sx: <http://saferx.uniba.it/ontology/saferx.owl#>
    SELECT ?d ?c WHERE {
        ?d a sx:Farmaco ;
           sx:appartieneAClasseATC ?c .
        ?c a sx:ClasseATC_L4 .
    }
    """
    for d, c in g.query(q_atc):
        atc_l4[_local_name(d)].add(_local_name(c))

    return {"enzymes": enzymes, "targets": targets, "atc_l4": atc_l4}


def _extract_reasoned_maps(g: Graph) -> dict[str, object]:
    """Estrae tramite query SPARQL le inferenze post-reasoner (Livello 3)."""
    accumulo_pairs: set[tuple[str, str]] = set()
    sinergia_pairs: set[tuple[str, str]] = set()
    drug_classes: dict[str, set[str]] = defaultdict(set)

    q_acc = """
    PREFIX sx: <http://saferx.uniba.it/ontology/saferx.owl#>
    SELECT ?d1 ?d2 WHERE {
        ?d1 sx:rischioAccumulo ?d2 .
        FILTER(?d1 != ?d2)
    }
    """
    for d1, d2 in g.query(q_acc):
        accumulo_pairs.add((_local_name(d1), _local_name(d2)))

    q_sin = """
    PREFIX sx: <http://saferx.uniba.it/ontology/saferx.owl#>
    SELECT ?d1 ?d2 WHERE {
        ?d1 sx:rischioSinergia ?d2 .
        FILTER(?d1 != ?d2)
    }
    """
    for d1, d2 in g.query(q_sin):
        a, b = _local_name(d1), _local_name(d2)
        sinergia_pairs.add((min(a, b), max(a, b)))

    defined_classes = [
        "InibitoreCYP3A4",
        "SubstratoCYP3A4",
        "InibitoreCYP2D6",
        "SubstratoCYP2D6",
        "InibitoreCYP2C9",
        "SubstratoCYP2C9",
        "FarmacoRischioCardiotossico",
        "FarmacoConTargetIonico",
    ]
    q_cls = """
    PREFIX sx: <http://saferx.uniba.it/ontology/saferx.owl#>
    SELECT ?d ?cls WHERE {
        ?d a ?cls .
        VALUES ?cls { %s }
    }
    """ % " ".join(f"sx:{c}" for c in defined_classes)

    for d, cls in g.query(q_cls):
        drug_classes[_local_name(d)].add(_local_name(cls))

    return {
        "accumulo_pairs": accumulo_pairs,
        "sinergia_pairs": sinergia_pairs,
        "drug_classes": drug_classes,
    }


def _atc_max_prefix_sim(codes1: list[str], codes2: list[str]) -> float:
    """Similarità semantica normalizzata [0, 1] nella gerarchia ATC a 5 livelli."""
    if not codes1 or not codes2:
        return 0.0
    # Lunghezze dei 5 livelli ATC: L1=1, L2=3, L3=4, L4=5, L5=7
    levels = [1, 3, 4, 5, 7]
    best = 0
    for c1 in codes1:
        for c2 in codes2:
            matched = 0
            for idx, ln in enumerate(levels, start=1):
                if len(c1) >= ln and len(c2) >= ln and c1[:ln] == c2[:ln]:
                    matched = idx
                else:
                    break
            if matched > best:
                best = matched
    return best / 5.0


def build_sparql_features(pairs_df: pd.DataFrame) -> None:
    """Genera e salva le matrici SPARQL per Livello 2 (flat) e Livello 3 (reasoned)."""
    drugs_meta = json.loads(DRUGS_PATH.read_text(encoding="utf-8"))
    atc_codes_map = {k: v.get("atc_codes", []) for k, v in drugs_meta.items()}

    print("[sparql_features] Caricamento ABox raw per Livello 2...")
    g_raw = Graph().parse(str(RAW_ABOX_PATH))
    flat = _extract_flat_maps(g_raw)

    print("[sparql_features] Caricamento ABox materializzata per Livello 3...")
    g_mat = Graph().parse(str(MAT_ABOX_PATH))
    reasoned = _extract_reasoned_maps(g_mat)

    n = len(pairs_df)
    X_l2 = np.zeros((n, 9), dtype=np.float32)
    X_l3_extra = np.zeros((n, 10), dtype=np.float32)
    y = pairs_df["label"].to_numpy(dtype=np.int32)

    enzymes = flat["enzymes"]
    targets = flat["targets"]
    atc_l4 = flat["atc_l4"]

    accumulo_pairs: set[tuple[str, str]] = reasoned["accumulo_pairs"]  # type: ignore[assignment]
    sinergia_pairs: set[tuple[str, str]] = reasoned["sinergia_pairs"]  # type: ignore[assignment]
    drug_classes: dict[str, set[str]] = reasoned["drug_classes"]  # type: ignore[assignment]

    for idx, (d1, d2) in enumerate(zip(pairs_df["drug_1"], pairs_df["drug_2"])):
        e1, e2 = enzymes[d1], enzymes[d2]
        t1, t2 = targets[d1], targets[d2]
        a1, a2 = atc_l4[d1], atc_l4[d2]

        shared_e = len(e1 & e2)
        shared_t = len(t1 & t2)
        shared_a = len(a1 & a2)

        X_l2[idx] = [
            shared_e,
            shared_t,
            shared_a,
            len(e1) + len(e2),
            abs(len(e1) - len(e2)),
            len(t1) + len(t2),
            abs(len(t1) - len(t2)),
            len(a1) + len(a2),
            1.0 if (shared_e + shared_t + shared_a) > 0 else 0.0,
        ]

        # Feature inferite dal reasoner (Livello 3)
        acc_12 = 1.0 if (d1, d2) in accumulo_pairs else 0.0
        acc_21 = 1.0 if (d2, d1) in accumulo_pairs else 0.0
        sin_12 = 1.0 if (min(d1, d2), max(d1, d2)) in sinergia_pairs else 0.0

        c1, c2 = drug_classes[d1], drug_classes[d2]
        both_cardio = float(
            "FarmacoRischioCardiotossico" in c1
            and "FarmacoRischioCardiotossico" in c2
        )
        any_cardio = float(
            "FarmacoRischioCardiotossico" in c1
            or "FarmacoRischioCardiotossico" in c2
        )
        both_ionic = float(
            "FarmacoConTargetIonico" in c1 and "FarmacoConTargetIonico" in c2
        )
        cyp3a4_conflict = float(
            ("InibitoreCYP3A4" in c1 and "SubstratoCYP3A4" in c2)
            or ("InibitoreCYP3A4" in c2 and "SubstratoCYP3A4" in c1)
        )
        cyp2d6_conflict = float(
            ("InibitoreCYP2D6" in c1 and "SubstratoCYP2D6" in c2)
            or ("InibitoreCYP2D6" in c2 and "SubstratoCYP2D6" in c1)
        )
        cyp2c9_conflict = float(
            ("InibitoreCYP2C9" in c1 and "SubstratoCYP2C9" in c2)
            or ("InibitoreCYP2C9" in c2 and "SubstratoCYP2C9" in c1)
        )
        atc_sem_sim = _atc_max_prefix_sim(
            atc_codes_map.get(d1, []), atc_codes_map.get(d2, [])
        )

        X_l3_extra[idx] = [
            float(acc_12 > 0 or acc_21 > 0),
            acc_12 + acc_21,
            sin_12,
            both_cardio,
            any_cardio,
            both_ionic,
            cyp3a4_conflict,
            cyp2d6_conflict,
            cyp2c9_conflict,
            atc_sem_sim,
        ]

    l2_names = [
        "flat_shared_enzymes",
        "flat_shared_targets",
        "flat_shared_atc_l4",
        "flat_sum_enzymes",
        "flat_diff_enzymes",
        "flat_sum_targets",
        "flat_diff_targets",
        "flat_sum_atc_l4",
        "flat_any_shared_fact",
    ]
    l3_names = l2_names + [
        "inferred_rischio_accumulo",
        "inferred_rischio_accumulo_count",
        "inferred_rischio_sinergia",
        "inferred_both_cardiotoxic",
        "inferred_any_cardiotoxic",
        "inferred_both_ionic_target",
        "inferred_cyp3a4_inhib_substr",
        "inferred_cyp2d6_inhib_substr",
        "inferred_cyp2c9_inhib_substr",
        "inferred_atc_semantic_sim",
    ]

    X_l3 = np.hstack([X_l2, X_l3_extra])

    np.savez_compressed(
        OUT_LEVEL2,
        X=X_l2,
        y=y,
        feature_names=np.array(l2_names, dtype=object),
    )
    np.savez_compressed(
        OUT_LEVEL3,
        X=X_l3,
        y=y,
        feature_names=np.array(l3_names, dtype=object),
    )
    print(f"[sparql_features] Salvato Livello 2 ({OUT_LEVEL2}): shape={X_l2.shape}")
    print(f"[sparql_features] Salvato Livello 3 ({OUT_LEVEL3}): shape={X_l3.shape}")


def main() -> None:
    pairs_df = pd.read_csv(PAIRS_PATH)
    build_sparql_features(pairs_df)


if __name__ == "__main__":
    main()
