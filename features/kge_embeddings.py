"""Livello 4: Knowledge Graph Embeddings (PyKEEN TransE) su grafo raw vs materializzato.

Uso:
    python -m features.kge_embeddings --epochs 50 --dim 64
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from rdflib import Graph, URIRef

BASE_DIR = Path(__file__).resolve().parent.parent
ONTOLOGY_DIR = BASE_DIR / "ontology"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_raw.owl"
MAT_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_materialized.owl"
DRUGS_PATH = PROCESSED_DIR / "drugs_metadata.json"
PAIRS_PATH = PROCESSED_DIR / "ddi_pairs.csv"

OUT_KGE_RAW = PROCESSED_DIR / "features_level4_kge_raw.npz"
OUT_KGE_MAT = PROCESSED_DIR / "features_level4_kge_materialized.npz"

SAFERX_NS = "http://saferx.uniba.it/ontology/saferx.owl#"


def _local_name(uri: URIRef) -> str:
    s = str(uri)
    return s.rsplit("#", 1)[-1] if "#" in s else s.rsplit("/", 1)[-1]


def _extract_relational_triples(owl_path: Path) -> np.ndarray:
    """Estrae le triple relazionali (soggetto, predicato, oggetto) nel namespace SafeRx."""
    g = Graph().parse(str(owl_path))
    skip_preds = {"type", "subClassOf", "equivalentClass", "inverseOf", "domain", "range"}
    triples: list[tuple[str, str, str]] = []

    for s, p, o in g:
        if not (isinstance(s, URIRef) and isinstance(p, URIRef) and isinstance(o, URIRef)):
            continue
        if not (str(s).startswith(SAFERX_NS) and str(o).startswith(SAFERX_NS)):
            continue
        p_name = _local_name(p)
        if p_name in skip_preds:
            continue
        s_name = _local_name(s)
        o_name = _local_name(o)
        if s_name == o_name:
            continue
        triples.append((s_name, p_name, o_name))

    # Deduplica e ordina per riproducibilità
    unique_triples = sorted(set(triples))
    return np.array(unique_triples, dtype=str)


def _train_kge_and_build_matrix(
    owl_path: Path,
    pairs_df: pd.DataFrame,
    drug_ids: list[str],
    out_path: Path,
    dim: int = 64,
    epochs: int = 50,
    seed: int = 42,
) -> None:
    triples = _extract_relational_triples(owl_path)
    print(f"[kge_embeddings] {owl_path.name}: {len(triples)} triple relazionali estratte.")

    tf = TriplesFactory.from_labeled_triples(triples)
    result = pipeline(
        training=tf,
        testing=tf,
        model="TransE",
        model_kwargs={"embedding_dim": dim},
        training_kwargs={"num_epochs": epochs, "batch_size": 512},
        random_seed=seed,
        device="cpu",
    )

    entity_repr = result.model.entity_representations[0]
    all_emb = entity_repr(indices=None).detach().cpu().numpy()
    ent_to_id = tf.entity_to_id

    drug_emb: dict[str, np.ndarray] = {}
    for did in drug_ids:
        if did in ent_to_id:
            drug_emb[did] = all_emb[ent_to_id[did]].astype(np.float32)
        else:
            drug_emb[did] = np.zeros(dim, dtype=np.float32)

    n = len(pairs_df)
    X = np.zeros((n, 2 * dim + 1), dtype=np.float32)
    y = pairs_df["label"].to_numpy(dtype=np.int32)

    for idx, (d1, d2) in enumerate(zip(pairs_df["drug_1"], pairs_df["drug_2"])):
        e1 = drug_emb[d1]
        e2 = drug_emb[d2]
        # Hadamard product + differenza assoluta + cosine similarity
        X[idx, :dim] = e1 * e2
        X[idx, dim : 2 * dim] = np.abs(e1 - e2)
        denom = float(np.linalg.norm(e1) * np.linalg.norm(e2))
        X[idx, -1] = float(np.dot(e1, e2) / denom) if denom > 1e-8 else 0.0

    prefix = "kge_mat" if "materialized" in owl_path.name else "kge_raw"
    feature_names = (
        [f"{prefix}_hadamard_{i}" for i in range(dim)]
        + [f"{prefix}_absdiff_{i}" for i in range(dim)]
        + [f"{prefix}_cosine"]
    )
    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        feature_names=np.array(feature_names, dtype=object),
    )
    print(f"[kge_embeddings] Salvato {out_path}: shape={X.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Addestra KGE TransE su grafo raw e materializzato.")
    parser.add_argument("--dim", type=int, default=64, help="Dimensione embedding (default: 64).")
    parser.add_argument("--epochs", type=int, default=50, help="Epoche di training (default: 50).")
    parser.add_argument("--seed", type=int, default=42, help="Seed riproducibilità.")
    args = parser.parse_args()

    drugs_data = json.loads(DRUGS_PATH.read_text(encoding="utf-8"))
    drug_ids = sorted(drugs_data.keys())
    pairs_df = pd.read_csv(PAIRS_PATH)

    _train_kge_and_build_matrix(
        RAW_ABOX_PATH,
        pairs_df,
        drug_ids,
        OUT_KGE_RAW,
        dim=args.dim,
        epochs=args.epochs,
        seed=args.seed,
    )
    _train_kge_and_build_matrix(
        MAT_ABOX_PATH,
        pairs_df,
        drug_ids,
        OUT_KGE_MAT,
        dim=args.dim,
        epochs=args.epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
