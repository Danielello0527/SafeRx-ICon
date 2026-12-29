"""Analisi della complessità della Knowledge Base SafeRx e delle inferenze prodotte.

Uso:
    python -m ontology.kb_metrics
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from owlready2 import World
from rdflib import Graph

ONTOLOGY_DIR = Path(__file__).resolve().parent
TBOX_PATH = ONTOLOGY_DIR / "saferx_tbox.owl"
RAW_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_raw.owl"
MAT_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_materialized.owl"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "experiments" / "results"
REASONING_STATS_PATH = RESULTS_DIR / "reasoning_stats.json"
KB_METRICS_PATH = RESULTS_DIR / "kb_metrics.json"


def compute_kb_metrics() -> dict[str, Any]:
    """Calcola metriche strutturali TBox/ABox, triple pre/post reasoner e inferenze."""
    if not RAW_ABOX_PATH.exists() or not MAT_ABOX_PATH.exists():
        raise FileNotFoundError(
            "ABox non trovate. Esegui prima: python -m ontology.build_kb"
        )

    # 1. Conteggi RDF pre e post materializzazione con RDFLib
    g_tbox = Graph().parse(str(TBOX_PATH))
    g_raw = Graph().parse(str(RAW_ABOX_PATH))
    g_mat = Graph().parse(str(MAT_ABOX_PATH))

    # 2. Analisi OWL con Owlready2 sulla KB materializzata
    world = World()
    onto = world.get_ontology(str(MAT_ABOX_PATH)).load()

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
    defined_counts: dict[str, int] = {}
    for cname in defined_classes:
        cls = onto[cname]
        defined_counts[cname] = len(cls.instances()) if cls else 0

    # Conteggio triple inferite dalle regole SWRL
    n_accumulo = sum(len(d.rischioAccumulo) for d in onto.Farmaco.instances())
    n_sinergia = sum(len(d.rischioSinergia) for d in onto.Farmaco.instances())

    reasoning_stats = {}
    if REASONING_STATS_PATH.exists():
        reasoning_stats = json.loads(REASONING_STATS_PATH.read_text(encoding="utf-8"))

    metrics: dict[str, Any] = {
        "dl_expressivity": "ALCHI + SWRL (OWL 2 DL: gerarchie di classi e proprietà, inverse, simmetriche, restrizioni esistenziali, disgiunzioni)",
        "tbox": {
            "n_classes": len(list(onto.classes())),
            "n_object_properties": len(list(onto.object_properties())),
            "n_swrl_rules": len(list(onto.rules())),
            "n_tbox_rdf_triples": len(g_tbox),
        },
        "abox": {
            "n_individuals_total": len(list(onto.individuals())),
            "n_drugs": len(onto.Farmaco.instances()),
            "n_enzymes": len(onto.Enzima.instances()),
            "n_targets": len(onto.TargetProteico.instances()),
            "n_atc_nodes": len(onto.ClasseATC.instances()),
            "n_raw_rdf_triples": len(g_raw),
            "n_materialized_rdf_triples": len(g_mat),
            "n_inferred_rdf_triples": len(g_mat) - len(g_raw),
        },
        "inferences": {
            "defined_class_instances": defined_counts,
            "swrl_rischioAccumulo_edges": n_accumulo,
            "swrl_rischioSinergia_edges": n_sinergia,
        },
        "reasoning": reasoning_stats,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    KB_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== METRICHE KNOWLEDGE BASE SAFERX ===")
    print(f"Espressività DL: {metrics['dl_expressivity']}")
    print(
        f"TBox: {metrics['tbox']['n_classes']} classi, "
        f"{metrics['tbox']['n_object_properties']} ObjectProperties, "
        f"{metrics['tbox']['n_swrl_rules']} regole SWRL"
    )
    print(
        f"ABox: {metrics['abox']['n_individuals_total']} individui "
        f"({metrics['abox']['n_drugs']} farmaci, {metrics['abox']['n_enzymes']} enzimi, "
        f"{metrics['abox']['n_targets']} target, {metrics['abox']['n_atc_nodes']} nodi ATC)"
    )
    print(
        f"Triple RDF: raw={metrics['abox']['n_raw_rdf_triples']} -> "
        f"materializzate={metrics['abox']['n_materialized_rdf_triples']} "
        f"(+{metrics['abox']['n_inferred_rdf_triples']} inferite)"
    )
    print(f"Classi definite popolate: {defined_counts}")
    print(
        f"Archi SWRL inferiti: rischioAccumulo={n_accumulo}, rischioSinergia={n_sinergia}"
    )
    if reasoning_stats:
        print(f"Tempo reasoning HermiT: {reasoning_stats.get('reasoning_time_sec')}s")

    return metrics


if __name__ == "__main__":
    compute_kb_metrics()
