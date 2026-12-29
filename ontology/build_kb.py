"""Popolamento dell'ABox SafeRx, esecuzione del reasoner HermiT e materializzazione.

Uso:
    python -m ontology.build_kb
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from owlready2 import World, sync_reasoner

ONTOLOGY_DIR = Path(__file__).resolve().parent
TBOX_PATH = ONTOLOGY_DIR / "saferx_tbox.owl"
RAW_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_raw.owl"
MAT_ABOX_PATH = ONTOLOGY_DIR / "saferx_abox_materialized.owl"
DRUGS_METADATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "processed" / "drugs_metadata.json"
)
REASONING_STATS_PATH = (
    Path(__file__).resolve().parent.parent
    / "experiments"
    / "results"
    / "reasoning_stats.json"
)


def _safe_id(raw: str) -> str:
    """Normalizza una stringa per usarla come local name IRI valido."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw.strip())
    return cleaned or "UNK"


def _get_enzyme_class(onto: Any, symbol: str) -> Any:
    sym = symbol.upper()
    mapping = {
        "CYP3A4": onto.CYP3A4,
        "CYP2D6": onto.CYP2D6,
        "CYP2C9": onto.CYP2C9,
        "CYP2C19": onto.CYP2C19,
        "CYP1A2": onto.CYP1A2,
    }
    return mapping.get(sym, onto.AltroEnzimaCYP)


def _get_target_class(onto: Any, target: dict[str, str]) -> Any:
    tid = target.get("id", "").upper()
    tname = target.get("name", "").upper()
    tclass = target.get("target_class", "").lower()

    if "KCNH2" in tid or "HERG" in tname or "ETHER-A-GO-GO" in tname:
        return onto.CanaleHERG
    if "ion channel" in tclass:
        return onto.CanaleIonico
    if "gpcr" in tclass:
        return onto.RecettoreGPCR
    if "kinase" in tclass:
        return onto.Chinasi
    if "transporter" in tclass:
        return onto.Trasportatore
    if "nuclear" in tclass:
        return onto.RecettoreNucleare
    return onto.AltroTarget


def populate_abox(
    tbox_path: Path = TBOX_PATH,
    drugs_path: Path = DRUGS_METADATA_PATH,
    raw_out: Path = RAW_ABOX_PATH,
    mat_out: Path = MAT_ABOX_PATH,
) -> dict[str, Any]:
    """Popola la KB da drugs_metadata.json, salva raw e materializzata dopo HermiT."""
    drugs_data: dict[str, dict[str, Any]] = json.loads(
        drugs_path.read_text(encoding="utf-8")
    )

    world = World()
    onto = world.get_ontology(str(tbox_path)).load()

    drug_inds: list[Any] = []
    atc_cache: dict[str, Any] = {}
    enz_cache: dict[str, Any] = {}
    tgt_cache: dict[str, Any] = {}

    t_pop_start = time.perf_counter()
    with onto:
        for drug_id, info in sorted(drugs_data.items()):
            d_ind = onto.Farmaco(_safe_id(drug_id))
            d_ind.label = [info.get("name", drug_id)]
            drug_inds.append(d_ind)

            # Codici ATC: asseriamo L4 (per regola SWRL) e L5
            for code in info.get("atc_codes", []):
                code = code.strip().upper()
                if len(code) >= 5:
                    l4 = code[:5]
                    if l4 not in atc_cache:
                        atc_cache[l4] = onto.ClasseATC_L4(f"ATC_{_safe_id(l4)}")
                    if atc_cache[l4] not in d_ind.appartieneAClasseATC:
                        d_ind.appartieneAClasseATC.append(atc_cache[l4])

                if len(code) >= 7:
                    if code not in atc_cache:
                        atc_cache[code] = onto.ClasseATC_L5(f"ATC_{_safe_id(code)}")
                    if atc_cache[code] not in d_ind.appartieneAClasseATC:
                        d_ind.appartieneAClasseATC.append(atc_cache[code])

            # Enzimi CYP450
            for enz in info.get("enzymes", []):
                sym = enz["symbol"].upper()
                role = enz.get("role", "other")
                if sym not in enz_cache:
                    enz_cls = _get_enzyme_class(onto, sym)
                    enz_cache[sym] = enz_cls(f"ENZ_{_safe_id(sym)}")
                e_ind = enz_cache[sym]

                if role == "inhibitor":
                    if e_ind not in d_ind.inibisce:
                        d_ind.inibisce.append(e_ind)
                elif role == "inducer":
                    if e_ind not in d_ind.induce:
                        d_ind.induce.append(e_ind)
                else:
                    # 'substrate' o interazione metabolica 'other' su enzima CYP
                    if e_ind not in d_ind.metabolizzatoDa:
                        d_ind.metabolizzatoDa.append(e_ind)

            # Target proteici
            for tgt in info.get("targets", []):
                tid = tgt["id"]
                if tid not in tgt_cache:
                    tgt_cls = _get_target_class(onto, tgt)
                    t_ind = tgt_cls(f"TGT_{_safe_id(tid)}")
                    t_ind.label = [tgt.get("name", tid)]
                    tgt_cache[tid] = t_ind
                t_ind = tgt_cache[tid]
                if t_ind not in d_ind.haTarget:
                    d_ind.haTarget.append(t_ind)

    t_pop = time.perf_counter() - t_pop_start

    raw_out.parent.mkdir(parents=True, exist_ok=True)
    onto.save(file=str(raw_out), format="rdfxml")
    print(
        f"[build_kb] ABox raw salvata in {raw_out} "
        f"(Farmaci={len(drug_inds)}, ATC={len(atc_cache)}, "
        f"Enzimi={len(enz_cache)}, Target={len(tgt_cache)}, tempo={t_pop:.2f}s)"
    )

    # Esecuzione Reasoner HermiT (consistenza + classificazione + SWRL)
    print("[build_kb] Avvio reasoner HermiT (infer_property_values=True)...")
    t_reason_start = time.perf_counter()
    with onto:
        sync_reasoner(world, infer_property_values=True, debug=0)
    t_reason = time.perf_counter() - t_reason_start

    unsat = list(onto.inconsistent_classes())
    if unsat:
        raise RuntimeError(f"KB inconsistente! Classi insoddisfacibili: {unsat}")

    # Materializzazione esplicita dei tipi inferiti (realization) nel grafo RDF
    with onto:
        for d_ind in drug_inds:
            # Owlready2 aggiorna is_a dopo sync_reasoner; riassegnando forziamo la serializzazione RDF
            inferred_types = list(d_ind.is_a)
            d_ind.is_a = inferred_types

    onto.save(file=str(mat_out), format="rdfxml")
    print(
        f"[build_kb] Reasoning completato in {t_reason:.2f}s! "
        f"ABox materializzata salvata in {mat_out}"
    )

    stats = {
        "n_drugs": len(drug_inds),
        "n_atc_individuals": len(atc_cache),
        "n_enzyme_individuals": len(enz_cache),
        "n_target_individuals": len(tgt_cache),
        "population_time_sec": round(t_pop, 4),
        "reasoning_time_sec": round(t_reason, 4),
        "consistent": True,
    }
    REASONING_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REASONING_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    populate_abox()
