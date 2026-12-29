"""Pulizia dati, estrazione metadati biologici/ATC/SMILES e negative sampling.

Uso:
    python -m data.prepare_dataset --neg-ratio 1.0 --seed 42
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent / "processed"

CYP_PATTERN = re.compile(r"\b(CYP[0-9]+[A-Z][0-9]+)\b", re.IGNORECASE)


def _as_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def _extract_smiles(rec: dict[str, Any]) -> str | None:
    chembl = rec.get("chembl")
    if isinstance(chembl, dict) and chembl.get("smiles"):
        return str(chembl["smiles"]).strip()
    pubchem = rec.get("pubchem")
    if isinstance(pubchem, dict):
        smiles_obj = pubchem.get("smiles")
        if isinstance(smiles_obj, dict):
            return (
                smiles_obj.get("connectivity") or smiles_obj.get("absolute") or ""
            ).strip() or None
        if isinstance(smiles_obj, str) and smiles_obj.strip():
            return smiles_obj.strip()
    return None


def _extract_name(drug_id: str, rec: dict[str, Any]) -> str:
    db = rec.get("drugbank")
    if isinstance(db, dict) and db.get("name"):
        return str(db["name"]).strip()
    chembl = rec.get("chembl")
    if isinstance(chembl, dict) and chembl.get("pref_name"):
        return str(chembl["pref_name"]).strip()
    return drug_id


def _extract_atc(rec: dict[str, Any]) -> list[str]:
    chembl = rec.get("chembl")
    if not isinstance(chembl, dict):
        return []
    raw_atc = _as_list(chembl.get("atc_classifications"))
    codes = sorted(
        {str(code).strip().upper() for code in raw_atc if str(code).strip()}
    )
    return codes


def _map_action_role(action_type: str | None) -> str:
    if not action_type:
        return "other"
    norm = action_type.strip().upper()
    if "INHIB" in norm or "BLOCK" in norm or "ANTAGON" in norm:
        return "inhibitor"
    if "INDUC" in norm or "ACTIVAT" in norm or "AGON" in norm:
        return "inducer"
    if "SUBSTRATE" in norm:
        return "substrate"
    return "other"


def _extract_mechanisms(
    rec: dict[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Estrae enzimi metabolici (CYP450/altri) e target proteici umani."""
    enzymes_seen: dict[tuple[str, str], dict[str, str]] = {}
    targets_seen: dict[str, dict[str, str]] = {}

    drugcentral = rec.get("drugcentral")
    if isinstance(drugcentral, dict):
        for bio in _as_list(drugcentral.get("bioactivity")):
            if not isinstance(bio, dict):
                continue
            organism = str(bio.get("organism") or "").lower()
            if organism and "homo sapiens" not in organism:
                continue

            uniprot = bio.get("uniprot")
            gene_symbol = ""
            uniprot_id = ""
            if isinstance(uniprot, dict):
                gene_symbol = str(uniprot.get("gene_symbol") or "").strip().upper()
                uniprot_id = str(uniprot.get("uniprot_id") or "").strip().upper()

            target_name = str(bio.get("target_name") or "").strip()
            target_class = str(bio.get("target_class") or "").strip()
            role = _map_action_role(bio.get("action_type"))

            cyp_match = CYP_PATTERN.search(gene_symbol) or CYP_PATTERN.search(target_name)
            if cyp_match:
                enz_sym = cyp_match.group(1).upper()
                key = (enz_sym, role)
                enzymes_seen[key] = {"symbol": enz_sym, "role": role}
            elif gene_symbol or target_name:
                tid = gene_symbol or uniprot_id or target_name.upper()
                targets_seen[tid] = {
                    "id": tid,
                    "name": target_name or tid,
                    "target_class": target_class or "Unknown",
                    "action": role,
                }

    chembl = rec.get("chembl")
    if isinstance(chembl, dict):
        for mech in _as_list(chembl.get("drug_mechanisms")):
            if not isinstance(mech, dict):
                continue
            organism = str(mech.get("target_organism") or "").lower()
            if organism and "homo sapiens" not in organism:
                continue
            tname = str(mech.get("target_name") or "").strip()
            tchembl = str(mech.get("target_chembl_id") or "").strip().upper()
            role = _map_action_role(mech.get("action_type"))
            cyp_match = CYP_PATTERN.search(tname)
            if cyp_match:
                enz_sym = cyp_match.group(1).upper()
                enzymes_seen[(enz_sym, role)] = {"symbol": enz_sym, "role": role}
            elif tname or tchembl:
                tid = tchembl or tname.upper()
                if tid not in targets_seen:
                    targets_seen[tid] = {
                        "id": tid,
                        "name": tname or tid,
                        "target_class": str(mech.get("target_type") or "Protein"),
                        "action": role,
                    }

    return list(enzymes_seen.values()), list(targets_seen.values())


def build_drugs_metadata(mychem_data: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Costruisce il dizionario pulito dei farmaci con SMILES, ATC, enzimi e target."""
    drugs: dict[str, dict[str, Any]] = {}
    for drug_id, rec in sorted(mychem_data.items()):
        if not isinstance(rec, dict) or rec.get("notfound"):
            continue
        smiles = _extract_smiles(rec)
        if not smiles:
            continue
        atc_codes = _extract_atc(rec)
        enzymes, targets = _extract_mechanisms(rec)
        drugs[drug_id] = {
            "drug_id": drug_id,
            "name": _extract_name(drug_id, rec),
            "smiles": smiles,
            "atc_codes": atc_codes,
            "enzymes": enzymes,
            "targets": targets,
        }
    return drugs


def build_ddi_pairs(
    biosnap_path: Path,
    valid_drugs: set[str],
    neg_ratio: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Estrae coppie positive canoniche (d1 < d2) ed esegue negative sampling controllato."""
    pos_pairs: set[tuple[str, str]] = set()
    with gzip.open(biosnap_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            d1, d2 = parts[0].strip(), parts[1].strip()
            if d1 == d2 or d1 not in valid_drugs or d2 not in valid_drugs:
                continue
            pair = (d1, d2) if d1 < d2 else (d2, d1)
            pos_pairs.add(pair)

    drug_list = sorted(valid_drugs)
    n_pos = len(pos_pairs)
    n_neg_target = int(round(n_pos * neg_ratio))
    max_possible_neg = (len(drug_list) * (len(drug_list) - 1)) // 2 - n_pos
    n_neg_target = min(n_neg_target, max_possible_neg)

    rng = random.Random(seed)
    neg_pairs: set[tuple[str, str]] = set()
    while len(neg_pairs) < n_neg_target:
        a, b = rng.sample(drug_list, 2)
        pair = (a, b) if a < b else (b, a)
        if pair not in pos_pairs and pair not in neg_pairs:
            neg_pairs.add(pair)

    rows = [
        {"drug_1": d1, "drug_2": d2, "label": 1} for d1, d2 in sorted(pos_pairs)
    ] + [
        {"drug_1": d1, "drug_2": d2, "label": 0} for d1, d2 in sorted(neg_pairs)
    ]
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepara metadati farmaci e dataset DDI bilanciato."
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=1.0,
        help="Rapporto coppie negative / positive (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed per il negative sampling e lo shuffling (default: 42).",
    )
    args = parser.parse_args()

    biosnap_path = RAW_DIR / "ChCh-Miner_durgbank-chem-chem.tsv.gz"
    mychem_path = RAW_DIR / "mychem_drugs.json"
    if not biosnap_path.exists() or not mychem_path.exists():
        raise FileNotFoundError(
            "File raw mancanti. Esegui prima: python -m data.download_data"
        )

    mychem_data = json.loads(mychem_path.read_text(encoding="utf-8"))
    drugs = build_drugs_metadata(mychem_data)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    drugs_out = PROCESSED_DIR / "drugs_metadata.json"
    drugs_out.write_text(json.dumps(drugs, indent=2), encoding="utf-8")

    df_pairs = build_ddi_pairs(
        biosnap_path,
        valid_drugs=set(drugs.keys()),
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )
    pairs_out = PROCESSED_DIR / "ddi_pairs.csv"
    df_pairs.to_csv(pairs_out, index=False)

    n_with_atc = sum(1 for d in drugs.values() if d["atc_codes"])
    n_with_enz = sum(1 for d in drugs.values() if d["enzymes"])
    n_with_tgt = sum(1 for d in drugs.values() if d["targets"])
    print(f"[prepare_dataset] Farmaci validi (con SMILES): {len(drugs)}")
    print(f"  - con codici ATC: {n_with_atc}")
    print(f"  - con enzimi CYP: {n_with_enz}")
    print(f"  - con target proteici: {n_with_tgt}")
    print(
        f"[prepare_dataset] Coppie salvate in {pairs_out}: "
        f"{len(df_pairs)} (pos={int((df_pairs['label'] == 1).sum())}, "
        f"neg={int((df_pairs['label'] == 0).sum())})"
    )


if __name__ == "__main__":
    main()
