"""Scaricamento dataset DDI (BioSNAP ChCh-Miner) e metadati biomedici (MyChem.info).

Uso:
    python -m data.download_data --max-drugs 500
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

BIOSNAP_URL = (
    "https://snap.stanford.edu/biodata/datasets/10001/files/"
    "ChCh-Miner_durgbank-chem-chem.tsv.gz"
)
MYCHEM_BATCH_URL = "https://mychem.info/v1/chem"
MYCHEM_FIELDS = ",".join(
    [
        "drugbank.id",
        "drugbank.name",
        "chembl.molecule_chembl_id",
        "chembl.atc_classifications",
        "chembl.smiles",
        "chembl.drug_mechanisms",
        "pubchem.smiles.connectivity",
        "pubchem.smiles.absolute",
        "drugcentral.bioactivity",
    ]
)

RAW_DIR = Path(__file__).resolve().parent / "raw"


def download_biosnap(dest_path: Path, force: bool = False) -> Path:
    """Scarica il file ChCh-Miner da Stanford BioSNAP se non già presente."""
    if dest_path.exists() and not force:
        print(f"[download_data] File già presente: {dest_path}")
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download_data] Scaricamento BioSNAP ChCh-Miner da {BIOSNAP_URL}...")
    resp = requests.get(BIOSNAP_URL, timeout=60)
    resp.raise_for_status()
    dest_path.write_bytes(resp.content)
    print(f"[download_data] Salvato in {dest_path} ({len(resp.content) / 1024:.1f} KB)")
    return dest_path


def select_top_drugs(biosnap_path: Path, max_drugs: int) -> list[str]:
    """Seleziona i top `max_drugs` farmaci più connessi nel grafo DDI."""
    degree: Counter[str] = Counter()
    with gzip.open(biosnap_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            d1, d2 = parts[0].strip(), parts[1].strip()
            if not d1 or not d2 or d1 == d2:
                continue
            degree[d1] += 1
            degree[d2] += 1

    top_drugs = [drug for drug, _ in degree.most_common(max_drugs)]
    print(
        f"[download_data] Trovati {len(degree)} farmaci totali; "
        f"selezionati i top {len(top_drugs)}."
    )
    return top_drugs


def _normalize_record(raw_rec: dict[str, Any]) -> dict[str, Any]:
    """Estrae solo i campi utili dal record MyChem.info."""
    return {
        "query": raw_rec.get("query"),
        "notfound": raw_rec.get("notfound", False),
        "drugbank": raw_rec.get("drugbank"),
        "chembl": raw_rec.get("chembl"),
        "pubchem": raw_rec.get("pubchem"),
        "drugcentral": raw_rec.get("drugcentral"),
    }


def fetch_mychem_metadata(
    drug_ids: list[str],
    out_path: Path,
    batch_size: int = 100,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Interroga MyChem.info in batch POST e salva i risultati in JSON."""
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists() and not force:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[download_data] Caricati {len(existing)} record dalla cache {out_path}")

    missing = [did for did in drug_ids if did not in existing]
    if not missing:
        return existing

    print(f"[download_data] Interrogazione MyChem.info per {len(missing)} farmaci...")
    for i in tqdm(range(0, len(missing), batch_size), desc="MyChem batch"):
        chunk = missing[i : i + batch_size]
        resp = requests.post(
            MYCHEM_BATCH_URL,
            data={"ids": ",".join(chunk), "fields": MYCHEM_FIELDS},
            timeout=60,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            payload = [payload]

        for item in payload:
            qid = item.get("query")
            if not qid:
                continue
            # Se MyChem restituisce più match per lo stesso DrugBank ID, teniamo il primo valido
            if qid not in existing or (
                existing[qid].get("notfound") and not item.get("notfound")
            ):
                existing[qid] = _normalize_record(item)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[download_data] Salvati {len(existing)} record in {out_path}")
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scarica dataset DDI BioSNAP e metadati MyChem.info."
    )
    parser.add_argument(
        "--max-drugs",
        type=int,
        default=500,
        help="Numero massimo di farmaci più connessi da includere (default: 500).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Forza il riscaricamento anche se i file locali esistono già.",
    )
    args = parser.parse_args()

    biosnap_path = RAW_DIR / "ChCh-Miner_durgbank-chem-chem.tsv.gz"
    mychem_path = RAW_DIR / "mychem_drugs.json"

    download_biosnap(biosnap_path, force=args.force)
    top_drugs = select_top_drugs(biosnap_path, max_drugs=args.max_drugs)
    fetch_mychem_metadata(top_drugs, mychem_path, force=args.force)


if __name__ == "__main__":
    main()
