# SafeRx — Previsione di Reazioni Avverse in Politerapia

Sistema per la predizione di interazioni farmacologiche (**Drug-Drug Interactions — DDI**) che integra **Knowledge Base OWL/SWRL**, **Knowledge Graph Embeddings** e **Machine Learning** (studio di ablazione su 4 livelli in scenari *warm-start* e *cold-drug*).

Le specifiche complete del progetto sono documentate in [PROGETTO_SAFERX.md](PROGETTO_SAFERX.md).

## Struttura del Progetto

```text
.
├── data/
│   ├── raw/                  # Dati grezzi (BioSNAP ChCh-Miner, ATC, DrugBank subset, SMILES)
│   └── processed/            # Coppie pulite, negative sampling, dataset per i 4 livelli
├── ontology/
│   ├── saferx_tbox.owl       # Classi, proprietà, assiomi OWL e regole SWRL
│   ├── build_kb.py           # Popolamento ABox ed esecuzione reasoner
│   └── kb_metrics.py         # Analisi complessità KB e tempi di reasoning
├── features/
│   ├── baseline_rdkit.py     # Livello 1: fingerprint molecolari (Morgan Fingerprints)
│   ├── sparql_features.py    # Livello 2 & 3: estrazione pre/post reasoner
│   └── kge_embeddings.py     # Livello 4: KGE (PyKEEN) pre/post materializzazione
├── experiments/
│   ├── nested_cv.py          # Pipeline Nested CV (Warm-start e Cold-drug)
│   ├── statistical_tests.py  # Calcolo medie, dev. standard e test di Wilcoxon
│   └── results/              # Tabelle CSV riassuntive e log esperimenti
└── docs/                     # Documentazione tecnica finale
```

## Prerequisiti di Sistema

- **Python 3.10+** (con `venv` / `pip`)
- **Java Runtime Environment (JRE 11+)** — richiesto da `Owlready2` per eseguire i reasoner **HermiT** e **Pellet** su OWL + SWRL.

## Setup Rapido

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
