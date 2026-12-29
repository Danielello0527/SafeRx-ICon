# SafeRx — Cronologia Incrementale e Spiegazione Dettagliata (Passi 1–6)

Questo documento spiega passo per passo cosa è stato realizzato, come funziona ogni componente e **cosa è stato aggiunto o cambiato rispetto al passo precedente**.

---

## Passo 1 — Setup Struttura Repository e Dipendenze

### Stato iniziale
Nella directory `/home/daniele/ICON` era presente solo il file di specifica [PROGETTO_SAFERX.md](../PROGETTO_SAFERX.md), senza codice, senza cartelle di progetto, senza virtualenv Python e senza JRE Java.

### Cosa è stato fatto e aggiunto
1. **Creazione dell'alberatura del progetto:**
   - `data/raw/` e `data/processed/` (con `.gitkeep`) per separare i dati grezzi scaricati dai dataset elaborati.
   - `ontology/` (con `__init__.py`) per TBox, ABox, reasoner e metriche KB.
   - `features/` (con `__init__.py`) per gli estrattori dei 4 livelli di feature.
   - `experiments/results/` (con `__init__.py`) per Nested CV, test statistici e output CSV.
   - `docs/` (con `.gitkeep`) per la documentazione tecnica.
2. **File di configurazione creati da zero:**
   - [requirements.txt](../requirements.txt): elenco delle librerie (`owlready2`, `rdflib`, `pykeen`, `rdkit`, `scikit-learn`, `xgboost`, `scipy`, `pandas`, `numpy`, `requests`, `tqdm`).
   - [.gitignore](../.gitignore): esclude `.venv/`, `__pycache__/`, file dati pesanti (`*.csv`, `*.tsv`, `*.json`, `*.gz`, `*.pkl`) e output di esperimenti.
   - [README.md](../README.md): panoramica del progetto, prerequisiti (Python 3.10+, Java JRE 11+) e istruzioni di setup.
3. **Prerequisiti di sistema installati:**
   - `python3.13-venv` (necessario per creare `.venv` con `pip`) e `default-jre` (OpenJDK 21.0.11, necessario a `Owlready2` per eseguire i reasoner Java HermiT e Pellet).

---

## Passo 2 — Acquisizione e Preparazione del Dataset DDI

### Cosa cambia / si aggiunge rispetto al Passo 1
- **Ambiente Python attivo:** creato il virtualenv `.venv/` e installate tutte le dipendenze di `requirements.txt` (tra cui `owlready2-0.51`, `rdflib-7.6.0`, `pykeen-1.11.1`, `rdkit-2026.9.3`, `scikit-learn-1.10.0`, `xgboost-3.5.0`, `scipy-1.18.1`, `pandas-3.1.2`, `torch-2.16.0`).
- **Nuovi script in `data/`:** [download_data.py](../data/download_data.py) e [prepare_dataset.py](../data/prepare_dataset.py).
- **Popolamento di `data/raw/` e `data/processed/`:** le cartelle prima vuote ora contengono il grafo DDI reale, la cache biomedica e i dataset puliti per KB e ML.

### Come funziona
1. **[data/download_data.py](../data/download_data.py):**
   - Scarica `ChCh-Miner_durgbank-chem-chem.tsv.gz` (202.0 KB) da Stanford BioSNAP (`1.514` farmaci totali).
   - Seleziona i **top `500` farmaci** per grado di connessione nel grafo DDI (`--max-drugs 500`).
   - Interroga in batch (5 richieste POST da 100 ID) **MyChem.info**, salvando in `data/raw/mychem_drugs.json` nome, SMILES, codici ATC, meccanismi ChEMBL e bioattività DrugCentral.
2. **[data/prepare_dataset.py](../data/prepare_dataset.py):**
   - Mantiene i **`464` farmaci validi con stringa SMILES** in `data/processed/drugs_metadata.json`:
     - `416` farmaci con codici ATC (5 livelli);
     - `416` farmaci con target proteici umani (di cui `80` attivi sul canale `KCNH2`/`hERG`);
     - `83` farmaci con enzimi CYP450 (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP2C19`, `CYP1A2`, ecc.) e ruolo normalizzato (`inhibitor`, `inducer`, `substrate`, `other`).
   - Estrae le coppie positive canoniche (`drug_1 < drug_2`, eliminando duplicati simmetrici e self-loop) e genera coppie negative con **negative sampling controllato** (`--neg-ratio 1.0`, `--seed 42`).
   - Salva in `data/processed/ddi_pairs.csv` **`45.816` coppie bilanciate** (`22.908` positive + `22.908` negative).

---

## Passo 3 — Modellazione Ontologia TBox OWL e Regole SWRL

### Cosa cambia / si aggiunge rispetto al Passo 2
- **Dal livello dati tabellari/JSON al livello semantico (TBox):** il progetto passa dai soli dati in `data/` alla modellazione formale del dominio farmacologico in `ontology/`.
- **Nuovi file in `ontology/`:** [create_tbox.py](../ontology/create_tbox.py) e [saferx_tbox.owl](../ontology/saferx_tbox.owl).
- I file in `data/` restano invariati.

### Come funziona
1. **Gerarchia delle Classi (`32` classi):** `Farmaco`, `ClasseATC` (`ClasseATC_L1`..`L5`), `EntitaBiologica` (`Enzima` → `EnzimaCYP450` con isoforme specifiche, e `TargetProteico` → `CanaleIonico`/`CanaleHERG`, `RecettoreGPCR`, `Chinasi`, `Trasportatore`, `RecettoreNucleare`, `AltroTarget`).
2. **Object Properties (`14` proprietà):** `agisceSu`/`subisceAzioneDa` con sottoproprietà `inibisce`/`inibitoDa`, `induce`/`indottoDa`, `haTarget`/`targetDi`; `metabolizzatoDa`/`metabolizza`; `appartieneAClasseATC`; `interagisceCon` (simmetrica); `rischioAccumulo` e `rischioSinergia` (simmetrica).
3. **Classi Definite (`EquivalentTo`):** `InibitoreCYP3A4`, `SubstratoCYP3A4`, `InibitoreCYP2D6`, `SubstratoCYP2D6`, `InibitoreCYP2C9`, `SubstratoCYP2C9`, `FarmacoRischioCardiotossico` (`agisceSu some CanaleHERG`), `FarmacoConTargetIonico`.
4. **Disgiunzioni (`AllDisjoint`):** tra classi top-level, tra `Enzima` e `TargetProteico`, tra le 6 isoforme CYP e tra le 6 famiglie di target.
5. **Regole SWRL (`3` regole):**
   - `inibisce(?d1, ?e) ∧ metabolizzatoDa(?d2, ?e) → rischioAccumulo(?d1, ?d2)`
   - `haTarget(?d1, ?t) ∧ haTarget(?d2, ?t) → rischioSinergia(?d1, ?t)` (tra `?d1` e `?d2`)
   - `appartieneAClasseATC(?d1, ?c) ∧ appartieneAClasseATC(?d2, ?c)` con `ClasseATC_L4(?c)` → `rischioSinergia(?d1, ?d2)`
6. **Verifica HermiT:** TBox consistente in `0.57s`.

---

## Passo 4 — Popolamento ABox, Reasoning e Metriche KB

### Cosa cambia / si aggiunge rispetto al Passo 3
- **Dalla TBox astratta alla Knowledge Base popolata (ABox):** i dati reali di `data/processed/drugs_metadata.json` vengono istanziati dentro l'ontologia.
- **Modifiche ai file del Passo 3 per prestazioni del reasoner:**
  - In [create_tbox.py](../ontology/create_tbox.py) e [build_kb.py](../ontology/build_kb.py) è stato rimosso il vincolo `AllDifferent` sui 464 farmaci insieme a `differentFrom(?d1, ?d2)` dalle regole SWRL, perché sul tableau di HermiT generava oltre 107.000 disuguaglianze esplicite bloccando l'esecuzione oltre 180s. La distinzione `d1 != d2` viene applicata in fase di estrazione SPARQL/coppie, riducendo il reasoning a **`2.72s`**.
- **Nuovi file creati:**
  - [ontology/build_kb.py](../ontology/build_kb.py) → genera `ontology/saferx_abox_raw.owl` (pre-reasoner) e `ontology/saferx_abox_materialized.owl` (post-reasoner), più `experiments/results/reasoning_stats.json`.
  - [ontology/kb_metrics.py](../ontology/kb_metrics.py) → genera `experiments/results/kb_metrics.json`.

### Come funziona
1. **Popolamento senza Data Leakage (`build_kb.py`):**
   - Crea `2.516` individui (`464` farmaci, `23` enzimi, `1.149` target proteici, `880` nodi ATC L4/L5).
   - **Non** inserisce le etichette DDI di `ddi_pairs.csv` nella KB: la KB contiene solo Background Knowledge biologica e tassonomica.
   - Salva la versione **raw** (`13.792` triple RDF) ed esegue **HermiT** (`infer_property_values=True`), materializzando i tipi inferiti e le proprietà SWRL nella versione **materialized** (`47.421` triple RDF, **`+33.629` triple inferite**).
2. **Analisi Complessità e Inferenze (`kb_metrics.py`):**
   - Documenta la famiglia DL (**$\mathcal{ALCHI}$ + SWRL**), il tempo di reasoning (`2.7221s`), le istanze delle classi definite popolate automaticamente (`FarmacoRischioCardiotossico: 80`, `FarmacoConTargetIonico: 161`, `SubstratoCYP3A4: 33`, `SubstratoCYP2D6: 29`, `SubstratoCYP2C9: 16`, `InibitoreCYP3A4: 3`, `InibitoreCYP2D6: 1`, `InibitoreCYP2C9: 1`) e gli archi SWRL (`rischioAccumulo: 147`, `rischioSinergia: 33.158`).

---

## Passo 5 — Pipeline Estrazione Feature (Livelli 1–4)

### Cosa cambia / si aggiunge rispetto al Passo 4
- **Dalla Knowledge Base alle matrici numeriche per il Machine Learning:** traduzione di strutture chimiche, query SPARQL pre/post-reasoner e grafi RDF in matrici `(45.816, n_features)` pronte per i classificatori.
- **Nuovi file in `features/`:**
  - [features/baseline_rdkit.py](../features/baseline_rdkit.py) → `data/processed/features_level1_rdkit.npz`
  - [features/sparql_features.py](../features/sparql_features.py) → `data/processed/features_level2_sparql_flat.npz` e `data/processed/features_level3_sparql_reasoned.npz`
  - [features/kge_embeddings.py](../features/kge_embeddings.py) → `data/processed/features_level4_kge_raw.npz` e `data/processed/features_level4_kge_materialized.npz`
- Nessuna modifica all'ontologia o ai dati del Passo 4.

### Come funziona ciascun livello
1. **Livello 1 — Solo ML senza KB ([baseline_rdkit.py](../features/baseline_rdkit.py)):**
   - Calcola **Morgan Fingerprints** (`radius=2`, `fpSize=128`) con `RDKit` a partire dagli SMILES.
   - Combina le coppie in modo simmetrico: somma bit-wise (`128`), differenza assoluta (`128`) e similarità di **Tanimoto** (`1`).
   - Output: `features_level1_rdkit.npz` con shape **`(45816, 257)`**.
2. **Livello 2 — KB "piatta" senza Reasoner ([sparql_features.py](../features/sparql_features.py)):**
   - Interroga via **SPARQL** `saferx_abox_raw.owl` (soli fatti espliciti): enzimi condivisi, target condivisi, ATC L4 condivisi, somme/differenze di grado biologico.
   - Output: `features_level2_sparql_flat.npz` con shape **`(45816, 9)`**.
3. **Livello 3 — KB Ragionata OWL + SWRL ([sparql_features.py](../features/sparql_features.py)):**
   - Interroga via **SPARQL** `saferx_abox_materialized.owl` aggiungendo alle 9 feature del Livello 2 **10 feature inferite**: `rischioAccumulo` (presenza e conteggio direzionale), `rischioSinergia`, combinazioni di `FarmacoRischioCardiotossico` / `FarmacoConTargetIonico`, match `Inibitore + Substrato` su CYP3A4/2D6/2C9, e similarità semantica gerarchica ATC a 5 livelli.
   - Output: `features_level3_sparql_reasoned.npz` con shape **`(45816, 19)`**.
4. **Livello 4 — Knowledge Graph Embeddings ([kge_embeddings.py](../features/kge_embeddings.py)):**
   - Estrae solo le triple relazionali tra individui SafeRx (`6.799` triple dal grafo raw vs `39.662` triple dal grafo materializzato) e addestra **TransE** (`PyKEEN`, `dim=64`, `epochs=50`, `seed=42`).
   - Per ogni coppia $(d_1, d_2)$ calcola prodotto di Hadamard (`64`), differenza assoluta (`64`) e cosine similarity (`1`).
   - Output: `features_level4_kge_raw.npz` e `features_level4_kge_materialized.npz`, entrambi con shape **`(45816, 129)`**.

---

## Passo 6 — Nested Cross-Validation, Test Statistici e Analisi

### Cosa cambia / si aggiunge rispetto al Passo 5
- **Dalle matrici di feature alla validazione sperimentale rigorosa:** le 5 matrici `.npz` prodotte nel Passo 5 vengono valutate su due scenari realistici (*warm-start* e *cold-drug*) evitando ogni data leakage.
- **Nuovi file in `experiments/`:**
  - [experiments/nested_cv.py](../experiments/nested_cv.py) → esegue la Nested CV e salva i risultati per singola fold in `experiments/results/nested_cv_folds.csv`.
  - [experiments/statistical_tests.py](../experiments/statistical_tests.py) → genera `experiments/results/summary_table.csv`, `experiments/results/summary_table.md` e `experiments/results/wilcoxon_tests.csv`.
- Nessuna modifica ai dati, all'ontologia o alle feature dei passi precedenti.

### Come funziona
1. **Studio di Ablazione su 5 Configurazioni (`load_ablation_datasets`):**
   - `L1_RDKit`: solo feature chimiche (`257` feature).
   - `L2_RDKit_KB_Flat`: `L1` + query SPARQL pre-reasoner (`266` feature).
   - `L3_RDKit_KB_Reasoned`: `L1` + query SPARQL post-reasoner OWL+SWRL (`276` feature).
   - `L4a_RDKit_KGE_Raw`: `L1` + embedding TransE su grafo raw (`386` feature).
   - `L4b_RDKit_KGE_Materialized`: `L1` + embedding TransE su grafo materializzato (`386` feature).
2. **Protocollo Nested CV (`5-fold outer`, `3-fold inner`):**
   - **Warm-start:** `StratifiedKFold` sulle coppie (farmaci visti in combinazioni diverse).
   - **Cold-drug:** partizionamento `KFold` sui **farmaci unici** (`464`); in ciascuna fold il test set contiene solo coppie `(d1, d2)` i cui entrambi i farmaci appartengono alla fold di test, mentre il training set esclude tutte le coppie che coinvolgono qualsiasi farmaco di test (garantendo **zero overlap** di farmaci tra train e test, sia nell'outer che nell'inner CV).
   - **Modelli:** `RandomForest`, `XGBoost` (`tree_method="hist"`), `SVM` (`StandardScaler` + `CalibratedClassifierCV(LinearSVC)` per ottenere probabilità calibrate in tempi gestibili) e `MLP` (`StandardScaler` + `MLPClassifier` con `early_stopping=True`).
3. **Risultati Principali e Test di Wilcoxon (`statistical_tests.py`):**
   - **Warm-start:** `L3_RDKit_KB_Reasoned` supera sia `L1_RDKit` che `L2_RDKit_KB_Flat` su tutti e 4 i modelli (es. `RandomForest`: `0.8244` → `0.8236` → **`0.8316`** ROC-AUC; `XGBoost`: `0.7621` → `0.7656` → **`0.7757`**) con significatività statistica (**Wilcoxon `p = 0.03125`** su ROC-AUC e PR-AUC per tutti i modelli).
   - **Cold-drug (farmaci mai visti):** la baseline `L1_RDKit` degrada fortemente (`0.5468`–`0.5908`), mentre `L3_RDKit_KB_Reasoned` migliora significativamente su tutti i modelli (`RandomForest`: **`0.6136`**, `XGBoost`: **`0.6134`**, `SVM`: **`0.5853`**, `MLP`: **`0.5740`**, tutti con **`p = 0.03125`** rispetto a `L1` su ROC-AUC e PR-AUC).
   - **Impatto della materializzazione sui KGE (`L4b` vs `L4a`):** gli embedding TransE sul grafo materializzato (`39.662` triple) superano nettamente quelli sul grafo grezzo (`6.799` triple) in entrambi gli scenari (es. in `warm_start`, `XGBoost`: `0.7144` → **`0.7611`**, `MLP`: `0.7304` → **`0.7721`**, `p = 0.03125`; in `cold_drug`, `XGBoost`: `0.5713` → **`0.6019`**, `p = 0.03125`).
