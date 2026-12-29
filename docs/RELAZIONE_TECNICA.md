# SafeRx — Documentazione Tecnica Finale

**Insegnamento:** Ingegneria della Conoscenza (ICon — A.D. 063507, A.A. 2026/2027)  
**Repository:** https://github.com/Danielello0527/SafeRx-ICon

## Componenti del Gruppo

| # | Nome e Cognome | Matricola | Email Istituzionale |
| :-: | :--- | :--- | :--- |
| 1 | Daniele Lepore | `[INSERIRE MATRICOLA]` | `d.lepore4@studenti.uniba.it` |
| 2 | `[INSERIRE NOME E COGNOME]` | `[INSERIRE MATRICOLA]` | `[INSERIRE UTENZA]@studenti.uniba.it` |
| 3 | `[INSERIRE NOME E COGNOME]` | `[INSERIRE MATRICOLA]` | `[INSERIRE UTENZA]@studenti.uniba.it` |

> Sistema ibrido **ML + OntoBK** per la predizione di interazioni farmacologiche (**Drug-Drug Interactions — DDI**) basato su ontologia OWL 2 DL, regole di inferenza SWRL, Knowledge Graph Embeddings e apprendimento supervisionato.

## Temi del Corso Affrontati

- **Ingegneria delle Ontologie e Logiche Descrittive (OWL 2 DL):** modellazione di TBox espressiva ($\mathcal{ALCHI}$), gerarchie di classi e proprietà, proprietà inverse e simmetriche, assiomi di disgiunzione e classi definite (`EquivalentTo`).
- **Ragionamento Automatico e Regole (SWRL):** verifica di consistenza, classificazione automatica, materializzazione delle inferenze tramite reasoner tableau (**HermiT**) e regole multi-relazionali per derivare conflitti farmacocinetici e farmacodinamici.
- **ML + OntoBK (Apprendimento Supervisionato con Background Knowledge):** costruzione di dataset predittivi a partire da query SPARQL su KB pre- e post-ragionamento (`Owlready2`, `RDFLib`) e valutazione comparativa su `RandomForest`, `XGBoost`, `SVM` e `MLP`.
- **Rappresentazioni Vettoriali da Grafi Logici (KGE):** apprendimento di embedding (**TransE** via `PyKEEN`) sul grafo RDF grezzo rispetto al grafo materializzato dal reasoner.

---

## 1. Architettura del Sistema e Dati

Il flusso di elaborazione si articola in quattro stadi modulari:

1. **Acquisizione e Perimetro Dati** ([download_data.py](../data/download_data.py), [prepare_dataset.py](../data/prepare_dataset.py)):
   - Ground truth estratta da **BioSNAP `ChCh-Miner`** (`1.514` farmaci totali). Per mantenere tempi di ragionamento compatibili con reasoner tableau completi, il perimetro è stato ristretto ai top `500` farmaci per grado nel grafo DDI, filtrando i **`464` farmaci** dotati di struttura **SMILES** valida (ottenuta tramite `MyChem.info` da ChEMBL/PubChem).
   - Copertura semantica dei `464` farmaci: `416` con codici **ATC** (5 livelli), `416` con target proteici umani (di cui `80` attivi su `KCNH2`/`hERG`), `83` con annotazioni su enzimi **CYP450**.
   - **Negative sampling controllato:** estratte tutte le **`22.908` coppie positive** canoniche (`drug_1 < drug_2`) e campionate **`22.908` coppie negative** disgiunte (`ratio = 1:1`, `seed = 42`), per un dataset bilanciato di **`45.816` coppie** (`data/processed/ddi_pairs.csv`).

2. **Knowledge Base OWL + SWRL** ([create_tbox.py](../ontology/create_tbox.py), [build_kb.py](../ontology/build_kb.py)):
   - **Assenza di Data Leakage:** nella KB vengono asserite esclusivamente conoscenze biologiche e tassonomiche (*Background Knowledge*), **mai** le etichette target `interagisceCon` del dataset DDI.

3. **Estrazione Feature Multi-Livello** ([baseline_rdkit.py](../features/baseline_rdkit.py), [sparql_features.py](../features/sparql_features.py), [kge_embeddings.py](../features/kge_embeddings.py)):
   - Confronto progressivo tra sole feature chimiche (`L1`), KB piatta pre-reasoner (`L2`), KB ragionata post-reasoner (`L3`) e KGE pre/post materializzazione (`L4a`, `L4b`).

4. **Valutazione Nested CV e Test Statistici** ([nested_cv.py](../experiments/nested_cv.py), [statistical_tests.py](../experiments/statistical_tests.py), [explain_cases.py](../experiments/explain_cases.py)).

---

## 2. Modellazione della Knowledge Base e Analisi di Complessità

### 2.1 Struttura TBox (`saferx_tbox.owl`) e Regole SWRL
- **Tassonomia:** `Farmaco`, gerarchia `ClasseATC` a 5 livelli (`ClasseATC_L1` ⊒ ... ⊒ `ClasseATC_L5`), `EntitaBiologica` suddivisa in `Enzima` (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP2C19`, `CYP1A2`, `AltroEnzimaCYP`) e `TargetProteico` (`CanaleIonico` → `CanaleHERG`, `RecettoreGPCR`, `Chinasi`, `Trasportatore`, `RecettoreNucleare`, `AltroTarget`).
- **Object Properties (`14`):** `agisceSu`/`subisceAzioneDa` con sottoproprietà `inibisce`/`inibitoDa`, `induce`/`indottoDa`, `haTarget`/`targetDi`; `metabolizzatoDa`/`metabolizza`; `appartieneAClasseATC`; `interagisceCon` (**simmetrica**); `rischioAccumulo`; `rischioSinergia` (**simmetrica**).
- **Classi Definite (`EquivalentTo`):** `InibitoreCYP3A4`, `SubstratoCYP3A4`, `InibitoreCYP2D6`, `SubstratoCYP2D6`, `InibitoreCYP2C9`, `SubstratoCYP2C9`, `FarmacoRischioCardiotossico` (`agisceSu some CanaleHERG`), `FarmacoConTargetIonico`.
- **Disgiunzioni (`AllDisjoint`):** tra classi top-level, tra `Enzima` e `TargetProteico`, tra le 6 isoforme CYP450 e tra le 6 famiglie di target.
- **Regole SWRL (`3`):**
  1. `Farmaco(?d1), Farmaco(?d2), Enzima(?e), inibisce(?d1, ?e), metabolizzatoDa(?d2, ?e) -> rischioAccumulo(?d1, ?d2)`
  2. `Farmaco(?d1), Farmaco(?d2), TargetProteico(?t), haTarget(?d1, ?t), haTarget(?d2, ?t) -> rischioSinergia(?d1, ?d2)`
  3. `Farmaco(?d1), Farmaco(?d2), ClasseATC_L4(?c), appartieneAClasseATC(?d1, ?c), appartieneAClasseATC(?d2, ?c) -> rischioSinergia(?d1, ?d2)`

### 2.2 Metriche KB e Prestazioni del Reasoner ([kb_metrics.json](../experiments/results/kb_metrics.json))

| Parametro / Metrica | Valore Misurato |
| :--- | :--- |
| **Espressività DL** | $\mathcal{ALCHI}$ + SWRL |
| **Classi / Object Properties / Regole SWRL** | `32` / `14` / `3` |
| **Individui ABox** | `2.516` (`464` farmaci, `23` enzimi, `1.149` target, `880` nodi ATC) |
| **Triple RDF (Pre-Reasoner → Materializzate)** | `13.792` → `47.421` (**`+33.629` triple inferite**) |
| **Classi definite popolate** | `FarmacoRischioCardiotossico`: `80`, `FarmacoConTargetIonico`: `161`, `SubstratoCYP3A4`: `33`, `SubstratoCYP2D6`: `29`, `SubstratoCYP2C9`: `16`, `InibitoreCYP3A4`: `3`, `InibitoreCYP2D6`: `1`, `InibitoreCYP2C9`: `1` |
| **Archi SWRL inferiti** | `rischioAccumulo`: `147`, `rischioSinergia`: `33.158` |
| **Tempo verifica consistenza TBox (HermiT)** | `0.57 s` |
| **Tempo popolamento + reasoning completo ABox (HermiT)** | `0.18 s` + **`2.72 s`** (consistente, 0 classi insoddisfacibili) |

> **Scelta progettuale sul reasoning:** l'inserimento di un assioma `AllDifferent` sui `464` farmaci combinato con `differentFrom(?d1, ?d2)` nelle regole SWRL causava l'esplosione del tableau di HermiT (>180s). Rimuovendo `AllDifferent` e filtrando `d1 != d2` direttamente nelle query SPARQL e nella costruzione delle coppie, il ragionamento completo si chiude in `2.72s`.

---

## 3. Scelte Tecniche e Protocollo Sperimentale

- **Rappresentazione Chimica (`L1`, `257` feature):** Morgan Fingerprints (`radius=2`, `fpSize=128`) combinati in modo simmetrico per coppia `(d1, d2)` tramite somma bit-wise (`128`), differenza assoluta (`128`) e similarità di Tanimoto (`1`).
- **Feature KB (`L2`: `9` feature; `L3`: `19` feature):** `L2` estrae via SPARQL da `saferx_abox_raw.owl` solo contatori diretti di enzimi, target e ATC L4 condivisi; `L3` aggiunge da `saferx_abox_materialized.owl` le inferenze `rischioAccumulo`, `rischioSinergia`, l'appartenenza combinata alle classi definite (`FarmacoRischioCardiotossico`, match `Inibitore + Substrato` CYP) e la similarità gerarchica ATC sui 5 livelli.
- **Knowledge Graph Embeddings (`L4a` vs `L4b`, `129` feature):** modello **TransE** (`PyKEEN`, `embedding_dim=64`, `num_epochs=50`, `batch_size=512`, `seed=42`) addestrato separatamente sulle triple relazionali del grafo raw (`6.799` triple) e del grafo materializzato (`39.662` triple), rappresentando ogni coppia tramite prodotto di Hadamard (`64`), differenza assoluta (`64`) e cosine similarity (`1`).
- **Split `warm_start` vs `cold_drug`:**
  - `warm_start`: `StratifiedKFold(5)` outer, `StratifiedKFold(3)` inner.
  - `cold_drug`: partizionamento `KFold(5)` sui `464` farmaci unici; in ogni fold, il test set contiene solo coppie `(d1, d2)` con entrambi i farmaci appartenenti alla fold di test, mentre il training set esclude tutte le coppie contenenti qualsiasi farmaco di test (stessa logica nella 3-fold inner CV). Questo garantisce **zero overlap** di farmaci tra training e test.
- **Modelli e Iperparametri (Nested CV):**
  - `RandomForest`: `n_estimators=100`, tuning `max_depth ∈ {12, None}`.
  - `XGBoost`: `n_estimators=100`, `learning_rate=0.1`, `tree_method="hist"`, tuning `max_depth ∈ {4, 6}`.
  - `SVM`: `StandardScaler` + `CalibratedClassifierCV(LinearSVC(max_iter=2000), cv=3)`, tuning `C ∈ {0.1, 1.0}` (scelta motivata dalla scalabilità su `45.816` coppie rispetto a `SVC(kernel="rbf", probability=True)`).
  - `MLP`: `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(64,), max_iter=60, batch_size=512, early_stopping=True)`, tuning `alpha ∈ {1e-4, 1e-3}`.

---

## 4. Risultati Sperimentali (Media ± Dev. Standard su 5 Fold)

| Scenario | Configurazione | Modello | ROC-AUC | PR-AUC | F1-macro |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `warm_start` | `L1_RDKit` | RandomForest | `0.8244 ± 0.0067` | `0.8205 ± 0.0064` | `0.7468 ± 0.0058` |
| `warm_start` | `L2_RDKit_KB_Flat` | RandomForest | `0.8236 ± 0.0051` | `0.8184 ± 0.0052` | `0.7460 ± 0.0049` |
| `warm_start` | **`L3_RDKit_KB_Reasoned`** | **RandomForest** | **`0.8316 ± 0.0039`** | **`0.8267 ± 0.0056`** | **`0.7556 ± 0.0023`** |
| `warm_start` | `L4a_RDKit_KGE_Raw` | RandomForest | `0.6978 ± 0.0039` | `0.6962 ± 0.0055` | `0.6428 ± 0.0056` |
| `warm_start` | `L4b_RDKit_KGE_Materialized` | RandomForest | `0.7465 ± 0.0068` | `0.7298 ± 0.0097` | `0.6815 ± 0.0056` |
| `warm_start` | `L1_RDKit` | XGBoost | `0.7621 ± 0.0080` | `0.7571 ± 0.0088` | `0.6945 ± 0.0054` |
| `warm_start` | `L2_RDKit_KB_Flat` | XGBoost | `0.7656 ± 0.0056` | `0.7634 ± 0.0064` | `0.6966 ± 0.0046` |
| `warm_start` | **`L3_RDKit_KB_Reasoned`** | **XGBoost** | **`0.7757 ± 0.0055`** | **`0.7747 ± 0.0071`** | **`0.7046 ± 0.0065`** |
| `warm_start` | `L4a_RDKit_KGE_Raw` | XGBoost | `0.7144 ± 0.0041` | `0.7124 ± 0.0047` | `0.6575 ± 0.0056` |
| `warm_start` | `L4b_RDKit_KGE_Materialized` | XGBoost | `0.7611 ± 0.0061` | `0.7505 ± 0.0081` | `0.6928 ± 0.0057` |
| `warm_start` | `L1_RDKit` | SVM | `0.6432 ± 0.0074` | `0.6356 ± 0.0091` | `0.6022 ± 0.0063` |
| `warm_start` | `L2_RDKit_KB_Flat` | SVM | `0.6555 ± 0.0089` | `0.6501 ± 0.0094` | `0.6095 ± 0.0083` |
| `warm_start` | `L3_RDKit_KB_Reasoned` | SVM | `0.6675 ± 0.0082` | `0.6607 ± 0.0092` | `0.6201 ± 0.0068` |
| `warm_start` | `L4a_RDKit_KGE_Raw` | SVM | `0.6533 ± 0.0060` | `0.6473 ± 0.0069` | `0.6094 ± 0.0060` |
| `warm_start` | **`L4b_RDKit_KGE_Materialized`** | **SVM** | **`0.6755 ± 0.0067`** | **`0.6625 ± 0.0063`** | **`0.6296 ± 0.0071`** |
| `warm_start` | `L1_RDKit` | MLP | `0.7524 ± 0.0035` | `0.7379 ± 0.0029` | `0.6863 ± 0.0038` |
| `warm_start` | `L2_RDKit_KB_Flat` | MLP | `0.7610 ± 0.0063` | `0.7493 ± 0.0054` | `0.6948 ± 0.0037` |
| `warm_start` | **`L3_RDKit_KB_Reasoned`** | **MLP** | **`0.7736 ± 0.0028`** | **`0.7589 ± 0.0044`** | **`0.7050 ± 0.0036`** |
| `warm_start` | `L4a_RDKit_KGE_Raw` | MLP | `0.7304 ± 0.0055` | `0.7182 ± 0.0048` | `0.6691 ± 0.0044` |
| `warm_start` | `L4b_RDKit_KGE_Materialized` | MLP | `0.7721 ± 0.0043` | `0.7569 ± 0.0016` | `0.7037 ± 0.0045` |
| `cold_drug` | `L1_RDKit` | RandomForest | `0.5908 ± 0.0155` | `0.5851 ± 0.0095` | `0.5513 ± 0.0106` |
| `cold_drug` | `L2_RDKit_KB_Flat` | RandomForest | `0.6071 ± 0.0149` | `0.6115 ± 0.0204` | `0.5613 ± 0.0170` |
| `cold_drug` | **`L3_RDKit_KB_Reasoned`** | **RandomForest** | **`0.6136 ± 0.0095`** | **`0.6187 ± 0.0122`** | `0.5679 ± 0.0179` |
| `cold_drug` | `L4a_RDKit_KGE_Raw` | RandomForest | `0.5696 ± 0.0034` | `0.5645 ± 0.0151` | `0.5434 ± 0.0105` |
| `cold_drug` | `L4b_RDKit_KGE_Materialized` | RandomForest | `0.6012 ± 0.0227` | `0.5988 ± 0.0282` | **`0.5721 ± 0.0138`** |
| `cold_drug` | `L1_RDKit` | XGBoost | `0.5817 ± 0.0168` | `0.5806 ± 0.0206` | `0.5536 ± 0.0156` |
| `cold_drug` | `L2_RDKit_KB_Flat` | XGBoost | `0.5943 ± 0.0166` | `0.5981 ± 0.0224` | `0.5607 ± 0.0198` |
| `cold_drug` | **`L3_RDKit_KB_Reasoned`** | **XGBoost** | **`0.6134 ± 0.0202`** | **`0.6207 ± 0.0232`** | **`0.5752 ± 0.0184`** |
| `cold_drug` | `L4a_RDKit_KGE_Raw` | XGBoost | `0.5713 ± 0.0066` | `0.5623 ± 0.0148` | `0.5475 ± 0.0065` |
| `cold_drug` | `L4b_RDKit_KGE_Materialized` | XGBoost | `0.6019 ± 0.0091` | `0.5971 ± 0.0154` | `0.5659 ± 0.0072` |
| `cold_drug` | `L1_RDKit` | SVM | `0.5536 ± 0.0111` | `0.5501 ± 0.0203` | `0.5347 ± 0.0148` |
| `cold_drug` | `L2_RDKit_KB_Flat` | SVM | `0.5686 ± 0.0116` | `0.5714 ± 0.0208` | `0.5424 ± 0.0123` |
| `cold_drug` | **`L3_RDKit_KB_Reasoned`** | **SVM** | **`0.5853 ± 0.0108`** | **`0.5862 ± 0.0168`** | **`0.5556 ± 0.0174`** |
| `cold_drug` | `L4a_RDKit_KGE_Raw` | SVM | `0.5471 ± 0.0157` | `0.5434 ± 0.0324` | `0.5340 ± 0.0102` |
| `cold_drug` | `L4b_RDKit_KGE_Materialized` | SVM | `0.5700 ± 0.0090` | `0.5656 ± 0.0215` | `0.5525 ± 0.0075` |
| `cold_drug` | `L1_RDKit` | MLP | `0.5468 ± 0.0176` | `0.5460 ± 0.0169` | `0.5291 ± 0.0132` |
| `cold_drug` | `L2_RDKit_KB_Flat` | MLP | `0.5511 ± 0.0196` | `0.5525 ± 0.0285` | `0.5340 ± 0.0148` |
| `cold_drug` | **`L3_RDKit_KB_Reasoned`** | **MLP** | **`0.5740 ± 0.0151`** | **`0.5755 ± 0.0202`** | `0.5440 ± 0.0157` |
| `cold_drug` | `L4a_RDKit_KGE_Raw` | MLP | `0.5537 ± 0.0116` | `0.5495 ± 0.0222` | `0.5399 ± 0.0114` |
| `cold_drug` | `L4b_RDKit_KGE_Materialized` | MLP | `0.5630 ± 0.0209` | `0.5641 ± 0.0336` | **`0.5450 ± 0.0167`** |

---

## 5. Analisi Critica, Significatività Statistica e Casi Spiegabili

1. **Impatto della KB Ragionata (`L3` vs `L1` e `L2`):**
   - In `warm_start`, `L3` supera sia la baseline chimica `L1` che la KB piatta `L2` su tutti i modelli (`Wilcoxon p = 0.03125` su ROC-AUC e PR-AUC per tutti e 4 i modelli).
   - In `cold_drug`, dove le sole fingerprint strutturali (`L1`) degradano drasticamente (`0.5468`–`0.5908`), l'aggiunta delle inferenze ontologiche (`L3`) produce guadagni significativi su tutti i modelli (`+0.0229` a `+0.0317` ROC-AUC, **`p = 0.03125`** su ROC-AUC e PR-AUC rispetto a `L1`; e `p = 0.03125` anche rispetto a `L2` su XGBoost, SVM e MLP).

2. **Impatto della Materializzazione sugli Embedding (`L4b` vs `L4a`):**
   - Su modelli basati su alberi (`RandomForest`, `XGBoost`), l'aggiunta diretta di `129` dimensioni continue di TransE (`L4a`) diluisce i bit binari delle fingerprint rispetto a `L1`, ma il passaggio dal grafo grezzo (`6.799` triple) al grafo materializzato (`39.662` triple, `L4b`) recupera **`+0.0487` ROC-AUC** su RandomForest e **`+0.0466` ROC-AUC** su XGBoost in `warm_start` (`p = 0.03125`), e **`+0.0306` ROC-AUC** su XGBoost in `cold_drug` (`p = 0.03125`), confermando che le triple dedotte dal reasoner arricchiscono la geometria dello spazio latente.

3. **Casi Cold-Drug Spiegabili dalla KB ([explainable_cases.md](../experiments/results/explainable_cases.md)):**
   Su farmaci mai visti durante l'addestramento (`cold_drug` fold 0), la KB ragionata corregge falsi negativi di `L1` fornendo spiegazioni cliniche dirette:
   - **Amitriptyline + Bupropion** (`P(DDI)` `L1: 0.4200` → **`L3: 0.6700`**): entrambi classificati automaticamente in `FarmacoRischioCardiotossico` (`CanaleHERG` / `KCNH2`) con attivazione della regola SWRL `rischioSinergia` su target condivisi.
   - **Bupropion + Vortioxetine** (`L1: 0.4200` → **`L3: 0.6400`**): condivisione del trasportatore della serotonina e della classe `ATC_N06AX` (`rischioSinergia`).
   - **Quinidine + Ivabradine** (`L1: 0.4200` → **`L3: 0.5900`**): condivisione del canale ionico cardiaco `HCN4` (`rischioSinergia`).
   - **Norepinephrine + Acebutolol** (`L1: 0.4200` → **`L3: 0.5800`**): conflitto farmacodinamico sui recettori beta-1/beta-2 adrenergici (`rischioSinergia`).
