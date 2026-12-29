# SafeRx — Previsione di Reazioni Avverse in Politerapia tramite Knowledge Graph e Ragionamento Ontologico

> **Corso:** Ingegneria della Conoscenza (ICon)  
> **Team:** 3 studenti (~25 ore a testa, ~75 ore totali)  
> **Approccio:** ML + OntoBK (Knowledge Base OWL/SWRL + Knowledge Graph Embeddings + Machine Learning)

---

## 1. Scopo del Progetto e Problema Reale

Un paziente in **politerapia** assume più farmaci contemporaneamente. Anche se ciascun farmaco è sicuro se assunto singolarmente, la combinazione di due o più principi attivi può generare **reazioni avverse gravi (Drug-Drug Interactions — DDI)**, come aritmie (prolungamento dell'intervallo QT), emorragie, nefrotossicità o insufficienza epatica.

### Perché il Machine Learning classico non basta
Nei dataset clinici e farmacologici molte coppie di farmaci compaiono raramente o sono del tutto assenti (*cold-start* su farmaci nuovi o poco prescritti). Un classificatore ML addestrato solo su dati tabellari non possiede la conoscenza biomedica di fondo per capire che due farmaci diversi:
* vengono metabolizzati dallo stesso enzima (es. famiglia **CYP450**);
* agiscono sullo stesso recettore o canale ionico;
* appartengono alla stessa classe chimico-terapeutica (**ATC**).

**Obiettivo di SafeRx:** costruire un sistema capace di integrare **ragionamento automatico su ontologie (OWL + SWRL)** e **modelli di apprendimento supervisionato** per predire le interazioni farmacologiche, dimostrando sperimentalmente quanto la conoscenza di fondo (*Background Knowledge*, BK) e l'inferenza migliorino le prestazioni predittive — soprattutto su farmaci mai visti in fase di addestramento.

---

## 2. Fonti Dati e Perimetro Gestibile

Per mantenere il carico computazionale (soprattutto i tempi del reasoner) compatibile con le 75 ore complessive, si lavora su un sottoinsieme curato dei **500–1.000 farmaci più comuni**.

| Componente | Fonte Pubblica Consigliata | Contenuto Utilizzato |
| :--- | :--- | :--- |
| **Ground Truth (DDI)** | **TWOSIDES** o **BioSNAP (`ChCh-Miner`)** / **SIDER** | Coppie di farmaci $(d_1, d_2)$ etichettate con presenza di interazione o specifici effetti avversi. |
| **Gerarchia Farmaci** | **ATC** (Anatomical Therapeutic Chemical) | Classificazione gerarchica a 5 livelli (es. sistema cardiovascolare, sottogruppo chimico). |
| **Meccanismi Biologici** | **DrugBank** (subset aperto) / **ChEMBL** | Enzimi metabolici (es. `CYP3A4`, `CYP2D6`, `CYP2C9`), ruoli (*substrato*, *inibitore*, *induttore*) e target proteici. |
| **Feature Chimiche (Baseline)** | **PubChem** (stringhe **SMILES**) | Calcolo di fingerprint molecolari (Morgan Fingerprints) tramite `RDKit` per la baseline senza KB. |

---

## 3. Knowledge Base e Ragionamento (Il Cuore del Sistema)

Per rispettare rigorosamente le linee guida del corso, la KB non viene usata come semplice database per query di pattern matching su fatti espliciti, ma sfrutta **assiomi OWL DL** e **regole di inferenza** per derivare conoscenza implicita.

### 3.1 Modellazione TBox (OWL)
* **Gerarchie di classi:** Tassonomia ATC dei farmaci, gerarchia di enzimi/famiglie proteiche e classi di effetti avversi.
* **Object Properties e caratteristiche logiche:**
  * `inibisce` / `inibitoDa` (proprietà inverse)
  * `metabolizzatoDa` / `metabolizza` (proprietà inverse)
  * `haTarget`
  * `interagisceCon` (proprietà **simmetrica**)
  * Assiomi di **disgiunzione** (es. tra classi di ruolo incompatibili sullo stesso contesto o tra categorie cliniche).
* **Classi definite (`EquivalentTo`):**
  * `InibitoreCYP3A4 ≡ Farmaco and (inibisce some CYP3A4)`
  * `SubstratoCYP3A4 ≡ Farmaco and (metabolizzatoDa some CYP3A4)`
  * `FarmacoRischioCardiotossico ≡ Farmaco and (agisceSu some CanaleHERG)`

### 3.2 Regole di Inferenza (SWRL / Datalog)
Le regole catturano i meccanismi farmacologici indiretti tra coppie di farmaci $(d_1, d_2)$:
1. **Conflitto Farmacocinetico (indiretto):** se $d_1$ inibisce un enzima $E$ e $d_2$ è metabolizzato da $E$, allora $d_2$ rischia di accumularsi nell'organismo $\rightarrow$ inferenza di `rischioAccumulo(d1, d2)`.
2. **Conflitto Farmacodinamico:** se $d_1$ e $d_2$ agiscono sullo stesso target proteico oppure appartengono alla stessa classe terapeutica ATC di 4° livello $\rightarrow$ inferenza di `rischioSinergia(d1, d2)`.
3. **Propagazione gerarchica:** grazie al reasoner (**HermiT** o **Pellet** via `Owlready2`), le proprietà e i vincoli definiti sulle superclassi si propagano automaticamente alle sottoclassi e agli individui.

### 3.3 Valutazione della Complessità della KB
Nella documentazione finale verranno riportati esplicitamente:
* famiglia di Logica Descrittiva (es. $\mathcal{ALCHI}$ o $\mathcal{SROIQ}$);
* numero di classi, proprietà, assiomi TBox, asserzioni ABox e regole SWRL;
* tempo di verifica di consistenza, classificazione e materializzazione (*realization*) del reasoner.

---

## 4. Integrazione ML + OntoBK (Ablation Study)

Il task predittivo consiste nel classificare una coppia $(d_1, d_2)$ rispetto al rischio di interazione (classificazione binaria o su specifici effetti avversi principali).  
Per quantificare il reale contributo della Knowledge Base e del ragionamento, il sistema confronta **4 configurazioni progressive**:

1. **Livello 1 — Solo ML (Baseline senza KB):**  
   Solo feature chimico-strutturali dei farmaci (fingerprint SMILES) concatenate.
2. **Livello 2 — ML + KB "piatta" (No Reasoner):**  
   Feature estratte tramite query SPARQL sui soli fatti espliciti (es. numero di enzimi o target condivisi direttamente). Serve a mostrare il limite dell'uso della KB come semplice DB.
3. **Livello 3 — ML + KB Ragionata (OWL + SWRL):**  
   Aggiunta di feature derivate *dopo* la chiusura deduttiva del reasoner: conflitti inibitore-substrato inferiti, appartenenza a classi definite, distanza semantica nella gerarchia ATC.
4. **Livello 4 — ML + Knowledge Graph Embeddings:**  
   Rappresentazioni vettoriali apprese dal grafo con **`pyRDF2Vec`** (o **`PyKEEN`**), confrontando gli embedding generati sul grafo *grezzo* rispetto a quelli generati sul grafo *materializzato* dal reasoner.

Modelli supervisionati testati su tutte le configurazioni: **Random Forest**, **XGBoost / Gradient Boosting**, **SVM** e **MLP**.

---

## 5. Protocollo di Valutazione Sperimentale

Per evitare bias di valutazione e rispettare i criteri statistici richiesti:

### 5.1 Gestione del Data Leakage (Warm-start vs Cold-drug)
* **Warm-start split:** le coppie nel test set contengono farmaci già visti nel training set (in combinazioni diverse).
* **Cold-drug split (`GroupKFold` per farmaco):** i farmaci nel test set **non compaiono mai** nel training set. È lo scenario più critico e realistico: qui la baseline puramente ML degrada fortemente, mentre i modelli con OntoBK riescono a generalizzare grazie alle classi ontologiche e ai meccanismi metabolici condivisi.

### 5.2 Validazione Statistica
* **Nested Cross-Validation** (es. *5-fold outer* per la stima delle prestazioni, *3-fold inner* per il tuning degli iperparametri di ciascun modello).
* **Metriche riportate:** **ROC-AUC**, **PR-AUC** e **F1-macro**, sempre presentate in tabelle riassuntive con **Media ± Deviazione Standard** sulle fold esterne (nessun risultato basato su singolo run).
* **Test di significatività statistica** (es. *Wilcoxon signed-rank test*) per verificare se il miglioramento introdotto dal ragionamento (Livelli 3 e 4 rispetto ai Livelli 1 e 2) è statisticamente significativo.

---

## 6. Stack Tecnologico e Struttura Repository

* **Linguaggio:** Python 3.10+
* **KB & Ragionamento:** `Owlready2` (con HermiT/Pellet integrato), `RDFLib` (query SPARQL e manipolazione grafi RDF)
* **Embeddings & Chimica:** `pyRDF2Vec` / `PyKEEN`, `RDKit` (fingerprint molecolari)
* **Machine Learning & Statistica:** `scikit-learn`, `xgboost`, `scipy`, `pandas`, `numpy`

```text
SafeRx/
├── data/
│   ├── raw/                  # TWOSIDES/ChCh-Miner, ATC, DrugBank subset, SMILES
│   └── processed/            # Coppie pulite, negative sampling, dataset per i 4 livelli
├── ontology/
│   ├── saferx_tbox.owl       # Classi, proprietà, assiomi OWL e regole SWRL
│   ├── build_kb.py           # Popolamento ABox ed esecuzione reasoner
│   └── kb_metrics.py         # Analisi complessità KB e tempi di reasoning
├── features/
│   ├── baseline_rdkit.py     # Livello 1: fingerprint molecolari
│   ├── sparql_features.py    # Livello 2 & 3: estrazione pre/post reasoner
│   └── kge_embeddings.py     # Livello 4: RDF2Vec / PyKEEN pre/post materializzazione
├── experiments/
│   ├── nested_cv.py          # Pipeline Nested CV (Warm-start e Cold-drug)
│   ├── statistical_tests.py  # Calcolo medie, dev. standard e test Wilcoxon
│   └── results/              # Tabelle CSV riassuntive e log esperimenti
└── docs/                     # Documentazione tecnica finale
```

---

## 7. Suddivisione del Lavoro (3 Persone — 25h a testa)

| Membro | Ruolo | Attività Principali (~25h) | Output |
| :--- | :--- | :--- | :--- |
| **Persona 1** | **Knowledge Engineer** | Modellazione TBox OWL e regole SWRL; popolamento ABox da ATC/DrugBank; verifica consistenza e materializzazione con HermiT/Pellet; analisi complessità KB. | `saferx_tbox.owl`, `build_kb.py`, metriche TBox/ABox. |
| **Persona 2** | **Data & Feature Engineer** | Pulizia coppie TWOSIDES/BioSNAP; campionamento controllato delle coppie negative; pipeline di estrazione feature per tutti e 4 i livelli (RDKit, SPARQL, feature inferite, `pyRDF2Vec`). | Script in `features/` e matrici riproducibili $X, y$. |
| **Persona 3** | **ML & Evaluation Lead** | Implementazione Nested CV (*warm* e *cold-drug*); tuning iperparametri dei 4 modelli ML; tabelle Media ± Dev. Standard; test statistici e analisi degli errori/casi spiegabili dalla KB. | `nested_cv.py`, tabelle comparative e analisi critica. |

---

## 8. Checklist di Conformità alle Linee Guida

- [x] **KB centrale e non banale:** uso di classi definite, proprietà inverse/simmetriche, restrizioni esistenziali e regole SWRL (non semplice pattern matching su fatti espliciti).
- [x] **Analisi della KB:** documentazione esplicita di espressività DL, numero assiomi e tempi di ragionamento.
- [x] **Valutazione rigorosa:** Nested CV su più fold con **Media ± Deviazione Standard** (niente singoli run o singole matrici di confusione).
- [x] **Scelte tecniche documentate:** motivazione dei parametri (iperparametri ML, parametri RDF2Vec, criteri di negative sampling e split *cold-drug*).
- [x] **Documentazione essenziale:** nessuna definizione scolastica di metriche o algoritmi noti; focus su architettura, scelte progettuali e analisi critica dei risultati.
